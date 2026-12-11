"""Prepare, simulate, render and audit individual cucumber peeling strokes."""

import argparse
import fcntl
from datetime import datetime
import json
from itertools import count
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = str(ROOT / "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC
from pause_collection import check as check_pause, record, requested, CollectionPaused


def deferred():
    return os.environ.get("PEEL_DEFER_RENDER") == "1"


def check_physics(case, *, check_restart=True):
    from verify_single import verify
    subprocess.run([sys.executable, HERE / "stage.py", case], cwd=ROOT, check=True)
    subprocess.run([sys.executable, ROOT / "scripts/peeling/check_franka_cut_opening_replay.py",
                    case, case / "opening-audit.json"], cwd=ROOT, check=True)
    verify(case, physics_only=True, check_restart=check_restart)


def render(case, diagnostic=False):
    def execute(script, *args, python=sys.executable, env=None):
        check_pause()
        subprocess.run([str(python), str(script), *map(str, args)], cwd=ROOT, env=env, check=True)

    execute(HERE / "stage.py", case)
    renderer = Path(os.environ.get("MPM_RENDER_PYTHON", ROOT / ".cache/isaac61/bin/python")).absolute()
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMNI_KIT_ACCEPT_EULA="YES")
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME"):
        env.pop(key, None)
    for key, name in (("XDG_CACHE_HOME", "cache"), ("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data")):
        folder = Path(os.environ.get("PEEL_RENDER_CACHE", ROOT / ".cache/renderer")) / name
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    scene = case / "scene.usdc"
    camera = ROOT / "scripts/peeling/franka_camera.py"
    pause_args = []
    if os.environ.get("PEEL_COLLECTION"):
        pause_args = ["--pause-request", Path(os.environ["PEEL_COLLECTION"]) / "pause-request.json"]

    def capture(*extra):
        try:
            execute(camera, scene, *pause_args, *extra, python=renderer, env=env)
        except subprocess.CalledProcessError as err:
            if err.returncode == 75 and requested():
                raise CollectionPaused() from err
            raise

    capture("--renderer-record", case / "renderer.json")
    if diagnostic:
        execute(HERE / "movie.py", case, "--partial")
        return
    execute(ROOT / "scripts/peeling/check_franka_cut_opening_replay.py", case, case / "opening-audit.json")
    capture("--rgbd", "--renderer-record", case / "rgbd-renderer.json")
    from training import export
    from verify_single import verify

    export(case)
    execute(HERE / "movie.py", case)
    verify(case)


def simulate(case):
    from adaptive_stroke import run
    from material import evaluate
    from peel_quality import measure

    run(case)
    summary = evaluate(case)
    measure(case)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["simulate", "render", "collect", "pause"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--use-prepared", action="store_true", help="Use the already verified collection inputs from the scheduler")
    parser.add_argument("--deadline", type=datetime.fromisoformat, help="Local or UTC stop time including its UTC offset")
    parser.add_argument("--stroke", type=int, default=1, help="Stroke to simulate or render")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--until-coverage", action="store_true", help="Continue until 80%% central coverage")
    limit.add_argument(
        "--strokes", type=int, default=1, help="Maximum number of strokes for collect"
    )
    parser.add_argument("--resume", action="store_true", help="Acknowledge a saved pause and continue collection")
    args = parser.parse_args()
    default_dir = "cucumber-peel"
    output = (args.output or ROOT / "outputs" / default_dir).resolve()
    os.chdir(ROOT)
    if args.deadline:
        if args.action != "collect" or args.deadline.utcoffset() is None:
            parser.error("--deadline requires collect and an explicit UTC offset")
        os.environ["PEEL_DEADLINE"] = args.deadline.isoformat()
    if args.action == "pause":
        record(output, request=True)
        return
    if args.resume and args.action != "collect":
        parser.error("--resume requires collect")
    if args.action == "collect":
        output.mkdir(parents=True, exist_ok=True)
        collection_lock = (output / "collection.lock").open("a")
        try:
            fcntl.flock(collection_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A collection is already running in {output}")
        if args.resume:
            (output / "pause-request.json").unlink(missing_ok=True)
            (output / "pause-status.json").unlink(missing_ok=True)
        os.environ["PEEL_COLLECTION"] = str(output)
        check_pause()
    if args.stroke < 1 or args.strokes < 1:
        parser.error("Stroke numbers must be positive")

    def data(index):
        return output / f"stroke-{index:03d}" / "data"


    if args.action == "simulate":
        simulate(data(args.stroke))
    elif args.action == "render":
        render(data(args.stroke))
    else:
        from next_stroke import prepare as next_stroke, try_another_lane
        from recording_audit import audit
        from withdraw import extended

        from prepare import verify_prepared
        verify_prepared(data(1))
        from continuation import verify_handoff
        from collection_report import update
        from check_physx_arm import check as check_robot

        proof = data(1) / "robot-check.json"
        if not proof.is_file() or json.loads(proof.read_text()).get("verified_robot_dt_s") != 0.0005:
            check_robot(data(1))
        indices = count(1) if args.until_coverage else range(1, args.strokes + 1)
        for index in indices:
            check_pause()
            case = data(index)
            if index > 1:
                if not case.exists():
                    next_stroke(data(index - 1), case)
                extended(case)
            while True:
                if index > 1:
                    verify_handoff(data(index - 1), case)
                try:
                    summary = simulate(case)
                except RuntimeError as err:
                    cfg = json.loads((case / "config.json").read_text())
                    history = case / "clock-history.json"
                    if not history.is_file():
                        raise
                    last = json.loads(history.read_text())["attempts"][-1]
                    reason = str(last.get("failure") or "")
                    attempt = case / "clock-attempts" / f"{last['attempt']:03d}" / "data"
                    if index == 1:
                        from early_exit import retry as try_early_exit

                        if cfg.get("online_unjam") and (
                            "mechanical feed" in reason or ("min J" in reason and last["step_us"] == 1)
                        ) and try_early_exit(case, attempt):
                            continue
                        raise
                    if reason == "measured joint speed exceeded the rated limit":
                        try_another_lane(data(index - 1), case)
                        continue
                    if "min J" in reason and last["step_us"] == 1:
                        from early_exit import retry as try_early_exit

                        if not try_early_exit(case, attempt):
                            try_another_lane(data(index - 1), case)
                        continue
                    if "mechanical feed" in reason:
                        from bulk_surface import retry_raised_rind
                        from early_exit import retry as try_early_exit
                        from posture import retry_stalled

                        if cfg.get("early_withdrawal"):
                            try_another_lane(data(index - 1), case)
                            continue
                        if try_early_exit(case, attempt):
                            continue
                        if retry_raised_rind(case, attempt):
                            continue
                        if cfg.get("route_variant") == "inset_shoulder":
                            if cfg.get("posture_retry") or not retry_stalled(case, attempt):
                                try_another_lane(data(index - 1), case)
                            continue
                    if cfg.get("route_variant") == "inset_shoulder" or not (
                        "mechanical feed" in reason or ("min J" in reason and last["step_us"] == 2)
                    ):
                        raise
                    rejected = output / "diagnostics" / f"{case.parent.name}-long-route"
                    rejected.parent.mkdir(parents=True, exist_ok=True)
                    case.parent.rename(rejected)
                    print(f"Saved rejected route at {rejected}: {err}", flush=True)
                    next_stroke(data(index - 1), case, inset_caps=True)
                    extended(case)
                    continue
                try:
                    required = ("video-check.json", "validation.json", "demo.mp4", "rgbd.npz",
                                "training.json", "renderer.json", "rgbd-renderer.json")
                    done = all((case / name).is_file() for name in required)
                    if done:
                        meta = json.loads((case / "training.json").read_text())
                        done = meta.get("modalities") == {"fixed": "RGB-D", "wrist": "RGB-D"}
                        if meta.get("status") == "ready":
                            done = done and (case / "training.npz").is_file()
                    if deferred():
                        check_physics(case)
                    elif not done:
                        render(case)
                    else:
                        audit(case)
                except (RuntimeError, subprocess.CalledProcessError):
                    report = case / ("physics-audit.json" if deferred() else "recording-audit.json")
                    if index == 1 or not report.is_file():
                        raise
                    flags = json.loads(report.read_text()).get("review_flags")
                    if flags != ["most displaced rind was still attached after admissible tether cleanup"]:
                        raise
                    try_another_lane(data(index - 1), case)
                    continue
                break
            update(output, index, physics_only=deferred())
            if summary["coverage_middle"] >= 0.80:
                break


if __name__ == "__main__":
    try:
        main()
    except CollectionPaused:
        if not os.environ.get("PEEL_COLLECTION"):
            raise
        record(os.environ["PEEL_COLLECTION"])
        print("Collection paused and saved", flush=True)
