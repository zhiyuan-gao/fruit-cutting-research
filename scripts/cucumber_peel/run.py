"""Prepare, simulate, render and audit individual cucumber peeling strokes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = str(ROOT / "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC
from prepare import prepare


def render(case):
    def execute(script, *args, python=sys.executable, env=None):
        subprocess.run([str(python), str(script), *map(str, args)], cwd=ROOT, env=env, check=True)

    renderer = Path(
        os.environ.get("MPM_RENDER_PYTHON", ROOT / ".cache/isaac61/bin/python")
    ).absolute()
    if not os.access(renderer, os.X_OK):
        raise FileNotFoundError("Set MPM_RENDER_PYTHON to the Isaac Sim 6.1 Python executable")
    execute(HERE / "stage.py", case)
    execute(
        ROOT / "scripts/peeling/check_franka_cut_opening_replay.py",
        case,
        case / "opening-audit.json",
    )
    env = dict(
        os.environ,
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        OMNI_KIT_ACCEPT_EULA="YES",
    )
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME"):
        env.pop(key, None)
    for key, name in [
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_DATA_HOME", "data"),
    ]:
        folder = ROOT / ".cache/renderer" / name
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    execute(
        ROOT / "scripts/peeling/franka_camera.py",
        case / "scene.usdc",
        python=renderer,
        env=env,
    )
    execute(HERE / "movie.py", case)
    if json.loads((case / "config.json").read_text())["stroke_id"] == 1:
        from verify_single import verify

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
    parser.add_argument("action", choices=["prepare", "simulate", "render", "collect", "inspect"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cucumber-peel")
    parser.add_argument("--reference-archive", type=Path)
    parser.add_argument("--stroke", type=int, default=1, help="Stroke to simulate or render")
    parser.add_argument(
        "--strokes", type=int, default=1, help="Maximum number of strokes for collect"
    )
    parser.add_argument(
        "--check-shell",
        action="store_true",
        help="Regenerate particle centres during inspect",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    archive = args.reference_archive.resolve() if args.reference_archive else None
    os.chdir(ROOT)
    if args.stroke < 1 or args.strokes < 1:
        parser.error("Stroke numbers must be positive")

    def data(index):
        return output / f"stroke-{index:03d}" / "data"

    if args.action == "prepare":
        print(prepare(data(1), archive))
    elif args.action == "inspect":
        from inspect_geometry import inspect

        inspect(prepare(data(1), archive), args.check_shell)
    elif args.action == "simulate":
        simulate(data(args.stroke))
    elif args.action == "render":
        render(data(args.stroke))
    else:
        from next_stroke import prepare as next_stroke, try_another_lane
        from recording_audit import audit
        from withdraw import extended

        prepare(data(1), archive)
        for index in range(1, args.strokes + 1):
            case = data(index)
            if index > 1:
                if not case.exists():
                    next_stroke(data(index - 1), case)
                extended(case)
            while True:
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
                    if not (case / "video-check.json").exists() or (
                        index == 1 and not (case / "validation.json").exists()
                    ):
                        render(case)
                    else:
                        audit(case)
                except (RuntimeError, subprocess.CalledProcessError):
                    report = case / "recording-audit.json"
                    if index == 1 or not report.is_file():
                        raise
                    flags = json.loads(report.read_text()).get("review_flags")
                    if flags != ["most displaced rind was still attached after admissible tether cleanup"]:
                        raise
                    try_another_lane(data(index - 1), case)
                    continue
                break
            if summary["coverage_middle"] >= 0.80:
                break


if __name__ == "__main__":
    main()
