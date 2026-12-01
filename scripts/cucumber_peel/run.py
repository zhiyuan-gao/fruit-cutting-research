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
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMNI_KIT_ACCEPT_EULA="YES")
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
        ROOT / "scripts/peeling/franka_camera.py", case / "scene.usdc", python=renderer, env=env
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
        "--check-shell", action="store_true", help="Regenerate particle centres during inspect"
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
        from next_stroke import prepare as next_stroke
        from withdraw import extended

        prepare(data(1), archive)
        for index in range(1, args.strokes + 1):
            case = data(index)
            if index > 1:
                if not case.exists():
                    next_stroke(data(index - 1), case)
                extended(case)
            summary = simulate(case)
            if not (case / "video-check.json").exists() or (
                index == 1 and not (case / "validation.json").exists()
            ):
                render(case)
            if summary["coverage_middle"] >= 0.80:
                break


if __name__ == "__main__":
    main()
