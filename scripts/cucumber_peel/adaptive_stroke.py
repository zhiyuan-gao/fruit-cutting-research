"""Run one recorded stroke with coarse steps and checkpoint-local inversion retries."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from material import dump
from restore import REGULAR_CHECKPOINT_INTERVALS


def checkpoint(case, upto):
    while case is not None:
        valid = [int(p.stem.split("-")[1]) for p in case.glob("state-*.npz")]
        valid = [i for i in valid if i <= upto]
        if valid:
            return case, max(valid)
        branch = json.loads((case / "launch.json").read_text())
        upto = min(upto, branch["step"])
        case = (case / branch["parent"]).resolve() if branch["parent"] else None
    return None, 0


def run(case):
    case = case.resolve()
    with (case / "clock.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run_locked(case)


def _run_locked(case):
    here = Path(__file__).resolve().parent
    attempts = case / "clock-attempts"
    attempts.mkdir(exist_ok=True)
    config = json.loads((case / "config.json").read_text())
    defaults = dict(
        cut_topology="bond_stencil",
        adaptive_clock="checkpoint_4us_2us",
        crack_opening_policy="Local grid connectivity and the replay mesh use the same directly blade-cut material bonds.",
    )
    if any(key not in config for key in defaults):
        config = {**defaults, **config}
        dump(case / "config.json", config)
    dt = config["dt_s"]
    block = REGULAR_CHECKPOINT_INTERVALS
    factor, parent, start, stop = 1, None, 0, None
    history = []
    env = dict(os.environ, PEEL_SAVE_EXIT_STATE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    monitor = here / "monitor.py"
    for number in range(1, 2 * config["intervals"] + 4):
        work = attempts / f"{number:03d}" / "data"
        work.mkdir(parents=True, exist_ok=True)
        for name in ("initial.npz", "lineage.npz", "stroke.npz", "plan.npz", "material-start.npz"):
            if (case / name).exists() and not (work / name).exists():
                (work / name).symlink_to(os.path.relpath(case / name, work))
        ref = work.parent / "reference.npz"
        if not ref.exists():
            ref.symlink_to(os.path.relpath(case.parent / "reference.npz", work.parent))
        launch = dict(
            parent=os.path.relpath(parent, work) if parent else None, step=start, stop=stop
        )
        cfg = dict(config, native_factor=factor)
        for name, value in [("config.json", cfg), ("launch.json", launch)]:
            if (work / name).exists():
                if json.loads((work / name).read_text()) != value:
                    raise ValueError(f"Incompatible saved attempt {work / name}")
            else:
                dump(work / name, value)
        process = work / "physics-process.json"
        if (
            not (work / "result.json").exists()
            or not process.is_file()
            or json.loads(process.read_text())["exit_code"]
        ):
            args = [
                sys.executable,
                str(here / "simulate.py"),
                str(work),
                str(parent or "-"),
                str(start),
                str(factor),
            ]
            if stop is not None:
                args.append(str(stop))
            subprocess.run(
                [sys.executable, str(monitor), str(work / "physics"), *args], check=True, env=env
            )
        result = json.loads((work / "result.json").read_text())
        end = result["completed_intervals"]
        history.append(
            dict(
                attempt=number,
                from_interval=start,
                to_interval=end,
                step_us=dt * 1e6 / factor,
                status=result["status"],
                failure=result.get("failure"),
                process_wall_s=json.loads((work / "physics-process.json").read_text())["wall_s"],
            )
        )
        dump(
            case / "clock-history.json",
            dict(attempts=history, total_process_s=sum(h["process_wall_s"] for h in history)),
        )
        if result["status"] == "complete":
            # Link only the accepted history from the final solver branch.
            for f in sorted(work.iterdir(), key=lambda path: path.name == "result.json"):
                if (
                    f.name not in ("launch.json", "config.json", "fine-clock")
                    and not (case / f.name).exists()
                ):
                    (case / f.name).symlink_to(f.relative_to(case))
            return
        if result["status"] == "checkpoint" and factor == 2:
            if end != stop or not (work / f"state-{end}.npz").exists():
                raise RuntimeError("Missing accepted state for the return to the regular timestep")
            parent, start, factor, stop = work, end, 1, None
        elif factor == 1 and result.get("failure_kind") == "material_inversion":
            parent, start = checkpoint(work, end)
            stop, factor = (end // block + 1) * block, 2
        else:
            raise RuntimeError(
                f"Stroke stopped at {end * config['control_s']:.3f}s: {result['failure']}"
            )
    raise RuntimeError("No forward progress")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
