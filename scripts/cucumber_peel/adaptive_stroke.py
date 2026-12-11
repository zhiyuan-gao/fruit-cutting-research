"""Run one recorded stroke with coarse steps and checkpoint-local inversion retries."""

import fcntl
import numpy as np
import json
import os
from pathlib import Path
from pause_collection import check as check_pause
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


def tracking_checkpoint(work, end, *, before_overload=False):
    """Restart from the latest state at which the arm was still tracking the lane."""
    candidates = sorted(
        work.glob("state-*.npz"), key=lambda path: int(path.stem.split("-")[1]), reverse=True
    )
    for path in candidates:
        step = int(path.stem.split("-")[1])
        if step >= end:
            continue
        with np.load(path) as state:
            feed = json.loads(state["controller"].item()).get("feed_state", {})
            if before_overload and np.linalg.norm(state["wrench"][:3]) > 100.0:
                continue
        if feed.get("lag", 1.0) < 0.003 and feed.get("rate", 0.0) >= 0.5:
            return work, step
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
    block = config.get("checkpoint_control_intervals", REGULAR_CHECKPOINT_INTERVALS)
    factor, parent, start, stop = 1, None, 0, None
    prefix_file = case / "prefix-source.json"
    prefix = json.loads(prefix_file.read_text()) if prefix_file.is_file() else None
    if prefix:
        parent = (case / prefix["parent"]).resolve()
        start = int(prefix["step"])
        if not (parent / f"state-{start}.npz").is_file():
            raise FileNotFoundError(f"Missing measured prefix state in {parent}")
    history = []
    flatten = config.get("flatten_under_load", False)
    balance = config.get("balance_rake", False)
    tangent_exit = config.get("tangent_exit", False)
    timed_lift = config.get("timed_exit_lift", False)
    speed_guard = config.get("limit_tracking_from_s")
    withdrawal_rate = config.get("withdrawal_rate_factor", 1.0)
    env = dict(os.environ, PEEL_SAVE_EXIT_STATE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    monitor = here / "monitor.py"
    for number in range(1, 2 * config["intervals"] + 4):
        check_pause()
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
        if flatten:
            cfg["flatten_under_load"] = True
        if balance:
            cfg["balance_rake"] = True
        if tangent_exit:
            cfg["tangent_exit"] = True
        if timed_lift:
            cfg["timed_exit_lift"] = True
        if speed_guard is not None:
            cfg["limit_tracking_from_s"] = speed_guard
        if withdrawal_rate != 1.0:
            cfg["withdrawal_rate_factor"] = withdrawal_rate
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
        overspeed = (result.get("actual_max_joint_speed_ratio") or 0) > 1.01
        speed_failure = "measured joint speed exceeded the rated limit" if overspeed else None
        history.append(
            dict(
                attempt=number,
                from_interval=start,
                to_interval=end,
                step_us=dt * 1e6 / factor,
                flatten_under_load=bool(flatten),
                balance_rake=bool(balance),
                tangent_exit=bool(tangent_exit),
                timed_exit_lift=bool(timed_lift),
                status="rejected_speed" if overspeed else result["status"],
                failure=speed_failure or result.get("failure"),
                limit_tracking_from_s=speed_guard,
                withdrawal_rate_factor=withdrawal_rate,
                process_wall_s=json.loads((work / "physics-process.json").read_text())["wall_s"],
            )
        )
        dump(
            case / "clock-history.json",
            dict(
                attempts=history,
                prefix=prefix,
                total_process_s=sum(h["process_wall_s"] for h in history),
            ),
        )
        check_pause()
        if result["status"] == "paused":
            if not (work / f"state-{end}.npz").is_file():
                raise RuntimeError("Missing cooperative pause checkpoint")
            parent, start = work, end
            if factor > 1 and stop is not None and end >= stop:
                factor, stop = 1, None
            continue
        if not os.environ.get("PEEL_DEFER_RENDER") == "1" and not config.get("prescribed_pose_commands") and (result["status"] == "partial" or overspeed) and not (work / "partial-video.json").exists():
            from run import render
            if end > 0:
                render(work, diagnostic=True)
        if overspeed and speed_guard is None:
            with np.load(work / "joint-torques.npz") as joints:
                ratio = joints["peak_velocity_ratio"]
            first = int(np.flatnonzero(ratio > 1.0)[0])
            before = np.flatnonzero(ratio[:first] < 0.9)
            parent, start = checkpoint(work, int(before[-1]) + 1 if len(before) else 0)
            speed_guard = start * config["control_s"]
            factor, stop = 1, None
            print(f"Retrying from {speed_guard:.3f}s with bounded joint tracking speed; measured peak was {result['actual_max_joint_speed_ratio']:.3f} times rated speed", flush=True)
            continue
        if overspeed:
            raise RuntimeError(speed_failure)
        if result["status"] == "complete":
            # Link only the accepted history from the final solver branch.
            for f in sorted(work.iterdir(), key=lambda path: path.name == "result.json"):
                if (
                    f.name not in ("launch.json", "config.json", "fine-clock")
                    and not (case / f.name).exists()
                ):
                    (case / f.name).symlink_to(f.relative_to(case))
            return
        if result["status"] == "checkpoint" and factor in (2, 4):
            if end != stop or not (work / f"state-{end}.npz").exists():
                raise RuntimeError("Missing accepted state for the return to the regular timestep")
            parent, start, factor, stop = work, end, 1, None
        elif (
            not balance
            and config.get("load_feedback")
            and "mechanical feed" in str(result.get("failure"))
        ):
            parent, start = tracking_checkpoint(work, end, before_overload=flatten)
            balance = flatten
            factor, stop, flatten = 1, None, True
        elif balance and not timed_lift and "mechanical feed" in str(result.get("failure")):
            with np.load(work / "controls.npz") as controls:
                phases = controls["phase"]
            if phases[-1] != "exit":
                raise RuntimeError(
                    f"Stroke stalled before withdrawal at {end * config['control_s']:.3f}s"
                )
            first_exit = int(np.flatnonzero(phases == "exit")[0])
            parent, start = checkpoint(work, first_exit - 1)
            timed_lift = tangent_exit
            factor, stop, tangent_exit = 1, None, True
        elif factor in (1, 2) and result.get("failure_kind") == "material_inversion":
            parent, start = checkpoint(work, end)
            stop, factor = (end // block + 1) * block, 2 * factor
        elif not config.get("prescribed_pose_commands") and factor == 4 and withdrawal_rate == 1.0 and result.get("failure_kind") == "material_inversion":
            with np.load(work / "controls.npz") as controls:
                phases = controls["phase"]
            if phases[-1] != "exit":
                raise RuntimeError(f"Material inversion before withdrawal: {result['failure']}")
            parent, start = checkpoint(work, int(np.flatnonzero(phases == "exit")[0]) - 1)
            withdrawal_rate, stop, factor = 0.5, None, 1
            print(f"Retrying the same exit at half the axial and lifting rate from {start * config['control_s']:.3f}s", flush=True)
        else:
            raise RuntimeError(
                f"Stroke stopped at {end * config['control_s']:.3f}s: {result['failure']}"
            )
    raise RuntimeError("No forward progress")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
