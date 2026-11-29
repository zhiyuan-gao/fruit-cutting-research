"""Wall-clock supervision for a single Linux GPU collection worker."""

from contextlib import ExitStack
from copy import copy
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time


MAX_WALL_SECONDS = 600


def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def run_in_budget(worker, args, started):
    limit = args.wall_limit_s
    if not math.isfinite(limit) or not 0 < limit <= MAX_WALL_SECONDS:
        raise ValueError(f"wall-limit-s must be in (0, {MAX_WALL_SECONDS}]")
    deadline = started + limit
    # Leave time for killing the CUDA worker, publishing and container exit.
    worker_deadline = deadline - min(2.0, 0.1 * limit)

    def timeout():
        print(f"Episode stopped at the {limit:g} s budget; no trajectory published.", flush=True)
        raise SystemExit(124)

    if clock() >= worker_deadline:
        timeout()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Prevent concurrent attempts from mixing files in the same episode.
        lock = os.open(output, os.O_RDONLY)
        stack.callback(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        staged = copy(args)
        staged.out = Path(stack.enter_context(TemporaryDirectory(dir=output)))
        if args.record_motion:
            motion = Path(args.record_motion)
            if motion.suffix != ".npz":
                motion = Path(str(motion) + ".npz")
            motion.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(TemporaryDirectory(dir=motion.parent))
            staged.record_motion = Path(folder) / "motion.npz"
        process = multiprocessing.get_context("spawn").Process(target=worker, args=(staged,))
        process.start()
        try:
            process.join(max(0, worker_deadline - clock()))
            if process.is_alive() or clock() >= worker_deadline:
                timeout()
            if process.exitcode != 0:
                raise SystemExit(process.exitcode if process.exitcode > 0 else 1)
        finally:
            if process.is_alive():
                process.kill()
                process.join()
            process.close()

        result_file = staged.out / "result.json"
        result = json.loads(result_file.read_text())
        result["wall_time_s"] = clock() - started
        result["wall_limit_s"] = limit
        result_file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if clock() >= deadline:
            timeout()
        # Trajectory and optional replay have finished writing. Publish the
        # result manifest last, so a timeout never marks partial data complete.
        if args.record_motion:
            staged.record_motion.replace(motion)
        (staged.out / "trajectory.npz").replace(output / "trajectory.npz")
        result_file.replace(output / "result.json")
        return result
