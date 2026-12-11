"""Exercise the coupled CUDA/CPU path, checkpoint and restore on an intact input bundle."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from .common import ROOT, read, save
from .collect import lock, materialize


def check(bundle, out):
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT / "scripts/cucumber_peel"))
    from verify_single import compare_recorded_prefix
    from prepare import install_scene_assets

    (ROOT / ".cache").mkdir(exist_ok=True)
    with lock(ROOT / ".cache/peel-scene-prepare.lock", wait=True):
        install_scene_assets()
    materialize(bundle, out, read(bundle / "bundle.json")["model"])
    source = out / "stroke-001/data"
    case = out / "resume/stroke-001/data"
    case.mkdir(parents=True)
    for name in (
        "config.json",
        "initial.npz",
        "stroke.npz",
        "lineage.npz",
        "plan.npz",
        "kitchen-heights.npz",
        "../reference.npz",
    ):
        dest = case / name
        dest.symlink_to(os.path.relpath(source / name, dest.parent))
    checkpoint, stop = 14, 17
    prefix = dict(parent=os.path.relpath(source, case), step=checkpoint)
    save(case / "launch.json", prefix)
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PEEL_SAVE_EXIT_STATE="1",
        PEEL_DEFER_RENDER="1",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("PEEL_COLLECTION", None)
    env.pop("PEEL_DEADLINE", None)
    for folder, parent, start, end in [
        (source, "-", 0, checkpoint), (case, str(source), checkpoint, stop)
    ]:
        with (folder / "test.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    ROOT / "scripts/cucumber_peel/simulate.py",
                    folder,
                    parent,
                    str(start),
                    "1",
                    str(end),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        result = read(folder / "result.json")
        if (
            result["status"] != "checkpoint"
            or result["completed_intervals"] != end
            or not (folder / f"state-{end}.npz").is_file()
        ):
            raise ValueError(f"Incomplete physics smoke checkpoint at {folder}")
    checked = compare_recorded_prefix(case, prefix, read(source / "config.json")["substeps_per_interval"])
    with np.load(case / "joint-torques.npz") as torques:
        for field in ("commanded_Nm", "applied_Nm", "measured_projected_Nm"):
            values = torques[field]
            if values.shape != (stop, 4, 7) or not np.isfinite(values).all():
                raise ValueError(f"Incomplete torque channel {field}")
    save(
        out / "smoke.json",
        dict(
            passed=True,
            model=read(bundle / "bundle.json")["model"],
            restored_interval=checkpoint,
            prefix_check=checked,
            completed_intervals=stop,
            simulated_s=result["valid_sim_s"],
        ),
    )
    print(out / "smoke.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    check(args.bundle.resolve(), args.output.resolve())
