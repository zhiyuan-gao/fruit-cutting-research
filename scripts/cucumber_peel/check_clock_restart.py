"""Exercise both material-clock transitions on 40 ms of the same accepted demo."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from material import dump
from pause_collection import check as check_pause


def check(case):
    case = case.resolve()
    work = (case / "result.json").resolve().parent
    while (
        not (work / "state-500.npz").is_file()
        or json.loads((work / "config.json").read_text()).get("native_factor", 1) != 1
    ):
        launch = json.loads((work / "launch.json").read_text())
        if not launch["parent"] or launch["step"] < 500:
            raise ValueError("No accepted 1 s regular-timestep checkpoint in the stroke ancestry")
        work = (work / launch["parent"]).resolve()
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=case, prefix="peel-clock-restart-") as tmp:
        parent = work
        for start, end, factor in [(500, 510, 2), (510, 520, 1)]:
            check_pause()
            dest = Path(tmp) / str(factor) / "data"
            dest.mkdir(parents=True)
            for name in ["initial.npz", "stroke.npz", "lineage.npz", "plan.npz"]:
                (dest / name).symlink_to(os.path.relpath(case / name, dest))
            (dest.parent / "reference.npz").symlink_to(
                os.path.relpath(case.parent / "reference.npz", dest.parent)
            )
            cfg = json.loads((case / "config.json").read_text())
            cfg.update(native_factor=factor)
            dump(dest / "config.json", cfg)
            dump(dest / "launch.json", dict(parent=os.path.relpath(parent, dest), step=start))
            with (dest / "physics.log").open("w") as stream:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(here / "simulate.py"),
                        str(dest),
                        str(parent),
                        str(start),
                        str(factor),
                        str(end),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=dict(
                        os.environ,
                        PEEL_SAVE_EXIT_STATE="1",
                        OPENBLAS_NUM_THREADS="1",
                        OMP_NUM_THREADS="2",
                    ),
                )
            check_pause()
            if proc.returncode:
                raise RuntimeError((dest / "physics.log").read_text()[-5000:])
            result = json.loads((dest / "result.json").read_text())
            assert (
                result["status"] == "checkpoint"
                and result["completed_intervals"] == end
                and result["min_J"] > 0
            )
            with np.load(parent / "rollout.npz") as old, np.load(dest / "rollout.npz") as new:
                used = old["idx"] <= start
                np.testing.assert_array_equal(old["particles"][used], new["particles"][: sum(used)])
                old_cuts = old["break_tick"]
                prefix = (old_cuts > 0) & (old_cuts <= start * cfg["substeps_per_interval"])
                np.testing.assert_array_equal(new["break_tick"][prefix], old_cuts[prefix])
            with (
                np.load(parent / "joint-torques.npz") as old,
                np.load(dest / "joint-torques.npz") as new,
            ):
                for key in ("commanded_Nm", "applied_Nm", "measured_projected_Nm"):
                    np.testing.assert_array_equal(old[key][:start], new[key][:start])
            with np.load(parent / "controls.npz") as old, np.load(dest / "controls.npz") as new:
                if "target_quat_xyzw" in old:
                    np.testing.assert_array_equal(old["target_quat_xyzw"][:start+1], new["target_quat_xyzw"][:start+1])
            parent = dest
        dump(
            case / "clock-restart-check.json",
            dict(
                from_sim_s=1.0,
                fine_until_s=1.02,
                coarse_until_s=1.04,
                step_us=[4, 2, 4],
                accepted_particle_samples_match=True,
                accepted_joint_torques_match=True,
                prior_cut_timestamps_match=True,
                minimum_volume_ratio_including_prefix=result["min_J"],
            ),
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
