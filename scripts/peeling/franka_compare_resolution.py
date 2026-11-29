"""Check the common knife commands and summarize completed and truncated coarse runs."""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--study",
    type=Path,
    default=Path("outputs/peeling/franka/resolution-material-probe"),
)
parser.add_argument(
    "--fine",
    type=Path,
    default=Path("outputs/peeling/franka/optimization-60mm/grouped"),
)
args = parser.parse_args()
folder = args.study
with np.load(Path("records/peeling-env/franka/preplanned/60mm/plan.npz")) as data:
    plan = {k: data[k] for k in ["time_s", "xyz_m", "quat_xyzw", "phase"]}
runs = {}
for name, path in [
    ("fine_4us", args.fine),
    ("coarse_4us", folder / "full-60mm-4us"),
    ("coarse_5us", folder / "full-60mm-5us"),
    ("coarse_2mm_4us", folder / "full-60mm-2mm-4us"),
]:
    report = json.loads((path / "result.json").read_text())
    strip = json.loads((path / "strip-length.json").read_text())
    with np.load(path / "stroke.npz") as data:
        trace = data["trace"]
        n = len(trace)
        np.testing.assert_array_equal(trace[:, 0], plan["time_s"][:n])
        np.testing.assert_array_equal(trace[:, 1:4], plan["xyz_m"][:n])
        np.testing.assert_allclose(
            abs((trace[:, 4:8] * plan["quat_xyzw"][:n]).sum(axis=1)),
            1,
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_array_equal(data["phase"], plan["phase"][:n])
        forces = np.linalg.norm(trace[:, 13:16], axis=1)
        flat = data["phase"] == "peel"
        strip_data = strip["longest"]
        dt_us = float(data["dt"]) * 1e6
        if name.startswith("coarse"):
            assert np.isclose(dt_us, 5 if name == "coarse_5us" else 4)
            assert len(data["rest"]) == (4282 if name == "coarse_2mm_4us" else 7378)
        runs[name] = dict(
            points=len(data["rest"]),
            step_us=dt_us,
            valid_samples=n,
            endpoint=report["reached_endpoint"],
            valid_travel_mm=report["executed_axial_mm"],
            stop=report["stop"],
            peel_phase_mean_force_N=float(forces[flat].mean()) if flat.any() else None,
            peak_force_N=float(forces.max()),
            min_valid_volume_ratio=strip["min_J"],
            strip_mm=strip_data["length_mm"],
            skin_on_strip=strip_data.get("total_skin_points", 0),
            flesh_on_strip=strip_data.get("flesh_points", 0),
            seconds=float((path / "wall-seconds.txt").read_text()),
        )
        if runs[name]["endpoint"]:
            assert n == len(plan["time_s"])
text = json.dumps(runs, indent=2, allow_nan=False)
(folder / "complete-comparison.json").write_text(text + "\n")
print(text)
