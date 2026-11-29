"""Compare the valid part of an MPM stroke with the commands saved before the cut."""

import argparse
import json
from pathlib import Path

import numpy as np


def check(folder):
    report = json.loads((folder / "result.json").read_text())
    with np.load(folder / "plan.npz") as path, np.load(folder / "stroke.npz") as stroke:
        trace = stroke["trace"]
        n = len(trace)
        size = len(path["time_s"])
        reached = report["stop"] == "finished" and n == size
        if not 0 < n <= size or reached != report["reached_endpoint"]:
            raise ValueError("Trace length is inconsistent with the reported endpoint")
        t, p, q = (path[key][:n] for key in ("time_s", "xyz_m", "quat_xyzw"))
        phases = stroke["phase"]
        np.testing.assert_array_equal(phases, path["phase"][:n])
        np.testing.assert_array_equal(trace[:, 0], t)
        np.testing.assert_allclose(trace[:, 1:4], p, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            np.abs((trace[:, 4:8] * q).sum(axis=1)), 1, atol=1e-12, rtol=0
        )
        contact = stroke["contacting_pulp_points"] > 0
        penetration = trace[:, 8]
    flat = phases == "peel"

    def first_gap(mask):
        idx = np.flatnonzero(mask)
        if not len(idx):
            return None
        k = idx[0]
        return dict(
            time_s=float(t[k]),
            phase=str(phases[k]),
            axial_mm_traveled_after=float((p[k, 2] - p[-1, 2]) * 1000),
        )

    return dict(
        reached_endpoint=reached,
        planned_commands=size,
        verified_commands=len(t),
        axial_travel_mm=float((p[0, 2] - p[-1, 2]) * 1000),
        flat_nonpositive_depth_samples=int((flat & (penetration <= 0)).sum()),
        flat_missing_interface_samples=int((flat & ~np.isfinite(penetration)).sum()),
        first_nonpositive_flat_depth_after_entry=first_gap(
            flat & (penetration <= 0) & (t >= report["entry"]["time_s"])
        )
        if report["entry"]
        else None,
        first_no_pulp_impulse_after_contact=first_gap(
            ~contact & np.logical_or.accumulate(contact)
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = check(args.folder)
    audit = json.dumps(result, indent=2) + "\n"
    (args.folder / "path-check.json").write_text(audit)
    print(audit, end="")
    if not result["reached_endpoint"]:
        raise SystemExit(1)
