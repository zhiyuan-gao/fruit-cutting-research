"""Slow down a saved knife path where the offline Franka IK exceeds its speed limit."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from peeling_env.franka_path import KnifePath


def retime(source, out, fraction):
    if source.resolve() == out.resolve() or (out / "plan.npz").exists():
        raise ValueError("Use a new plan directory to preserve the input and its audit")
    if not 0 < fraction <= 1:
        raise ValueError("Expected a joint speed fraction in (0, 1]")
    path = KnifePath.load(source)
    cfg = json.loads((source / "plan-config.json").read_text())
    with np.load(source / "planned-joints.npz") as joints:
        if not np.array_equal(joints["time_s"], path.time_s):
            raise ValueError(
                "The joint trajectory and knife plan have different clocks"
            )
        delta_q = np.abs(np.diff(joints["joint_pos_rad"], axis=0))
        relative_speed = delta_q / np.diff(path.time_s)[:, None]
        relative_speed /= joints["joint_velocity_limits_rad_s"]
    # Retain every original knot, inserting uniform 2 ms intervals where needed.
    intervals = np.maximum(1, np.ceil(relative_speed.max(axis=1) / fraction)).astype(
        int
    )
    knots = np.arange(len(path.time_s))
    extended = np.r_[0, intervals.cumsum()]
    clock = np.arange(extended[-1] + 1)
    index = np.interp(clock, extended, knots)
    xyz = np.column_stack([np.interp(index, knots, col) for col in path.xyz_m.T])
    quat = Slerp(knots, Rotation.from_quat(path.quat_xyzw))(index).as_quat()
    quat[extended] = path.quat_xyzw
    phases = path.phase[np.searchsorted(extended, clock)]
    result = KnifePath(
        clock * cfg["step_s"], xyz, quat, phases, np.interp(index, knots, path.depth_m)
    )
    with np.load(source / "plan.npz") as data:
        result.save(out, data["center_section_z_top_bottom_m"], data["rind_m"])
    cfg["retiming"] = dict(
        joint_speed_fraction=fraction,
        original_duration_s=float(path.time_s[-1]),
        retimed_duration_s=float(result.time_s[-1]),
    )
    (out / "plan-config.json").write_text(json.dumps(cfg, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--speed-fraction", type=float, default=0.85)
    args = parser.parse_args()
    retime(args.source, args.out, args.speed_fraction)
