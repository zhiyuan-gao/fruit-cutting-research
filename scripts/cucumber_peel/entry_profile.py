"""Refit the existing first-stroke path to a shallower entry and retime it against joint limits."""

import argparse
from pathlib import Path
import json
import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from panda import Panda, WORLD


def build(seed, elbow, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(seed / "plan.npz") as data:
        plan = dict(data)
    with np.load(seed / "stroke.npz") as data:
        stroke = dict(data)
    with np.load(elbow) as data:
        ref = dict(data)
    cfg = json.loads((seed / "config.json").read_text())
    dt = cfg["control_s"]
    p = plan["xyz_m"].copy()
    z = p[:, 2]
    depth = plan["depth_m"]
    work = 0.0029
    peak = 0.0040
    adjusted = depth.copy()
    inside = depth > 0
    adjusted[inside] = np.interp(depth[inside], [0, 0.00325, depth.max()], [0, work, peak])
    section = plan["center_section_z_top_bottom_m"]
    roof = PchipInterpolator(section[:, 0], section[:, 1], extrapolate=False)
    slope = (roof(z + 0.003) - roof(z - 0.003)) / 0.006
    # Lower the peak depth at the same axial positions. The surface crossings stay fixed.
    p[:, 1] += (depth - adjusted) * np.hypot(1.0, slope)
    rotation = Rotation.from_rotvec([np.deg2rad(5), 0, 0]) * Rotation.from_quat(plan["quat_xyzw"])
    panda = Panda(elbow)
    q = np.array(
        [
            panda.ik(seedq, x, r)
            for seedq, x, r in zip(ref["q"], WORLD.apply(p) + ref["origin"], WORLD * rotation)
        ]
    )
    if np.any((q < panda.limits[:, 0]) | (q > panda.limits[:, 1])):
        raise ValueError("Joint position limit")
    frac = np.max(abs(np.diff(q, axis=0)) / (dt * ref["q_limits"]), axis=1)
    scale = np.maximum(
        1.0, ndimage.gaussian_filter1d(ndimage.maximum_filter1d(frac / 0.67, 65), 10)
    )
    scale = np.maximum(scale, frac / 0.67)
    tc = np.r_[0, np.cumsum(dt * scale)]
    t = np.arange(int(np.ceil(tc[-1] / dt)) + 1) * dt
    tc *= t[-1] / tc[-1]
    axis = np.arange(len(q))
    sample = np.interp(t, tc, axis)

    def interp(arr):
        return np.stack([np.interp(sample, axis, col) for col in arr.T], axis=1)

    xyz = interp(p)
    qq = interp(q)
    quat = Slerp(axis, rotation)(sample).as_quat()
    phase = plan["phase"][np.ceil(sample).astype(int)]
    plan.update(
        time_s=t, xyz_m=xyz, quat_xyzw=quat, depth_m=np.interp(sample, axis, adjusted), phase=phase
    )
    ref.update(q=qq, time_s=t)
    stroke.update(trace=np.c_[t, xyz, quat], phase=phase)
    cfg.update(
        working_depth_mm=work * 1000,
        entry_depth_cap_mm=peak * 1000,
        nominal_rake_deg=15.0,
        nominal_exit_s=float(tc[round(cfg["nominal_exit_s"] / dt)]),
        intervals=len(t) - 1,
        duration_s=float(t[-1]),
        load_feedback=True,
        nominal_speed_ratio=float(np.max(abs(np.diff(qq, axis=0)) / (dt * ref["q_limits"]))),
    )
    for name, val in [("plan", plan), ("reference", ref), ("stroke", stroke)]:
        np.savez_compressed(destination / (name + ".npz"), **val)
    (destination / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print("nominal time and speed ratio", t[-1], cfg["nominal_speed_ratio"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("seed", "elbow", "destination"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    build(args.seed, args.elbow, args.destination)
