"""Measure the first few controller intervals of a saved stroke without rendering."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from peeling_env.franka_contact import CucumberContact


def measure(plan, out, window_halfwidth_mm, grouped):
    cfg = json.loads((plan / "plan-config.json").read_text())
    with np.load(plan / "plan.npz") as data:
        xyz = data["xyz_m"][:7]
        rot = Rotation.from_quat(data["quat_xyzw"][:7])
    s = CucumberContact(
        cfg["step_s"],
        len(xyz) - 1,
        xyz[0],
        rot[0],
        front_extent=cfg["front_extent_m"],
        back_extent=cfg["back_extent_m"],
        tip_section=cfg["tip_section"],
        blade_station_m=cfg["blade_station_mm"] * 0.001,
        window_halfwidth_m=window_halfwidth_mm * 0.001 if window_halfwidth_mm else None,
        grouped_transfer=grouped,
    )
    times = []
    forces = []
    for i in range(1, len(xyz)):
        wp.synchronize()
        start = perf_counter()
        wrench, _ = s.advance(xyz[i - 1], rot[i - 1], xyz[i], rot[i], True)
        wp.synchronize()
        times.append(perf_counter() - start)
        forces.append(float(np.linalg.norm(wrench[:3])))
    # First interval warms the graph and is excluded from steady timing.
    result = dict(
        particles=len(s.rest),
        active_particles=int(s.window.active.sum()) if s.window else len(s.rest),
        step_s=cfg["step_s"],
        window_halfwidth_mm=window_halfwidth_mm,
        grouped_transfer=grouped,
        seconds_per_interval=times,
        mean_wall_s=float(np.mean(times[1:])),
        force_N=forces,
        measurement="First 12 ms of the prescribed route, before material contact; excludes scene setup and recording.",
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--window-halfwidth-mm", type=float)
    p.add_argument("--grouped-transfer", action="store_true")
    a = p.parse_args()
    measure(a.plan, a.out, a.window_halfwidth_mm, a.grouped_transfer)
