"""Observe a short continuation of an inverted MPM state, outside demonstration collection."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from peeling_env.franka_contact import CucumberContact


def probe(folder, plan, halfwidth_mm):
    cfg = json.loads((plan / "plan-config.json").read_text())
    with np.load(plan / "plan.npz") as d:
        t, xyz, rot = d["time_s"], d["xyz_m"], Rotation.from_quat(d["quat_xyzw"])
    sim = CucumberContact(
        cfg["step_s"],
        len(t) - 1,
        xyz[0],
        rot[0],
        front_extent=cfg["front_extent_m"],
        back_extent=cfg["back_extent_m"],
        tip_section=cfg["tip_section"],
        blade_station_m=cfg["blade_station_mm"] * 0.001,
        window_halfwidth_m=halfwidth_mm * 0.001,
    )
    m = sim.model
    # A failed interval has already advanced the GPU state; the independent probe
    # can examine that state and the next commands without clearing damage or F.
    before = deque(maxlen=10)
    rows = []
    first = None
    end_time = 0.0
    axial_mm = 0.0
    lowest_j = None
    previous_peak = 0.0
    deadline = float(os.environ["PEELING_LAUNCH_UPTIME_S"]) + 580.0
    folder.mkdir(parents=True, exist_ok=True)
    reason = "endpoint"
    for i in range(1, len(t)):
        if time.clock_gettime(time.CLOCK_BOOTTIME) >= deadline:
            reason = "wall_budget"
            break
        start = sim.tick
        try:
            sim.advance(xyz[i - 1], rot[i - 1], xyz[i], rot[i], True)
        except FloatingPointError:
            # Inspect the actual logs. Only negative J is eligible for continuation.
            pass
        end = sim.tick
        j = m.log.min_j[start:end].numpy()
        f = (
            m.log.force_impulse[start:end].numpy().astype(float).sum(axis=0)
            / cfg["step_s"]
        )
        invalid = np.flatnonzero(j <= 0)
        row = dict(
            time_s=float(t[i]),
            axial_mm=float(1000 * (xyz[0, 2] - xyz[i, 2])),
            min_J=float(np.min(j)) if np.isfinite(j).all() else None,
            inverted_substeps=len(invalid),
            force_N=float(np.linalg.norm(f)) if np.isfinite(f).all() else None,
            cut_bonds_at_last_topology_poll=int(np.count_nonzero(~sim.intact)),
            components_at_last_topology_poll=int(np.unique(sim.pieces.piece).size),
        )
        end_time, axial_mm = row["time_s"], row["axial_mm"]
        if row["min_J"] is not None:
            lowest_j = row["min_J"] if lowest_j is None else min(lowest_j, row["min_J"])
        if first is None and invalid.size:
            first = float((start + invalid[0] + 1) * sim.dt)
            rows.extend(before)
            print(f"First nonpositive volume at {first:.6f} s", flush=True)
        v = m.p.v.numpy()
        row["end_max_speed_m_s"] = (
            float(np.linalg.norm(v.astype("f8"), axis=1).max())
            if np.isfinite(v).all()
            else None
        )
        if first is not None:
            F = m.p.F.numpy()
            det = np.linalg.det(F.astype("f8")) if np.isfinite(F).all() else None
            row.update(
                end_inverted_points=int((det <= 0).sum()) if det is not None else None,
                end_min_J=float(det.min()) if det is not None else None,
            )
            if det is not None:
                row["end_inverted_skin_points"] = int(((det <= 0) & sim.skin).sum())
            rows.append(row)
        else:
            before.append(row)
            if row["force_N"] is not None:
                previous_peak = max(previous_peak, row["force_N"])
        if i % 100 == 0:
            print(
                f"{end_time:.3f} s, {axial_mm:.1f} mm, minimum J so far {lowest_j}",
                flush=True,
            )
        if (
            row["force_N"] is None
            or row["min_J"] is None
            or row["end_max_speed_m_s"] is None
            or m.history.h.max_count.numpy()[0] > m.history.h.partner.shape[2]
            or (first is not None and row["end_min_J"] is None)
        ):
            reason = "nonfinite_or_contact_overflow"
            break
        if first is not None:
            if row["end_max_speed_m_s"] > 25.0:
                reason = "diagnostic_speed_limit"
                break
            if t[i] >= first + 0.04:
                reason = "40_ms_followup"
                break
    result = dict(
        diagnostic_only=True,
        window_halfwidth_mm=halfwidth_mm,
        first_inverted_s=first,
        peak_force_before_inverted_interval_N=previous_peak,
        stopped_for=reason,
        lowest_J=lowest_j,
        last_time_s=end_time,
        axial_mm=axial_mm,
        rows=rows if first is not None else list(before),
    )
    (folder / "inversion.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--window-halfwidth-mm", type=float, default=18.0)
    a = p.parse_args()
    probe(a.out, a.plan, a.window_halfwidth_mm)
