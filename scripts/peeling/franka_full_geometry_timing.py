"""Measure a continuous prefix of the real full-length plan on the 2 mm material lattice."""

import json
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from peeling_env.franka_contact import CucumberContact

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--out", type=Path, default=Path("outputs/peeling/franka/resolution-material-probe")
)
out = parser.parse_args().out
out.mkdir(parents=True, exist_ok=True)
plan = Path("records/peeling-env/franka/preplanned/full-franka")
cfg = json.loads((plan / "plan-config.json").read_text())
with np.load(plan / "plan.npz") as d:
    t = d["time_s"][:276]
    p = d["xyz_m"][: len(t)]
    r = Rotation.from_quat(d["quat_xyzw"][: len(t)])
    phases = d["phase"][: len(t)]
    intervals = len(d["time_s"]) - 1
sim = CucumberContact(
    cfg["step_s"],
    len(t) - 1,
    p[0],
    r[0],
    front_extent=cfg["front_extent_m"],
    back_extent=cfg["back_extent_m"],
    tip_section=cfg["tip_section"],
    blade_station_m=cfg["blade_station_mm"] * 0.001,
    spacing=0.002,
    grouped_transfer=True,
)
assert len(sim.rest) == 23104
rows = []
stop = "prefix_end"
for i in range(1, len(t)):
    wp.synchronize()
    t0 = perf_counter()
    try:
        wrench, j = sim.advance(p[i - 1], r[i - 1], p[i], r[i], True)
    except FloatingPointError as exc:
        stop = str(exc)
        break
    wp.synchronize()
    rows.append(
        dict(
            t=float(t[i]),
            phase=str(phases[i]),
            wall=perf_counter() - t0,
            force=float(np.linalg.norm(wrench[:3])),
            min_J=j,
        )
    )
    if i % 50 == 0:
        print(rows[-1], flush=True)
groups = {}
for label, sel in [
    ("all_valid_after_warmup", rows[1:]),
    ("air", [x for x in rows[1:] if x["force"] == 0 and x["phase"] == "entry"]),
    ("loaded_entry", [x for x in rows if x["force"] > 0 and x["phase"] == "entry"]),
    ("early_flat", [x for x in rows if x["phase"] == "peel"]),
]:
    if not sel:
        continue
    cost = float(np.mean([x["wall"] for x in sel]))
    groups[label] = dict(
        samples=len(sel),
        wall_s_per_2ms=cost,
        projected_minutes_at_this_rate=cost * intervals / 60,
        required_speedup_for_600s_at_this_rate=cost * intervals / 600,
    )
result = dict(
    device=wp.get_device("cuda:0").name,
    study="2 mm MPM, 4 us, grouped transfers; full geometry, continuous path prefix; timings exclude setup, archival and rendering",
    count=len(sim.rest),
    planned_intervals=intervals,
    completed_prefix_s=rows[-1]["t"] if rows else 0,
    stop=stop,
    groups=groups,
    rows=rows,
)
(out / "full-2mm-prefix-timing.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
print(groups, flush=True)
