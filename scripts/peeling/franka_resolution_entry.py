"""Compare particle spacing and tissue stiffness on the same prescribed cucumber entry."""

import json
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from peeling_env import franka_contact as module
from peeling_env import physics
from peeling_env.fruit import DEFAULT_PROFILE, peeling_material

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("counts", "reference", "pulp", "coarse"))
parser.add_argument(
    "--out", type=Path, default=Path("outputs/peeling/franka/resolution-material-probe")
)
args = parser.parse_args()
mode = args.mode
out = args.out
out.mkdir(parents=True, exist_ok=True)
base = Path("records/peeling-env/franka/preplanned")
mat = peeling_material("cucumber", DEFAULT_PROFILE)


def plan(name):
    return json.loads((base / name / "plan-config.json").read_text())


def rest(cfg, mm):
    return physics.patch(
        mm * 0.001,
        0.0115,
        cfg["back_extent_m"],
        material=mat,
        front_extent=cfg["front_extent_m"],
        tip_section=cfg["tip_section"],
    )


if mode == "counts":
    data = {}
    for name, directory in [("60mm", "60mm"), ("full-mpm", "full-franka")]:
        rows = []
        for mm in (1, 1.5, 1.6, 2, 2.5, 2.8, 3):
            xyz, skin, _, prop, _ = rest(plan(directory), mm)
            rows.append(
                dict(
                    spacing_mm=mm,
                    total=len(xyz),
                    outer=int(skin.sum()),
                    mass_g=float(prop[:, 0].sum() * (mm * 0.001) ** 3 * 1000),
                )
            )
        data[name] = rows
    (out / "counts.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data, flush=True)
    raise SystemExit(0)

cfg = plan("60mm")
mm = 1.6 if mode == "coarse" else 1.0
if mode == "pulp":
    mat["Peel"] = mat["Pulp"].copy()
with np.load(base / "60mm" / "plan.npz") as d:
    t, xyz, q = (
        d["time_s"][:81],
        d["xyz_m"][:81],
        Rotation.from_quat(d["quat_xyzw"][:81]),
    )

s = module.CucumberContact(
    cfg["step_s"],
    len(t) - 1,
    xyz[0],
    q[0],
    front_extent=cfg["front_extent_m"],
    back_extent=cfg["back_extent_m"],
    tip_section=cfg["tip_section"],
    blade_station_m=cfg["blade_station_mm"] * 0.001,
    spacing=mm * 0.001,
    material=mat,
    grouped_transfer=True,
)
assert np.isclose(s.dt, 4e-6) and np.isclose(s.model.p.radius, mm * 0.0005)
rows = []
stop = "end_of_entry_probe"
for i in range(1, len(t)):
    wp.synchronize()
    start = perf_counter()
    try:
        wrench, j = s.advance(xyz[i - 1], q[i - 1], xyz[i], q[i], True)
    except FloatingPointError as exc:
        stop = str(exc)
        break
    wp.synchronize()
    rows.append(
        dict(
            t=float(t[i]),
            seconds=perf_counter() - start,
            force_N=float(np.linalg.norm(wrench[:3])),
            min_J=j,
        )
    )
focus = [r for r in rows if 0.100 < r["t"] <= 0.160]
result = dict(
    mode=mode,
    spacing_mm=mm,
    points=len(s.rest),
    step_us=s.dt * 1e6,
    stop=stop,
    largest_step_from_elastic_wave_us=s.numerics["cfl_limit_s"] * 1e6,
    cuda="grouped, no moving window",
    simulated_ms=(rows[-1]["t"] * 1000 if rows else 0),
    sampled_windows=len(focus),
    wall_s_per_2ms=float(np.mean([r["seconds"] for r in focus])) if focus else None,
    mean_force_magnitude_N=float(np.mean([r["force_N"] for r in focus]))
    if focus
    else None,
    times=rows,
)
(out / (mode + ".json")).write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
print({k: v for k, v in result.items() if k != "times"}, flush=True)
