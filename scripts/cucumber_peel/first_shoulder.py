"""Generate a shoulder entry on the intact cucumber with the follow-up planner."""

from pathlib import Path
import json
import numpy as np
from material import BASE, dump
from geometry import planned_cut_span_mm
from next_stroke import make_reference
from prepare import sha
from withdraw import extended


def build(case):
    cfg = json.loads((case / "config.json").read_text())
    if (case / "clock-attempts").exists():
        raise ValueError("A stroke is already in progress")
    with np.load(BASE / "stroke.npz") as data:
        stroke = dict(data)
    with np.load(BASE / "surface.npz") as data:
        surface = dict(data)
    rest = stroke["rest"]
    trace, phase, ratio = make_reference(
        surface, np.ones(len(rest), bool), rest, rest, 0.0, np.zeros(3), case, inset_caps=True
    )
    np.savez_compressed(case / "stroke.npz", **dict(stroke, trace=trace, phase=phase))
    cfg["robot"] = "Franka PhysX articulation in Isaac Sim 5.1; two-way Taichi coupling at 500 Hz"
    cfg["robot_drive"]["package"] = "Isaac Sim 5.1 / PhysX"
    cfg.pop("nominal_exit_s", None)
    cfg.update(
        intervals=len(trace) - 1,
        duration_s=float(trace[-1, 0]),
        nominal_speed_ratio=ratio,
        route_variant="inset_shoulder",
        working_depth_mm=2.85,
        entry_depth_cap_mm=4.3,
        axial_mm=planned_cut_span_mm(case),
        nominal_rake_deg=18.0,
        flatten_under_load=True,
        balance_rake=True,
        tangent_exit=True,
        detached_support=True,
        compensated_advection=True,
        online_unjam=True,
        screen_routes=True,
        contact_observation="gpu",
        limit_tracking_from_s=0.0,
        path="Longitudinal shoulder entry, with depth and blade angle adjusted from measured load",
    )
    dump(case / "config.json", cfg)
    extended(case)
    names = (
        "initial.npz",
        "stroke.npz",
        "plan.npz",
        "lineage.npz",
        "config.json",
        "../reference.npz",
    )
    dump(
        case.parent / "derived-inputs.json",
        dict(
            seed=sha(BASE / "inputs.sha256.json"), sha256={name: sha(case / name) for name in names}
        ),
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
