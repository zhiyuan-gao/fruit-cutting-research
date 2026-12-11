"""Screen a new first meridian on the original intact material after an inversion."""

from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
from geometry import planned_cut_span_mm
from handoff import unloaded
from material import dump
from next import plan
from pause_collection import check as check_pause


def prepare(case, pending):
    cfg = json.loads((case / "config.json").read_text())
    with (
        np.load(case / "stroke.npz") as s,
        np.load(case / "surface.npz") as surf,
        np.load(case / "lineage.npz") as l,
    ):
        stroke, surface, lineage = dict(s), dict(surf), dict(l)
    rest = stroke["rest"]
    np.testing.assert_array_equal(lineage["pids"], np.arange(len(rest)))
    np.testing.assert_array_equal(lineage["eids"], np.arange(len(stroke["edges"])))
    if (
        (case / "material-start.npz").exists()
        or float(lineage["angle"]) != 0.0
        or np.any(lineage["translation"])
    ):
        raise ValueError("First meridian retry requires the intact, unrotated fruit")
    used = {float(cfg.get("cut_meridian_deg", 0.0))}
    for p in case.parents[1].glob("rejected-stroke-001-angle-*/data/config.json"):
        used.add(float(json.loads(p.read_text()).get("cut_meridian_deg", 0.0)))
    live = np.ones(len(rest), bool)
    for degrees in (20.0, -20.0, 35.0, -35.0):
        if degrees in used:
            continue
        check_pause()
        with tempfile.TemporaryDirectory(dir=case.parents[1]) as tmp:
            stage = Path(tmp) / "first"
            data = stage / "data"
            data.mkdir(parents=True)
            angle = np.deg2rad(degrees)
            try:
                trace, phase, speed = plan(
                    surface,
                    live,
                    rest,
                    rest,
                    0.0,
                    np.zeros(3),
                    data,
                    assembly_reference=case.parent / "reference.npz",
                    meridian_offset_rad=angle,
                )
            except ValueError as err:
                print(f"Skipped first meridian {degrees:g} degrees: {err}", flush=True)
                continue
            span = planned_cut_span_mm(data)
            if abs(span - cfg["axial_mm"]) > 0.1:
                raise ValueError("Replacement path changed the selected end insets")
            for name in ("derived-inputs.json", "shell-check.json"):
                shutil.copyfile(case.parent / name, stage / name)
            for name in ("surface.npz", "initial.npz", "kitchen-heights.npz"):
                shutil.copyfile(case / name, data / name)
            stroke.update(trace=trace, phase=phase)
            np.savez_compressed(data / "stroke.npz", **stroke)
            np.savez_compressed(
                data / "lineage.npz", **dict(lineage, cut_meridian_angle=angle)
            )
            screen = json.loads((data / "route-screen.json").read_text())
            duration = float(trace[-1, 0])
            updated = dict(
                cfg,
                intervals=len(phase) - 1,
                duration_s=duration,
                nominal_exit_s=duration,
                nominal_speed_ratio=speed,
                axial_mm=span,
                cut_meridian_deg=degrees,
                nominal_blade_pit_clearance_mm=screen["tool_clearance"]["blade"][
                    "fruit_or_pit_mm"
                ],
            )
            dump(data / "config.json", updated)
            try:
                unloaded(data)
            except ValueError as err:
                check = stage / "unloaded-check.json"
                if not check.is_file() or json.loads(check.read_text())["passed"]:
                    raise
                print(f"Skipped first meridian {degrees:g} degrees: {err}", flush=True)
                continue
            stage.rename(pending)
            print(
                f"Verified intact-fruit first meridian at {degrees:g} degrees, axial span {span:.2f} mm",
                flush=True,
            )
            return
    raise RuntimeError(
        "No unused first meridian passed the geometric and unloaded checks"
    )
