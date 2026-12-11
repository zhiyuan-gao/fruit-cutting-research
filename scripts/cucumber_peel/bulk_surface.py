"""Estimate which local rind bumps follow the supported flesh underneath the knife."""

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree


def supported_roof(z, guide, original, rest, current, depth, spacing, rind, focus=None, centerline=None):
    """Project measured displacement in a deep pulp layer onto the original surface normal."""
    deep = depth >= rind + 2 * spacing
    if deep.sum() < 27:
        return guide.copy()
    sample = np.c_[np.zeros(len(z)), original - (rind + 3 * spacing), z]
    if centerline is not None:
        sample[:, 0] = centerline(z)
    _, idx = cKDTree(rest[deep]).query(sample, k=27)
    displacement = np.median((current[deep] - rest[deep])[idx], axis=1)
    slope = np.gradient(original, z)
    bulk_height = original + displacement[:, 1] - slope * displacement[:, 2]
    lift = guide - bulk_height
    # Retain depressions and the small features of intact rind. Only a connected
    # rise more than one particle spacing above its underlying flesh needs refitting.
    labels, count = ndimage.label(lift > 0.0)
    if not count:
        return guide.copy()
    bumps = [i for i in range(1, count + 1) if lift[labels == i].max() > spacing]
    if focus is not None and bumps:
        low, high = focus
        bumps = [i for i in bumps if np.any((labels == i) & (z >= low) & (z <= high))]
    if not bumps:
        return guide.copy()
    delta = np.where(np.isin(labels, bumps), np.maximum(lift, 0), 0.0)
    return guide - ndimage.gaussian_filter1d(delta, 0.5 * spacing / np.median(np.diff(z)))


def corrected_poses(plan, roof):
    from scipy.spatial.transform import Rotation

    section = plan["center_section_z_top_bottom_m"][:, 0]
    before = PchipInterpolator(section, plan["surface_guide_y_m"])
    after = PchipInterpolator(section, roof)
    xyz = plan["xyz_m"].copy()
    z = xyz[:, 2]
    slope0 = (before(z + 0.003) - before(z - 0.003)) / 0.006
    slope1 = (after(z + 0.003) - after(z - 0.003)) / 0.006
    dy = after(z) - before(z) - plan["depth_m"] * (np.hypot(1, slope1) - np.hypot(1, slope0))
    tilt = np.arctan(slope0) - np.arctan(slope1)
    changed = (abs(dy) > 1e-12) | (abs(tilt) > 1e-10)
    xyz[changed, 1] += dy[changed]
    quat = plan["quat_xyzw"].copy()
    if not np.any(changed):
        return xyz, quat, changed
    rotation = Rotation.from_quat(quat[changed])
    quat[changed] = (
        rotation * Rotation.from_rotvec(tilt[changed, None] * [1.0, 0.0, 0.0])
    ).as_quat()
    return xyz, quat, changed


def retry_raised_rind(case, attempt):
    """Refit a failed segment over lifted tissue and preserve its measured prefix."""
    import json
    import os
    from pathlib import Path
    import tempfile
    from scipy.spatial.transform import Rotation
    from adaptive_stroke import checkpoint
    from material import dump
    from panda import Panda, WORLD

    cfg = json.loads((case / "config.json").read_text())
    if cfg.get("repaired_raised_rind") or not (case / "material-start.npz").exists():
        return False
    with np.load(attempt / "controls.npz") as controls:
        if controls["phase"][-1] != "peel":
            return False
        actual = controls["executed_trace"][-201:, 3]
        nominal = controls["nominal_sample"]
    with np.load(case / "plan.npz") as z, np.load(case / "stroke.npz") as s:
        plan, material = dict(z), dict(s)
    spacing = cfg["spacing_mm"] * 0.001
    knife_extent = float(np.ptp(material["verts"][:, 2]))
    focus = (actual.min() - knife_extent / 2, actual.max() + knife_extent / 2)
    with np.load(case / "material-start.npz") as start:
        roof = supported_roof(
            plan["center_section_z_top_bottom_m"][:, 0],
            plan["surface_guide_y_m"],
            plan["original_skin_y_m"],
            material["rest"],
            start["x"],
            material["depths"],
            spacing,
            cfg["rind_mm"] * 0.001,
            focus,
            centerline=(lambda z: np.interp(z, plan["center_section_z_top_bottom_m"][:, 0],
                                          plan["centerline_x_m"])) if "centerline_x_m" in plan else None,
        )
    if np.array_equal(roof, plan["surface_guide_y_m"]):
        return False
    xyz, quat, changed = corrected_poses(plan, roof)
    rows = np.flatnonzero(changed)
    if not len(rows):
        return False
    safe = np.flatnonzero(np.maximum.accumulate(np.ceil(nominal)) < rows[0])
    parent, step = checkpoint(attempt, int(safe[-1])) if len(safe) else (None, 0)
    with np.load(case.parent / "reference.npz") as z:
        ref = dict(z)
    panda = Panda(case.parent / "reference.npz")
    q = ref["q"].copy()
    for i in rows:
        q[i] = panda.ik(
            q[i], WORLD.apply(xyz[i]) + ref["origin"], WORLD * Rotation.from_quat(quat[i])
        )
    ratio = float(np.max(np.abs(np.diff(q, axis=0)) / (cfg["control_s"] * ref["q_limits"])))
    if ratio > 1 or np.any((q < panda.limits[:, 0]) | (q > panda.limits[:, 1])):
        return False
    from posture import collision_checker

    clearance = collision_checker(panda, case, ref)(q[rows[::10]])
    if clearance < 0.002:
        return False
    output = case.parent.parent
    rejected = output / "diagnostics" / (case.parent.name + "-raised-rind")
    rejected.parent.mkdir(exist_ok=True)
    if rejected.exists():
        angle = round(np.degrees(cfg["fruit_angle_rad"]))
        rejected = rejected.with_name(f"{rejected.name}-{angle:03d}deg")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / case.parent.name
        data = stage / "data"
        data.mkdir(parents=True)
        for key in ("initial.npz", "material-start.npz", "lineage.npz"):
            os.link(case / key, data / key)
        if (case / "kitchen-heights.npz").is_file():
            os.link(case / "kitchen-heights.npz", data / "kitchen-heights.npz")
        if (case / "route-screen.json").is_file():
            os.link(case / "route-screen.json", data / "route-screen.json")
        if (case.parent / "reference.json").exists():
            os.link(case.parent / "reference.json", stage / "reference.json")
        adjustment = plan["surface_guide_y_m"] - roof
        plan.update(
            xyz_m=xyz, quat_xyzw=quat, surface_guide_y_m=roof, raised_rind_adjustment_m=adjustment
        )
        material.update(trace=np.c_[plan["time_s"], xyz, quat])
        np.savez_compressed(data / "stroke.npz", **material)
        np.savez_compressed(data / "plan.npz", **plan)
        np.savez_compressed(stage / "reference.npz", **dict(ref, q=q))
        cfg.update(
            repaired_raised_rind=True,
            max_planning_rind_lift_mm=float(1000 * adjustment.max()),
            nominal_speed_ratio=ratio,
            repaired_pose_clearance_mm=clearance * 1000,
        )
        dump(data / "config.json", cfg)
        if parent:
            moved_parent = rejected / parent.relative_to(case.parent)
            with np.load(parent / f"state-{step}.npz") as state:
                elapsed = float(state["solver_elapsed_s"])
            dump(
                data / "prefix-source.json",
                dict(
                    parent=os.path.relpath(moved_parent, case),
                    step=step,
                    source_solver_s=elapsed,
                    reason="The blade poses and joint references are unchanged throughout this measured prefix; the refit starts at a later patch of raised rind.",
                ),
            )
        case.parent.rename(rejected)
        try:
            stage.rename(case.parent)
        except OSError:
            rejected.rename(case.parent)
            raise
    print(
        f"Refitted a {adjustment.max() * 1000:.2f} mm lifted patch, retaining {step * cfg['control_s']:.3f}s of measured history",
        flush=True,
    )
    return True
