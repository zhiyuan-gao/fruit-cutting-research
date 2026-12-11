"""Plan the next individual stroke on the retained, rotated, deformed cucumber."""

from pathlib import Path
import json
import shutil
import tempfile
import time
import subprocess
import sys
import numpy as np
from panda import Panda
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from material import BASE, canonical, dump, angle_candidates, select_angle, remap_pairs, release_empty_banks
from arm import WORLD
from geometry import planned_cut_span_mm


def surface_profile(surface, live, current, rest_world, angle, tr, zgrid, plane_x=0.0, centerline=None):
    rot = Rotation.from_euler("z", angle)
    v = rot.apply(surface["v"]) + tr
    vi = surface["vertex_owner"]
    # Mesh vertices follow their original material owners if still present.
    v += current[vi] - rest_world[vi]
    v[:, 0] -= plane_x
    if centerline is not None:
        v[:, 0] -= centerline(v[:, 2])
    supported = live & (np.linalg.norm(current - rest_world, axis=1) < 0.008)
    faces = surface["f"]
    f = faces[supported[vi[faces]].all(1) & supported[surface["face_owner"]]]
    tri = v[f]
    tri = tri[(tri[:, :, 0].min(1) <= 0) & (tri[:, :, 0].max(1) >= 0)]
    top = np.full(len(zgrid), -np.inf)
    bottom = np.full(len(zgrid), np.inf)
    for verts in tri:
        e0 = verts
        e1 = np.roll(verts, 1, axis=0)
        cross = ((e0[:, 0] <= 0) & (e1[:, 0] > 0)) | ((e1[:, 0] <= 0) & (e0[:, 0] > 0))
        x0 = e0[cross]
        x1 = e1[cross]
        if len(x0) != 2:
            continue
        ends = x0 + (x1 - x0) * (-x0[:, 0] / (x1[:, 0] - x0[:, 0]))[:, None]
        lo, hi = ends[np.argsort(ends[:, 2])]
        if hi[2] - lo[2] < 1e-10:
            continue
        ii = np.searchsorted(zgrid, [lo[2], hi[2]], side="left")
        ids = np.arange(*ii)
        ys = np.interp(zgrid[ids], [lo[2], hi[2]], [lo[1], hi[1]])
        top[ids] = np.maximum(top[ids], ys)
        bottom[ids] = np.minimum(bottom[ids], ys)
    # Where the former rind is missing, use the actual top of the surviving particle material.
    offset = 0 if centerline is None else centerline(current[:, 2])
    band = np.abs(current[:, 0] - plane_x - offset) <= 0.0025
    # Exclude old lifted flaps from body support when measuring an exposed channel.
    p = current[live & band & (np.linalg.norm(current - rest_world, axis=1) < 0.008)]
    if not len(p):
        raise ValueError("Missing supported material along knife centerline")
    roof = np.full(len(zgrid), -np.inf)
    floor = np.full(len(zgrid), np.inf)
    for i, z in enumerate(zgrid):
        pts = p[np.abs(p[:, 2] - z) < 0.0016, 1]
        if len(pts):
            roof[i] = pts.max() + 0.00065
            floor[i] = pts.min() - 0.00065
    # Subsurface points also supply the upper surface where only the underside skin intersects this line.
    good = np.isfinite(top) & np.isfinite(roof) & (top >= roof - 0.0022)
    top = np.where(good, top, roof)
    bottom = np.minimum(bottom, floor)
    ok = np.isfinite(top) & np.isfinite(bottom)
    for arr in (top, bottom):
        arr[:] = np.interp(zgrid, zgrid[ok], arr[ok])
    # Suppress the 2 mm particle stairs while retaining the main end curvature.
    dz = np.median(np.diff(zgrid))
    return ndimage.gaussian_filter1d(top, 0.0022 / dz), ndimage.gaussian_filter1d(
        bottom, 0.0022 / dz
    )


def shape_section(vertices, template_z):
    """Fit the longitudinal slice to the size and bow of this rotated cucumber."""
    z = vertices[:, 2]
    grid = np.linspace(z.min() + .0007, z.max() - .0007, len(template_z))
    edges = np.linspace(z.min(), z.max(), 101)
    bins = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, len(edges)-2)
    lo, hi = np.full(100, np.inf), np.full(100, -np.inf)
    np.minimum.at(lo, bins, vertices[:, 0])
    np.maximum.at(hi, bins, vertices[:, 0])
    valid = np.isfinite(lo)
    centers = (edges[:-1] + edges[1:]) / 2
    mid = np.interp(centers, centers[valid], (lo[valid] + hi[valid]) / 2)
    mid = ndimage.gaussian_filter1d(mid, 2, mode="nearest")
    def centerline(stations):
        return np.interp(stations, centers, mid)
    return grid, centerline


def make_reference(surface, live, current, rest_world, angle, tr, folder, inset_caps=False,
                   assembly_reference=None, shape_depths=None):
    with np.load(BASE / "plan.npz") as z:
        base = dict(z)
    reference = assembly_reference or BASE / "reference.npz"
    with np.load(reference) as z:
        ref = dict(z)
    end = (
        np.searchsorted(
            base["time_s"],
            json.loads((BASE / "config.json").read_text())["nominal_exit_s"],
        )
        + 1
    )
    base = {
        k: (v[:end] if k in ("xyz_m", "phase", "time_s", "quat_xyzw", "depth_m") else v)
        for k, v in base.items()
    }
    for key in ("q", "time_s"):
        ref[key] = ref[key][:end]
    zgrid = base["center_section_z_top_bottom_m"][:, 0]
    z = base["xyz_m"][:, 2]
    centerline = None
    if shape_depths is not None:
        grid, centerline = shape_section(Rotation.from_euler("z", angle).apply(surface["v"]) + tr, zgrid)
        z = grid[0] + (z - zgrid[0]) * np.ptp(grid) / np.ptp(zgrid)
        zgrid = grid
    top, bot = surface_profile(surface, live, current, rest_world, angle, tr, zgrid, centerline=centerline)
    full_top, _ = surface_profile(
        surface, np.ones(len(live), bool), rest_world, rest_world, angle, tr, zgrid, centerline=centerline
    )
    guide = np.maximum(top, full_top - 0.00045)
    measured_rise = None
    if not np.all(live):
        from bulk_surface import supported_roof

        depths = shape_depths
        if depths is None:
            with np.load(BASE / "stroke.npz") as material:
                depths = material["depths"]
        supported = supported_roof(
            zgrid, guide, full_top, rest_world[live], current[live],
            depths[live], 0.002, float(base["rind_m"]), centerline=centerline,
        )
        measured_rise = guide - supported
        guide = supported
    roof = PchipInterpolator(zgrid, guide)
    floor = PchipInterpolator(zgrid, bot)
    original = base["depth_m"]
    work, maximum, rake = 0.00290, 0.0045, 13.0
    if inset_caps:
        # The earlier successful follow-up cuts entered on the less curved shoulder.
        fraction = (z - z.min()) / np.ptp(z)
        z = z - 0.028 * fraction + 0.007 * (1.0 - fraction)
        work, maximum, rake = 0.00285, 0.0043, 18.0
    base_work = json.loads((BASE / "config.json").read_text())["working_depth_mm"] * 0.001
    depth = np.interp(
        original, [-0.003, 0.0, base_work, original.max()], [-0.003, 0.0, work, maximum]
    )
    left, _ = surface_profile(
        surface,
        np.ones(len(live), bool),
        rest_world,
        rest_world,
        angle,
        tr,
        zgrid,
        -0.005, centerline,
    )
    right, _ = surface_profile(
        surface,
        np.ones(len(live), bool),
        rest_world,
        rest_world,
        angle,
        tr,
        zgrid,
        0.005, centerline,
    )
    transverse = ndimage.gaussian_filter1d(
        np.arctan((right - left) / 0.010), 0.005 / np.median(np.diff(zgrid))
    )
    roll = np.clip(np.interp(z, zgrid, transverse), -np.radians(10), np.radians(10))
    slope = (roof(z + 0.003) - roof(z - 0.003)) / 0.006
    xyz = np.c_[np.zeros(len(z)), roof(z) - depth * np.hypot(1.0, slope), z]
    if np.min(xyz[:, 1] - floor(z) - 0.002) < 0:
        raise ValueError("Insufficient material below the path")
    angles = -np.arctan(slope) - np.deg2rad(rake)
    rot = Rotation.from_euler("z", roll) * Rotation.from_rotvec(angles[:, None] * [1.0, 0.0, 0.0])
    if centerline is not None:
        xyz[:, 0] = centerline(z)
        yaw = np.arctan((centerline(z + .003) - centerline(z - .003)) / .006)
        rot = Rotation.from_euler("y", yaw) * rot
    worldxyz = WORLD.apply(xyz) + ref["origin"]
    worldrot = WORLD * rot
    panda = Panda(reference)
    if assembly_reference is None:
        q = np.array([panda.ik(seed, pos, ori) for seed, pos, ori in zip(ref["q"], worldxyz, worldrot)])
    else:
        # Match the elbow to the preceding cut at the middle of the lane.
        mid = len(xyz) // 2
        with np.load(assembly_reference.parent / "data/plan.npz") as parent_plan:
            seed_idx = np.argmin(abs(parent_plan["xyz_m"][:, 2] - xyz[mid, 2]))
        with np.load(assembly_reference) as parent_ref:
            seed = parent_ref["q"][seed_idx]
        # Try the inherited elbow first, then the same local null direction as
        # the load-aware posture search if a joint would run into its stop.
        anchor = panda.ik(seed, worldxyz[mid], worldrot[mid])
        null = np.linalg.svd(panda.geometry(anchor)[1])[2][-1]
        q = np.empty((len(xyz), 7))
        for shift in (0.0, -0.16, 0.16, -0.32, 0.32, -0.64, 0.64):
            q[mid] = panda.ik(anchor + shift * null, worldxyz[mid], worldrot[mid])
            for step in (1, -1):
                for i in range(mid + step, len(q) if step == 1 else -1, step):
                    q[i] = panda.ik(q[i-step], worldxyz[i], worldrot[i])
            if np.all(q >= panda.limits[:, 0] + .02) and np.all(q <= panda.limits[:, 1] - .02):
                break
    lim = ref["q_limits"]
    dt = 0.002
    if np.any((q < panda.limits[:, 0]) | (q > panda.limits[:, 1])):
        raise ValueError("Joint position range")
    ratio = np.max(abs(np.diff(q, axis=0)) / (dt * lim), axis=1)
    scale = np.maximum(
        1.05, ndimage.gaussian_filter1d(ndimage.maximum_filter1d(ratio / 0.65, 65), 10)
    )
    scale = np.maximum(scale, ratio / 0.65)
    t0 = np.r_[0, np.cumsum(scale * dt)]
    t = np.arange(int(np.ceil(t0[-1] / dt)) + 1) * dt
    t0 *= t[-1] / t0[-1]
    axis = np.arange(len(t0))
    index = np.interp(t, t0, axis)
    interp = lambda arr: np.stack([np.interp(index, axis, col) for col in arr.T], axis=-1)
    q = interp(q)
    dist = interp(xyz)
    orient = Slerp(axis, rot)(index).as_quat()
    phase = base["phase"][np.ceil(index).astype(int)]
    ref.update(q=q, time_s=t)
    np.savez_compressed(folder.parent / "reference.npz", **ref)
    np.savez_compressed(
        folder / "plan.npz",
        time_s=t,
        xyz_m=dist,
        quat_xyzw=orient,
        phase=phase,
        depth_m=np.interp(index, axis, depth),
        center_section_z_top_bottom_m=np.c_[zgrid, top, bot],
        surface_guide_y_m=guide,
        **({"centerline_x_m": centerline(zgrid)} if centerline is not None else {}),
        original_skin_y_m=full_top,
        rind_m=base["rind_m"],
        **({"raised_rind_adjustment_m": measured_rise} if measured_rise is not None else {}),
    )
    return (
        np.c_[t, dist, orient],
        phase,
        float(np.max(abs(np.diff(q, axis=0)) / (dt * lim))),
    )


def prepare(previous, target, *, inset_caps=None, excluded=(), screen=None):
    """Compare physically distinct routes on exactly the same retained fruit."""
    config = json.loads((previous / "config.json").read_text())
    if screen is None:
        screen = config.get("screen_routes", False)
    if not screen:
        return prepare_angle(previous, target, inset_caps=inset_caps, excluded=excluded)
    if inset_caps is None:
        inset_caps = config.get("route_variant") == "inset_shoulder"
    started = time.monotonic()
    with np.load(canonical(previous) / "surface.npz") as surface:
        rows = angle_candidates(previous, surface, 0.24 if inset_caps else 0.16, excluded, count=3)
    target.parent.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent.parent) as tmp:
        feasible = []
        for i, row in enumerate(rows):
            candidate = Path(tmp) / str(i) / target.parent.name / "data"
            try:
                cfg = prepare_angle(
                    previous,
                    candidate,
                    inset_caps=inset_caps,
                    excluded=excluded,
                    angle=row["angle_rad"],
                    fit=True,
                )
            except ValueError as exc:
                row["unavailable"] = str(exc)
                continue
            metrics = json.loads((candidate.parent / "reference.json").read_text())
            row.update(
                load_history=metrics["load_history"],
                effort_score=metrics["selected_score"],
                clearance_mm=metrics["min_sampled_clearance_mm"],
                nominal_speed_ratio=metrics["max_nominal_velocity_ratio"],
            )
            feasible.append((row, candidate, cfg))
        if not feasible:
            raise ValueError(f"No feasible route and elbow combination: {rows}")
        best_area = max(row["predicted_new_cm2"] for row, _, _ in feasible)
        for row, _, _ in feasible:
            # Cost per unit of fresh rind, using the same previous-stroke loads for every posture.
            row["effort_per_relative_area"] = (
                row["effort_score"] * best_area / row["predicted_new_cm2"]
            )
        row, candidate, cfg = min(feasible, key=lambda item: item[0]["effort_per_relative_area"])
        dump(
            candidate / "route-screen.json",
            dict(
                previous=previous.parent.name,
                candidates=rows,
                selected_rad=row["angle_rad"],
                planning_wall_s=time.monotonic() - started,
            ),
        )
        cfg["screen_routes"] = True
        dump(candidate / "config.json", cfg)
        candidate.parent.rename(target.parent)
    return cfg


def prepare_angle(previous, target, *, inset_caps=None, excluded=(), angle=None, fit=False, reference_planner=None):
    cfg = json.loads((previous / "config.json").read_text())
    history = previous / "clock-history.json"
    if history.exists():
        attempts = json.loads(history.read_text())["attempts"]
        accepted = attempts[-1]
        if any(a["step_us"] < 1e6 * cfg["dt_s"] for a in attempts):
            # One saved state takes about a second here. A 0.2 s block limits
            # repeated fine integration after inversions on the preceding fruit.
            cfg["checkpoint_control_intervals"] = 100
        if accepted["status"] == "complete" and accepted.get("balance_rake"):
            cfg["balance_rake"] = True
        if accepted["status"] == "complete" and accepted.get("tangent_exit"):
            cfg["tangent_exit"] = True
        if accepted["status"] == "complete" and accepted.get("timed_exit_lift"):
            cfg["timed_exit_lift"] = True
        if accepted["status"] == "complete" and accepted.get("limit_tracking_from_s") is not None:
            cfg["limit_tracking_from_s"] = 0.0
        if accepted["status"] == "complete" and accepted.get("withdrawal_rate_factor", 1) != 1:
            cfg["withdrawal_rate_factor"] = accepted["withdrawal_rate_factor"]
    if inset_caps is None:
        inset_caps = cfg.get("route_variant") == "inset_shoulder"
    cfg.pop("nominal_exit_s", None)
    cfg.pop("timed_lift_from_s", None)
    cfg.pop("early_withdrawal", None)
    cfg.pop("native_factor", None)
    use_previous_load = bool(cfg.pop("posture_prefit", False) or cfg.get("posture_retry"))
    for key in ("repaired_raised_rind", "max_planning_rind_lift_mm", "repaired_pose_clearance_mm"):
        cfg.pop(key, None)
    cfg.pop("posture_retry", None)
    cfg.pop("posture_load_source", None)
    with np.load(canonical(previous) / "surface.npz") as z:
        surf = dict(z)
    with np.load(previous / "lineage.npz") as l:
        oldids = l["pids"]
        olde = l["eids"]
        oldangle = float(l["angle"])
        oldt = l["translation"]
    with np.load(previous / "cleanup.npz") as c:
        keep = c["keep"]
    with np.load(canonical(previous) / "stroke.npz") as z:
        full = dict(z)
    summary = json.loads((previous / "stroke-summary.json").read_text())
    material = previous / "material-end.npz"
    if summary["magic_cleanup"]:
        subprocess.run(
            [sys.executable, Path(__file__).with_name("settle.py"), previous],
            check=True,
        )
        material = previous / "transition" / "material-end.npz"
    with np.load(material) as e:
        end = dict(e)
    with np.load(previous / "stroke.npz") as p:
        oldedges = p["edges"]
        tool = {key: p[key] for key in ("verts", "faces", "edge", "blade_face_count", "tool_mass_kg",
                                        "tool_com_m", "tool_inertia_kg_m2") if key in p}
    sleeve = cfg.get("tool_layout") == "horizontal_sleeve"
    ids = oldids[keep]
    live = np.zeros(len(full["rest"]), bool)
    live[ids] = True
    overlap = 0.24 if inset_caps else 0.16
    ang = select_angle(previous, surf, overlap, excluded) if angle is None else angle
    newrot = Rotation.from_euler("z", ang)
    oldrot = Rotation.from_euler("z", oldangle)
    delta = newrot * oldrot.inv()
    tr = surf["pivot"] - newrot.apply(surf["pivot"])
    canonical_curr = oldrot.inv().apply(end["x"][keep] - oldt)
    orig = full["rest"]
    current = newrot.apply(orig) + tr
    current[ids] = newrot.apply(canonical_curr) + tr
    rest_world = newrot.apply(orig) + tr
    owner = surf["vertex_owner"]
    supported = live & (np.linalg.norm(current - rest_world, axis=1) < 0.008)
    usable = supported[owner]
    vertices = (
        newrot.apply(surf["v"][usable]) + tr + current[owner[usable]] - rest_world[owner[usable]]
    )
    board = surf["v"][:, 1].min()
    low = min(vertices[:, 1].min(), current[supported, 1].min() - 0.0006)
    tr[1] += board - low
    current[:, 1] += board - low
    rest_world[:, 1] += board - low
    # Build inputs in a staging directory. A failed prepare cannot create an apparently ready stroke.
    target.parent.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent.parent) as tmp:
        stage = Path(tmp) / target.parent.name
        case = stage / "data"
        case.mkdir(parents=True)
        planner = reference_planner or make_reference
        shape = ({"shape_depths": full["depths"]} if reference_planner is None and
                 cfg.get("shape_specific_route") else {})
        trace, phase, nomratio = planner(
            surf, live, current, rest_world, ang, tr, case, inset_caps,
            assembly_reference=previous.parent / "reference.npz" if sleeve else None, **shape,
        )
        edgekeep = (end["broken"] == 0) & keep[oldedges].all(axis=1)
        eids = olde[edgekeep]
        newindex = np.full(len(live), -1, "i4")
        newindex[ids] = np.arange(len(ids))
        edges = newindex[full["edges"][eids]]
        np.testing.assert_array_equal(ids[edges], full["edges"][eids])
        np.savez_compressed(
            case / "stroke.npz",
            rest=rest_world[ids],
            skin=full["skin"][ids],
            edges=edges,
            **tool,
            depths=full["depths"][ids],
            **({"pulp_signed_depth": full["pulp_signed_depth"][ids]} if "pulp_signed_depth" in full else {}),
            trace=trace,
            phase=phase,
        )
        with np.load(canonical(previous) / "initial.npz") as z:
            grid = dict(z)
        if sleeve:
            with np.load(previous / "initial.npz") as prior:
                grid.update({key: prior[key] for key in ("blade", "xmin", "wrist")})
            shutil.copyfile(previous / "kitchen-heights.npz", case / "kitchen-heights.npz")
        seq = grid["index_cells"]
        counts = np.diff(grid["offsets"])
        mask = live[seq]
        cells = np.repeat(np.arange(len(counts)), counts)[mask]
        counts = np.bincount(cells, minlength=len(counts))
        counts = counts[counts > 0]
        grid.update(
            offsets=np.r_[0, counts.cumsum()].astype("i4"),
            index_cells=newindex[seq[mask]],
            index=grid["index"][ids],
            weight=grid["weight"][ids],
            prop=grid["prop"][ids],
            gradient=(grid["gradient"][ids] @ newrot.as_matrix().T).astype("f4"),
        )
        assert np.array_equal(np.sort(grid["index_cells"]), np.arange(len(ids)))
        np.savez_compressed(case / "initial.npz", **grid)
        Q = delta.as_matrix()
        F = (Q @ end["F"][keep] @ Q.T).astype("f4")
        np.testing.assert_allclose(
            np.linalg.det(F), np.linalg.det(end["F"][keep]), rtol=3e-5, atol=2e-6
        )
        pair = remap_pairs(end, keep, delta)
        side = release_empty_banks(
            end["side"][keep], grid["index"], current[ids], float(grid["radius"])
        )
        np.savez_compressed(
            case / "material-start.npz",
            x=current[ids].astype("f4"),
            v=delta.apply(end["v"][keep]).astype("f4"),
            F=F,
            side=side,
            blade_cut_endpoint=end["blade_cut_endpoint"][keep],
            work=end["work"][keep],
            **pair,
        )
        np.savez_compressed(case / "lineage.npz", pids=ids, eids=eids, translation=tr, angle=ang)
        cfg.update(
            stroke_id=cfg["stroke_id"] + 1,
            particles=len(ids),
            skin_points=int(full["skin"][ids].sum()),
            pulp_points=int((~full["skin"][ids]).sum()),
            intervals=len(phase) - 1,
            duration_s=float(trace[-1, 0]),
            axial_mm=planned_cut_span_mm(case),
            nominal_speed_ratio=nomratio,
            fruit_angle_rad=ang,
            parent_stroke=previous.parent.name,
            parent_material=str(material.relative_to(previous)),
            excluded_lanes_for_parent_rad=list(excluded),
            released_empty_bank_labels=int(np.sum(side != end["side"][keep])),
            load_feedback=True,
            flatten_under_load=True,
            route_variant="inset_shoulder" if inset_caps else "long",
            working_depth_mm=2.85 if inset_caps else 2.90,
            entry_depth_cap_mm=4.3 if inset_caps else 4.5,
            nominal_rake_deg=18 if inset_caps else 13,
            requested_footprint_overlap=overlap,
            path="Rotated supported surface, longitudinal and transverse tangent; torque-aware depth relief and feed with actual tracking feedback",
        )
        if "cut_meridian_deg" in cfg:
            cfg["cut_meridian_deg"] = float(np.degrees(ang))
        if reference_planner is not None:
            prior = json.loads((previous / "config.json").read_text())
            cfg.update({k: prior[k] for k in ("working_depth_mm", "entry_depth_cap_mm", "nominal_rake_deg", "route_variant")})
            cfg.update(nominal_exit_s=float(trace[-1, 0]), path="Supported meridian with normal approach and withdrawal")
        dump(case / "config.json", cfg)
        if use_previous_load or fit:
            from posture import search
            from withdraw import extended

            extended(case)
            fitted = stage / "load-fitted.npz"
            earlier = None
            if fit:
                last = int(cfg["stroke_id"]) - 1
                earlier = [
                    previous.parent.parent / f"stroke-{number:03d}" / "data" / "joint-torques.npz"
                    for number in range(max(1, last - 3), last)
                ]
            metrics = search(
                case, previous / "joint-torques.npz", fitted, speed_limit=1.0, earlier=earlier
            )
            fitted.replace(stage / "reference.npz")
            fitted.with_suffix(".json").replace(stage / "reference.json")
            cfg = json.loads((case / "config.json").read_text())
            cfg.update(
                posture_prefit=True,
                nominal_speed_ratio=metrics["max_nominal_velocity_ratio"],
                posture_load_source=f"{previous.parent.name}/data/joint-torques.npz",
            )
            dump(case / "config.json", cfg)
        stage.rename(target.parent)
    return cfg


def try_another_lane(previous, case):
    """Rotate the last accepted material to a different unpeeled lane after a failed pass."""
    cfg = json.loads((case / "config.json").read_text())
    angle = cfg["fruit_angle_rad"]
    excluded = [*cfg.get("excluded_lanes_for_parent_rad", []), angle]
    output = case.parent.parent
    rejected = output / "diagnostics" / f"{case.parent.name}-angle-{round(np.degrees(angle)):03d}"
    rejected.parent.mkdir(exist_ok=True)
    if rejected.exists():
        raise ValueError(f"Previously archived angular trial at {rejected}")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / case.parent.name / "data"
        new = prepare(previous, stage, inset_caps=True, excluded=excluded)
        from withdraw import extended

        extended(stage)
        case.parent.rename(rejected)
        try:
            stage.parent.rename(case.parent)
        except OSError:
            rejected.rename(case.parent)
            raise
    print(
        f"Switched from {np.degrees(angle):.0f} to {np.degrees(new['fruit_angle_rad']):.0f} degrees using the previous accepted fruit state",
        flush=True,
    )
