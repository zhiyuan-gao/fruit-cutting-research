"""Plan the next individual stroke on the retained, rotated, deformed cucumber."""

from pathlib import Path
import json
import tempfile
import numpy as np
import mujoco as mj
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
from material import BASE, dump, select_angle, remap_pairs, release_empty_banks
from arm import WORLD


def surface_profile(surface, live, current, rest_world, angle, tr, zgrid, plane_x=0.0):
    rot = Rotation.from_euler("z", angle)
    v = rot.apply(surface["v"]) + tr
    vi = surface["vertex_owner"]
    # Mesh vertices follow their original material owners if still present.
    v += current[vi] - rest_world[vi]
    v[:, 0] -= plane_x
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
    band = np.abs(current[:, 0] - plane_x) <= 0.0025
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


def make_reference(surface, live, current, rest_world, angle, tr, folder):
    with np.load(BASE / "plan.npz") as z:
        base = dict(z)
    with np.load(BASE / "reference.npz") as z:
        ref = dict(z)
    end = (
        np.searchsorted(
            base["time_s"], json.loads((BASE / "config.json").read_text())["nominal_exit_s"]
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
    top, bot = surface_profile(surface, live, current, rest_world, angle, tr, zgrid)
    full_top, _ = surface_profile(
        surface, np.ones(len(live), bool), rest_world, rest_world, angle, tr, zgrid
    )
    guide = np.maximum(top, full_top - 0.00045)
    roof = PchipInterpolator(zgrid, guide)
    floor = PchipInterpolator(zgrid, bot)
    z = base["xyz_m"][:, 2]
    original = base["depth_m"]
    work, maximum = 0.00290, 0.0045
    depth = np.interp(original, [-0.003, 0.0, 0.00325, 0.0076], [-0.003, 0.0, work, maximum])
    left, _ = surface_profile(
        surface, np.ones(len(live), bool), rest_world, rest_world, angle, tr, zgrid, -0.005
    )
    right, _ = surface_profile(
        surface, np.ones(len(live), bool), rest_world, rest_world, angle, tr, zgrid, 0.005
    )
    transverse = ndimage.gaussian_filter1d(
        np.arctan((right - left) / 0.010), 0.005 / np.median(np.diff(zgrid))
    )
    roll = np.clip(np.interp(z, zgrid, transverse), -np.radians(10), np.radians(10))
    slope = (roof(z + 0.003) - roof(z - 0.003)) / 0.006
    xyz = np.c_[np.zeros(len(z)), roof(z) - depth * np.hypot(1.0, slope), z]
    if np.min(xyz[:, 1] - floor(z) - 0.002) < 0:
        raise ValueError("Insufficient material below the path")
    angles = -np.arctan(slope) - np.deg2rad(13)
    rot = Rotation.from_euler("z", roll) * Rotation.from_rotvec(angles[:, None] * [1.0, 0.0, 0.0])
    worldxyz = WORLD.apply(xyz) + ref["origin"]
    worldrot = WORLD * rot
    model = mj.MjModel.from_xml_path(str(BASE / "arm.xml"))
    s = mj.MjData(model)
    b = model.body("Knife").id
    J = np.zeros((6, 7))
    baseq = ref["q"]
    qpath = []
    for i, seed in enumerate(baseq):
        q = seed.copy()
        for _ in range(28):
            s.qpos[:] = q
            mj.mj_forward(model, s)
            r = Rotation.from_matrix(s.xmat[b].reshape(3, 3))
            err = np.r_[worldxyz[i] - s.xpos[b], (worldrot[i] * r.inv()).as_rotvec()]
            if np.linalg.norm(err) < 1e-8:
                break
            mj.mj_jacBody(model, s, J[:3], J[3:], b)
            step = np.linalg.lstsq(J, err, rcond=1e-5)[0]
            q += step / max(1, np.abs(step).max() / 0.12)
        else:
            raise ValueError(f"No joint solution at sample {i}")
        qpath.append(q)
    q = np.array(qpath)
    lim = ref["q_limits"]
    dt = 0.002
    if np.any((q < model.jnt_range[:, 0]) | (q > model.jnt_range[:, 1])):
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
        original_skin_y_m=full_top,
        rind_m=base["rind_m"],
    )
    return np.c_[t, dist, orient], phase, float(np.max(abs(np.diff(q, axis=0)) / (dt * lim)))


def prepare(previous, target):
    cfg = json.loads((previous / "config.json").read_text())
    cfg.pop("nominal_exit_s", None)
    cfg.pop("native_factor", None)
    with np.load(BASE / "surface.npz") as z:
        surf = dict(z)
    with np.load(previous / "lineage.npz") as l:
        oldids = l["pids"]
        olde = l["eids"]
        oldangle = float(l["angle"])
        oldt = l["translation"]
    with np.load(previous / "cleanup.npz") as c:
        keep = c["keep"]
    with np.load(BASE / "stroke.npz") as z:
        full = dict(z)
    with np.load(previous / "material-end.npz") as e:
        end = dict(e)
    with np.load(previous / "stroke.npz") as p:
        oldedges = p["edges"]
    ids = oldids[keep]
    live = np.zeros(len(full["rest"]), bool)
    live[ids] = True
    ang = select_angle(previous, surf, 0.16)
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
        trace, phase, nomratio = make_reference(surf, live, current, rest_world, ang, tr, case)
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
            verts=full["verts"],
            faces=full["faces"],
            edge=full["edge"],
            depths=full["depths"][ids],
            trace=trace,
            phase=phase,
        )
        with np.load(BASE / "initial.npz") as z:
            grid = dict(z)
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
            nominal_speed_ratio=nomratio,
            fruit_angle_rad=ang,
            parent_stroke=previous.parent.name,
            released_empty_bank_labels=int(np.sum(side != end["side"][keep])),
            load_feedback=True,
            cut_mode=1,
            working_depth_mm=2.90,
            entry_depth_cap_mm=4.5,
            nominal_rake_deg=13,
            requested_footprint_overlap=0.16,
            path="Rotated supported surface, longitudinal and transverse tangent; torque-aware depth relief and feed with actual tracking feedback",
        )
        dump(case / "config.json", cfg)
        stage.rename(target.parent)
    return cfg
