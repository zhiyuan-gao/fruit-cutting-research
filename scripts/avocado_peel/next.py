"""Plan another meridian on the supported surface left by the preceding stroke."""

from pathlib import Path
from functools import lru_cache
import json
import sys

import fcl
import numpy as np
from pxr import Usd, UsdGeom
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "src")]
from continuation import verify_handoff
from material import angle_candidates, canonical, dump
from next_stroke import prepare_angle, surface_profile
from panda import Panda, WORLD
from posture import collision_checker


def convex(points):
    hull = ConvexHull(points)
    points = points[hull.vertices]
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    tri = points[faces]
    flip = (
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * hull.equations[:, :3]
    ).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return fcl.CollisionObject(
        fcl.Convex(points, len(faces), np.c_[np.full(len(faces), 3), faces].ravel())
    )


def vertices(prim, cache):
    xf = np.asarray(cache.GetLocalToWorldTransform(prim)).T
    return (
        np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()) @ xf[:3, :3].T + xf[:3, 3]
    )


@lru_cache(maxsize=1)
def assembly_clouds(reference):
    # The reviewed source assembly expresses hand and D435 visuals in the hand frame.
    robot = Panda(reference)
    tcp_inv = np.linalg.inv(robot.fixed["Knife"][1])
    stage = Usd.Stage.Open(str(ROOT / "demo/cucumber-peel/sleeve/hand-assembly.usda"))
    cache = UsdGeom.XformCache()
    clouds = {}
    for name in ("ClosedHand/Palm", "WristD435"):
        points = np.concatenate(
            [
                vertices(p, cache)
                for p in Usd.PrimRange(stage.GetPrimAtPath("/HandAssembly/" + name))
                if p.IsA(UsdGeom.Mesh)
            ]
        )
        points = points[ConvexHull(points).vertices]
        clouds[name] = points @ tcp_inv[:3, :3].T + tcp_inv[:3, 3]
    return clouds


def check_tool(
    surf, live_world, rot, tr, reference, ref, xyz, orient, fruit_asset=None
):
    case = reference.parent / "data"
    cfg = json.loads((case / "config.json").read_text())
    with np.load(case / "stroke.npz") as s:
        fv = s["faces"]
        n = int(s["blade_face_count"])
        tool = {
            name: s["verts"][np.unique(faces)]
            for name, faces in (("blade", fv[:n]), ("holder", fv[n:]))
        }
    tool.update(assembly_clouds(reference))
    from prepare import fruit_asset as installed_fruit
    source = Usd.Stage.Open(str(fruit_asset or installed_fruit(case, cfg)))
    pit_prim = next(p for p in source.Traverse() if p.GetName() == "RigidPit")
    pit_local = WORLD.inv().apply(
        vertices(pit_prim, UsdGeom.XformCache())
        + surf["asset_translation_world_m"]
        - ref["origin"]
    )
    pit = convex(WORLD.apply(rot.apply(pit_local) + tr) + ref["origin"])
    fruit = convex(live_world)
    board_z = float(WORLD.apply(surf["v"])[:, 2].min() + ref["origin"][2])
    gaps = {}
    for name, points in tool.items():
        points = points[ConvexHull(points).vertices]
        obj = convex(points)
        clearance = np.inf
        board = np.inf
        obstacle = pit if name == "blade" else fruit
        for p, r in zip(xyz, orient):
            matrix = r.as_matrix()
            board = min(board, float(np.min(points @ matrix[2]) + p[2] - board_z))
            obj.setTransform(fcl.Transform(matrix, p))
            clearance = min(
                clearance,
                fcl.distance(
                    obj, obstacle, fcl.DistanceRequest(), fcl.DistanceResult()
                ),
            )
            if min(board, clearance) < 0.001:
                raise ValueError(f"{name} clearance below 1 mm at a planned pose")
        gaps[name] = dict(
            board_mm=float(1000 * board), fruit_or_pit_mm=float(1000 * clearance)
        )
    return gaps


def plan(
    surface,
    live,
    current,
    rest_world,
    angle,
    tr,
    folder,
    inset_caps=False,
    assembly_reference=None,
    fruit_asset=None,
    meridian_offset_rad=0.0,
):
    refpath = assembly_reference
    with np.load(refpath) as source:
        ref = dict(source)
    panda = Panda(refpath)
    rotation = Rotation.from_euler("z", angle)
    v = rotation.apply(surface["v"]) + tr
    owners = surface["vertex_owner"]
    supported = live[owners] & (
        np.linalg.norm(current[owners] - rest_world[owners], axis=1) < 0.008
    )
    live_world = (
        WORLD.apply(v[supported] + (current - rest_world)[owners[supported]])
        + ref["origin"]
    )
    center_x = float(surface["pivot"][0])
    zlo, zhi = v[:, 2].min() + 0.010, v[:, 2].max() - 0.010
    zgrid = np.linspace(zlo - 0.004, zhi + 0.004, 301)
    section_turn = Rotation.from_euler("z", meridian_offset_rad)
    if meridian_offset_rad:
        # Slice the mesh in a radial plane, then return the blade poses to the
        # physical fruit frame before testing IK and tool/workcell clearance.
        center = rotation.apply(surface["pivot"]) + tr
        section_shift = center - section_turn.apply(center)
        center_x = float(center[0])
        roof, bottom = surface_profile(
            surface,
            live,
            section_turn.apply(current) + section_shift,
            section_turn.apply(rest_world) + section_shift,
            angle + meridian_offset_rad,
            section_turn.apply(tr) + section_shift,
            zgrid,
            center_x,
        )
    else:
        roof, bottom = surface_profile(
            surface, live, current, rest_world, angle, tr, zgrid, center_x
        )
    height = PchipInterpolator(zgrid, roof)
    axis = np.linspace(zhi, zlo, 251)
    top = height(axis)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(top), np.diff(axis)))]
    length = arc[-1]

    def path(s):
        clipped = np.clip(s, 0, length)
        z = np.interp(clipped, arc, axis)
        slope = (height(z + 0.001) - height(z - 0.001)) / 0.002
        scale = np.hypot(slope, 1)

        def smooth(x):
            a = np.clip(x, 0, 1)
            return a * a * (3 - 2 * a)

        depth = (
            0.003 * smooth(clipped / 0.010) * smooth((length - clipped) / 0.010)
            - np.maximum(-s, 0)
            - np.maximum(s - length, 0)
        )
        xyz = np.c_[
            np.full(len(z), center_x),
            height(z) - depth / scale,
            z + depth * slope / scale,
        ]
        rot = Rotation.from_rotvec(
            (-np.arctan(slope) - np.deg2rad(13))[:, None] * [1, 0, 0]
        )
        if meridian_offset_rad:
            xyz = section_turn.inv().apply(xyz - section_shift)
            rot = section_turn.inv() * rot
        return xyz, rot, depth

    knots = np.r_[
        np.linspace(-0.010, 0, 13)[:-1],
        np.linspace(0, length, int(np.ceil(length / 0.0007)) + 1),
        np.linspace(length, length + 0.010, 13)[1:],
    ]
    xyz, rot, _ = path(knots)
    wp, wr = WORLD.apply(xyz) + ref["origin"], WORLD * rot
    check = collision_checker(panda, None, ref, fruit_world=live_world)
    gaps = check_tool(
        surface, live_world, rotation, tr, refpath, ref, wp, wr, fruit_asset
    )
    mid = len(knots) // 2
    anchor = panda.ik(ref["q"][len(ref["q"]) // 2], wp[mid], wr[mid], 100)
    null = np.linalg.svd(panda.geometry(anchor)[1])[2][-1]
    q = np.empty((len(xyz), 7))
    for shift in (0.0, -0.35, 0.35, -0.7, 0.7, -1.2, 1.2):
        try:
            q[mid] = panda.ik(anchor + shift * null, wp[mid], wr[mid], 100)
            for d in (1, -1):
                for i in range(mid + d, len(q) if d == 1 else -1, d):
                    q[i] = panda.ik(q[i - d], wp[i], wr[i])
        except ValueError:
            continue
        margin = np.minimum(q - panda.limits[:, 0], panda.limits[:, 1] - q).min()
        if margin < 0.015:
            continue
        gap = check(q, stop_below=0.001)
        if gap >= 0.001:
            break
    else:
        raise ValueError("No screened elbow configuration along this meridian")
    curve = PchipInterpolator(knots, q, axis=0)

    def timing(scale):
        samples = []
        for lo, hi, vel in (
            (-0.010, 0, 0.020),
            (0, length, 0.050),
            (length, length + 0.010, 0.020),
        ):
            n = int(np.ceil(1.875 * (hi - lo) / vel * scale / 0.002))
            x = np.arange(n + 1) / n
            values = lo + (hi - lo) * x**3 * (10 - 15 * x + 6 * x**2)
            samples.extend(values if not samples else values[1:])
        return np.asarray(samples)

    s = timing(1.0)
    ratio = np.max(abs(np.diff(curve(s), axis=0)) / (0.002 * ref["q_limits"]))
    s = timing(max(1.0, ratio / 0.64))
    t = np.arange(len(s)) * 0.002
    positions, rotations, depth = path(s)
    q = np.array(
        [
            panda.ik(seed, target, orientation)
            for seed, target, orientation in zip(
                curve(s), WORLD.apply(positions) + ref["origin"], WORLD * rotations
            )
        ]
    )
    ratio = float(np.max(abs(np.diff(q, axis=0)) / (0.002 * ref["q_limits"])))
    if (
        ratio > 0.68
        or np.min(np.minimum(q - panda.limits[:, 0], panda.limits[:, 1] - q)) < 0.01
    ):
        raise ValueError(f"Retimed meridian exceeds planned joint envelope ({ratio=})")
    phases = np.where(
        s <= 0.010, "entry", np.where(s >= length - 0.010, "exit", "peel")
    )
    ref.update(time_s=t, q=q)
    np.savez_compressed(folder.parent / "reference.npz", **ref)
    sections = {"center_section_z_top_bottom_m": np.c_[zgrid, roof, bottom]}
    if meridian_offset_rad:
        sections["meridian_section_z_top_bottom_m"] = sections[
            "center_section_z_top_bottom_m"
        ]
        sections["meridian_offset_rad"] = meridian_offset_rad
        center_roof, center_bottom = surface_profile(
            surface, live, current, rest_world, angle, tr, zgrid, center_x
        )
        sections["center_section_z_top_bottom_m"] = np.c_[
            zgrid, center_roof, center_bottom
        ]
    np.savez_compressed(
        folder / "plan.npz",
        time_s=t,
        xyz_m=positions,
        quat_xyzw=rotations.as_quat(),
        phase=phases,
        depth_m=depth,
        **sections,
        rind_m=float(np.load(refpath.parent / "data/plan.npz")["rind_m"]),
    )
    dump(
        folder / "route-screen.json",
        dict(
            angle_deg=float(np.rad2deg(angle)),
            cut_meridian_deg=float(np.rad2deg(angle + meridian_offset_rad)),
            screened_poses=len(knots),
            min_joint_margin_deg=float(np.rad2deg(margin)),
            arm_clearance_mm=1000 * float(gap),
            tool_clearance=gaps,
            nominal_speed_ratio=ratio,
            central_end_inset_mm=10.0,
        ),
    )
    return np.c_[t, positions, rotations.as_quat()], phases, ratio


def build(previous, target):
    collection = previous.parent.parent
    excluded = [
        json.loads(config.read_text())["fruit_angle_rad"]
        for config in sorted(
            collection.glob(f"rejected-{target.parent.name}-angle-*/data/config.json")
        )
    ]
    with np.load(canonical(previous) / "surface.npz") as s:
        candidates = angle_candidates(
            previous, s, overlap=0.16, excluded=excluded, count=8
        )
    failures = []
    for row in candidates:
        try:
            prepare_angle(
                previous,
                target,
                inset_caps=False,
                excluded=excluded,
                angle=row["angle_rad"],
                reference_planner=plan,
            )
        except ValueError as ex:
            failures.append(
                dict(angle_deg=float(np.rad2deg(row["angle_rad"])), reason=str(ex))
            )
            dump(previous / "next-route-failures.json", failures)
            continue
        verify_handoff(previous, target)
        return
    raise RuntimeError(f"No candidate passed on this material state: {failures}")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
