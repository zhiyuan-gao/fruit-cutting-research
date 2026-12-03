"""Expose the official pulp wherever the measured blade sweeps under the skin."""

from pathlib import Path
import json
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from franka_camera import render
from franka_trial import camera
from panda import ROOT
from sequence import FruitPlacement, episode_scale

MODEL = ROOT / "assets/models/avocado.usdz"
EXPERT = ROOT / "configs/avocado-peel"
SLEEVE = ROOT / "demo/cucumber-peel/sleeve"
HAND = "/World/Robot/panda_hand"
WRIST = HAND + "/WristD435/OfficialD435/RGB"


def relative(asset, stage):
    return os.path.relpath(asset, Path(stage.GetRootLayer().realPath).parent)


def workcell(stage, names, links, samples, times):
    archived = SLEEVE / "workcell/stroke-01.usdc"
    for name in ("Island", "Board", "Light", "Sun", "RobotStand"):
        path = "/World/" + name
        stage.DefinePrim(path).GetReferences().AddReference(relative(archived, stage), path)
    props = ROOT / ".cache/franka/EmbodiedSWE/robobench/robots/assets/franka/Props"
    for name in [f"panda_link{i}" for i in range(8)] + ["panda_hand"]:
        path = "/World/Robot/" + name
        node = UsdGeom.Xform.Define(stage, path)
        assets = {"Visual": props / f"{name}.usd"} if name != "panda_hand" else {
            "MountedSleeve": SLEEVE / "panda-horizontal-blade-d435.usdc",
            "WristD435": SLEEVE / "d435-rig.usdc",
        }
        for child, file in assets.items():
            if not file.is_file():
                raise FileNotFoundError(file)
            stage.DefinePrim(path + "/" + child).GetReferences().AddReference(relative(file, stage))
        move, orient = node.AddTranslateOp(), node.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        for k in samples:
            pose = links[k, names.index(name)]
            xyz = Gf.Vec3d(*pose[:3])
            quat = Gf.Quatf(float(pose[3]), Gf.Vec3f(*pose[4:]))
            if k == 0:
                move.Set(xyz)
                orient.Set(quat)
            move.Set(xyz, times[k])
            orient.Set(quat, times[k])
    if not UsdGeom.Camera.Get(stage, WRIST):
        raise ValueError("Missing mounted D435 camera")
    blade = stage.GetPrimAtPath(HAND + "/MountedSleeve/PeelingEdgeFrame")
    for k in samples:
        matrix = np.asarray(UsdGeom.XformCache(times[k]).GetLocalToWorldTransform(blade)).T
        pose = links[k, names.index("Knife")]
        np.testing.assert_allclose(matrix[:3, 3], pose[:3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(matrix[:3, :3], Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix(),
                                   atol=2e-6, rtol=0)


def peel_ticks(mesh, poses, edge):
    # Use only the upper surface. Each test is in world metres at an actual 500 Hz state.
    # Sample the cutting edge every 0.5 mm; the 0.8 mm footprint joins adjacent samples.
    eligible = np.flatnonzero(mesh.face_normals[:, 2] > 0)
    centers = mesh.triangles_center[eligible]
    surface = cKDTree(centers)
    first = np.full(len(mesh.faces), -1, np.int32)
    sampled_edge = edge[::2]
    for k, pose in enumerate(poses):
        blade = Rotation.from_quat(np.roll(pose[3:], -1)).apply(sampled_edge) + pose[:3]
        nearby = surface.query_ball_point(blade[::6], r=0.0065)
        ids = np.unique([f for group in nearby for f in group]).astype(int)
        ids = ids[first[eligible[ids]] < 0]
        if len(ids) == 0:
            continue
        distance, nearest = cKDTree(blade[:, :2]).query(centers[ids, :2])
        depth = centers[ids, 2] - blade[nearest, 2]
        crossed = (distance <= 0.0008) & (depth >= 0.0) & (depth <= 0.005)
        first[eligible[ids[crossed]]] = k
    return first


def fruit(stage, poses, edge, angles, samples, times, offset, previous, scale):
    source = Usd.Stage.Open(str(MODEL))
    src_root = "/World/CulinaryCut/Fruit"
    original = UsdGeom.Mesh.Get(source, src_root + "/Peel")
    placement = FruitPlacement(scale)
    root = UsdGeom.Xform.Define(stage, "/World/Avocado")
    root.GetPrim().GetReferences().AddReference(relative(MODEL, stage), src_root)
    translation, orientation = root.AddTranslateOp(), root.AddRotateXOp()
    for k in samples:
        rot, shift = placement.transform(angles[k])
        shift = shift + rot.apply(placement.center * (1 - placement.scale))
        if k == 0:
            translation.Set(Gf.Vec3d(*shift))
            orientation.Set(-np.rad2deg(angles[k]))
        translation.Set(Gf.Vec3d(*shift), times[k])
        orientation.Set(-np.rad2deg(angles[k]), times[k])
    root.AddScaleOp().Set(Gf.Vec3f(*placement.scale))
    raw_points = np.asarray(original.GetPointsAttr().Get())
    p = placement.center + (raw_points - placement.center) * placement.scale
    np.testing.assert_allclose(UsdGeom.XformCache().GetLocalToWorldTransform(original.GetPrim()), np.eye(4))
    faces = np.asarray(original.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    world_mesh = UsdGeom.Xformable(root.GetPrim()).ComputeLocalToWorldTransform(times[0])
    rendered = raw_points @ np.asarray(world_mesh)[:3, :3] + np.asarray(world_mesh)[3, :3]
    rot, shift = placement.transform(angles[0])
    np.testing.assert_allclose(rendered, rot.apply(p) + shift, atol=1e-7, rtol=0)
    shell = trimesh.Trimesh(raw_points, faces, process=False)
    groups = trimesh.graph.connected_components(shell.face_adjacency, nodes=np.arange(len(faces)))
    outer, = [g for g in groups if shell.submesh([g], append=True).volume > 0]
    faces = faces[outer]
    exterior = trimesh.Trimesh(p, faces, process=False)
    first = np.full(len(outer), -1, np.int32)
    if previous is not None:
        with np.load(previous) as parent:
            np.testing.assert_array_equal(parent["source_face_index"], outer)
            first[:] = parent["first_control_index"]
            if np.any(first > offset):
                raise ValueError("Parent contains a future cut")
    # The blade is raised during rolling. Verify separation against the entire
    # rigid shell, then apply the same measured-edge test at both stationary poses.
    moving = np.r_[False, abs(np.diff(angles)) > 1e-12] | np.r_[abs(np.diff(angles)) > 1e-12, False]
    min_clearance = None
    if moving.any():
        clearance = []
        for k in np.flatnonzero(moving):
            rot, shift = placement.transform(angles[k])
            center_z = rot.apply(placement.center)[2] + shift[2]
            heights = placement.hull[:, 1]*np.cos(angles[k]) - placement.hull[:, 0]*np.sin(angles[k])
            tip = poses[k]
            blade = Rotation.from_quat(np.roll(tip[3:], -1)).apply(edge) + tip[:3]
            clearance.append(blade[:, 2].min() - (center_z + heights.max()))
        min_clearance = float(min(clearance))
        if min_clearance < 0.005:
            raise ValueError(f"Blade approaches rotating fruit to {min_clearance:.5f} m")
    rest = np.flatnonzero(~moving)
    for indices in np.split(rest, np.flatnonzero(np.diff(rest) != 1) + 1):
        if not len(indices):
            continue
        angle = angles[indices[0]]
        np.testing.assert_allclose(angles[indices], angle, atol=1e-9, rtol=0)
        rot, shift = placement.transform(angle)
        placed = trimesh.Trimesh(rot.apply(p) + shift, faces, process=False)
        contact = peel_ticks(placed, poses[indices], edge)
        new = (first < 0) & (contact >= 0)
        first[new] = indices[contact[new]] + offset

    # Keep the original flesh and pit. Replace the closed two-sided skin shell
    # with its textured outer surface so the official flesh is visible in the cut.
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Avocado/Peel")).MakeInvisible()
    skin = UsdGeom.Mesh.Define(stage, "/World/Avocado/OuterSkin")
    skin.CreatePointsAttr(original.GetPointsAttr().Get())
    skin.CreateNormalsAttr(original.GetNormalsAttr().Get())
    skin.SetNormalsInterpolation(original.GetNormalsInterpolation())
    skin.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    skin.CreateExtentAttr(original.GetExtentAttr().Get())
    skin.CreateSubdivisionSchemeAttr("none")
    uv = np.asarray(UsdGeom.PrimvarsAPI(original).GetPrimvar("st").ComputeFlattened()).reshape(-1, 3, 2)
    st = UsdGeom.PrimvarsAPI(skin).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
    st.Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv[outer].reshape(-1, 2))))
    material = UsdShade.Material.Get(stage, "/World/Avocado/Looks/Peel")
    UsdShade.MaterialBindingAPI.Apply(skin.GetPrim()).Bind(material)
    topology = skin.CreateFaceVertexIndicesAttr()
    for k in samples:
        removed = (first >= 0) & (first <= k + offset)
        triangles = faces.copy()
        triangles[removed] = faces[removed, :1]
        value = Vt.IntArray.FromNumpy(triangles.ravel())
        if k == 0:
            topology.Set(value)
        topology.Set(value, times[k])
    return first, outer, exterior.area_faces, placement.center_world, min_clearance


def capture(app, episode, chapter=None):
    dest = episode / f"stroke-{chapter:02d}" if chapter else episode
    dest.mkdir(exist_ok=True)
    with np.load(episode / "control.npz") as controls:
        time_s = controls["time_s"]
        names = controls["body_names"].tolist()
        links = controls["links_world"]
    offset, cut_start, end = 0, 0, len(time_s) - 1
    angles = np.zeros(len(time_s))
    if chapter is not None:
        with np.load(episode / "sequence.npz") as seq:
            offset, cut_start, end = seq["chapter_indices"][chapter - 1].tolist()
            angles = seq["fruit_angle_rad"][offset:end + 1]
        time_s = time_s[offset:end + 1]
        links = links[offset:end + 1]
    with np.load(EXPERT / "stroke.npz") as tool:
        edge = tool["edge"]
    # Shared 20 Hz clock plus chapter endpoints. Adjacent chapter endpoints
    # refer to the same control state and are merged in the episode preview.
    samples = np.unique(np.r_[0, np.arange((-offset) % 25, len(time_s), 25), len(time_s)-1])
    times = time_s * 1000
    file = dest / "scene.usdc"
    stage = Usd.Stage.CreateNew(str(file))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(1000)
    stage.SetStartTimeCode(times[0])
    stage.SetEndTimeCode(times[-1])
    workcell(stage, names, links, samples, times)
    previous = episode / f"stroke-{chapter-1:02d}/peel.npz" if chapter and chapter > 1 else None
    first, face_ids, areas, center, clearance = fruit(
        stage, links[:, names.index("Knife")], edge, angles, samples, times, offset, previous, episode_scale(episode))
    exposed = first >= 0
    new = exposed & (first > offset)
    if not new.any() or (first == 0).any():
        raise ValueError("Expected new exposed flesh and intact skin at the episode start")
    np.savez_compressed(dest / "peel.npz", source_face_index=face_ids, first_control_index=first,
                        area_m2=areas, observation_control_index=samples + offset)
    focus = center + [0.0, 0.0, 0.018]
    fixed = camera(stage, "/World/FruitCamera", focus + [0.040, 0.190, 0.145], focus, [0, 0, 1])
    fixed.CreateFocalLengthAttr(24)
    overview = camera(stage, "/World/WorkCamera", [1.40, -1.28, 1.40], [0, -0.23, 1.00], [0, 0, 1])
    overview.CreateFocalLengthAttr(25)
    for cam in (fixed, overview):
        cam.CreateVerticalApertureAttr(cam.GetHorizontalApertureAttr().Get() * 416 / 640)
    stage.GetRootLayer().Save()
    views = {"fixed": "/World/FruitCamera", "wrist": WRIST, "overview": "/World/WorkCamera"}
    metadata = episode / "shape.json"
    seed = None
    if metadata.is_file():
        import omni.replicator.core as rep
        # The manifest fixes the geometry; the per-chapter seed is also stable
        # when only the unfinished render chapters are replayed after a stop.
        acquisition_seed = json.loads(metadata.read_text())["acquisition_seed"]
        seed = int(np.random.SeedSequence([acquisition_seed, chapter or 1]).generate_state(1)[0]) & 0x7fffffff
        rep.set_global_seed(seed)
        if rep.get_global_seed() != seed:
            raise RuntimeError("The camera randomizer seed was not applied")
    count = render(file, True, app=app, views=views, times=times[samples], exact_rgbd_times=True)
    stats = dict(episodes=1, strokes=1, expert=f"moderate/stroke-{chapter or 1:03d}", simulation_s=float(time_s[-1] - time_s[0]),
                 control_intervals=len(time_s)-1, rgbd_frames_per_camera=count,
                 first_exposure_s=float(time_s[first[new].min() - offset]),
                 exposed_area_cm2=float(areas[exposed].sum()*1e4), exposed_faces=int(exposed.sum()),
                 outer_surface_area_cm2=float(areas.sum()*1e4))
    stats["scale_xyz"] = episode_scale(episode).tolist()
    if seed is not None:
        stats["replicator_seed"] = seed
    if chapter is not None:
        stats.pop("episodes")
        stats.update(chapter=chapter, start_s=float(time_s[0]), end_s=float(time_s[-1]),
                     cut_start_s=float(time_s[cut_start-offset]), lane_deg=float(np.rad2deg(angles[-1]) % 360),
                     new_area_cm2=float(areas[new].sum() * 1e4), min_turn_clearance_m=clearance,
                     new_faces_during_transfer=int(np.count_nonzero(new & (first < cut_start))))
    pending = dest / "summary.json.tmp"
    pending.write_text(json.dumps(stats, indent=2) + "\n")
    pending.replace(dest / "summary.json")
