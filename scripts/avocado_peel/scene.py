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
from panda import ROOT, WORLD
from peeling_env.fruit import PATCHES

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


def fruit(stage, poses, edge, origin, samples, times):
    source = Usd.Stage.Open(str(MODEL))
    src_root = "/World/CulinaryCut/Fruit"
    original = UsdGeom.Mesh.Get(source, src_root + "/Peel")
    # The validated first lane has direction -1, which composes with the solver
    # basis and the asset patch frame to give a pure translation in world space.
    anchor, axes = PATCHES["avocado"]
    np.testing.assert_allclose(WORLD.as_matrix() @ np.diag([-1, 1, -1]) @ axes, np.eye(3), atol=1e-12)
    shift = origin - np.asarray(anchor)
    root = UsdGeom.Xform.Define(stage, "/World/Avocado")
    root.GetPrim().GetReferences().AddReference(relative(MODEL, stage), src_root)
    root.AddTranslateOp().Set(Gf.Vec3d(*shift))
    p = np.asarray(original.GetPointsAttr().Get())
    np.testing.assert_allclose(UsdGeom.XformCache().GetLocalToWorldTransform(original.GetPrim()), np.eye(4))
    faces = np.asarray(original.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    shell = trimesh.Trimesh(p, faces, process=False)
    groups = trimesh.graph.connected_components(shell.face_adjacency, nodes=np.arange(len(faces)))
    outer, = [g for g in groups if shell.submesh([g], append=True).volume > 0]
    faces = faces[outer]
    exterior = trimesh.Trimesh(p + shift, faces, process=False)
    first = peel_ticks(exterior, poses, edge)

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
    topology.Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.ravel())))
    for k in samples:
        removed = (first >= 0) & (first <= k)
        triangles = faces.copy()
        triangles[removed] = faces[removed, :1]
        topology.Set(Vt.IntArray.FromNumpy(triangles.ravel()), times[k])
    return first, outer, exterior.area_faces, exterior.bounds


def capture(app, dest):
    with np.load(dest / "control.npz") as controls:
        time_s = controls["time_s"]
        names = controls["body_names"].tolist()
        links = controls["links_world"]
    with np.load(EXPERT / "stroke.npz") as tool, np.load(EXPERT / "reference.npz") as reference:
        edge, origin = tool["edge"], reference["origin"]
    # Record both boundaries of this episode including its off-grid terminal state.
    samples = np.unique(np.r_[np.arange(0, len(time_s), 25), len(time_s) - 1])
    times = time_s * 1000
    file = dest / "scene.usdc"
    stage = Usd.Stage.CreateNew(str(file))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetTimeCodesPerSecond(1000)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(times[-1])
    workcell(stage, names, links, samples, times)
    first, face_ids, areas, bounds = fruit(stage, links[:, names.index("Knife")], edge, origin, samples, times)
    exposed = (first >= 0)
    if not exposed.any() or (first == 0).any():
        raise ValueError("Expected intact skin at reset and exposed flesh after contact")
    np.savez_compressed(dest / "peel.npz", source_face_index=face_ids, first_control_index=first,
                        area_m2=areas, observation_control_index=samples)
    focus = bounds.mean(axis=0) + [0.0, 0.0, 0.018]
    fixed = camera(stage, "/World/FruitCamera", focus + [0.040, 0.190, 0.145], focus, [0, 0, 1])
    fixed.CreateFocalLengthAttr(24)
    overview = camera(stage, "/World/WorkCamera", [1.40, -1.28, 1.40], [0, -0.23, 1.00], [0, 0, 1])
    overview.CreateFocalLengthAttr(25)
    for cam in (fixed, overview):
        cam.CreateVerticalApertureAttr(cam.GetHorizontalApertureAttr().Get() * 416 / 640)
    stage.GetRootLayer().Save()
    views = {"fixed": "/World/FruitCamera", "wrist": WRIST, "overview": "/World/WorkCamera"}
    count = render(file, True, app=app, views=views, times=times[samples], exact_rgbd_times=True)
    stats = dict(episodes=1, strokes=1, expert="moderate/stroke-001", simulation_s=float(time_s[-1]),
                 control_intervals=len(time_s)-1, rgbd_frames_per_camera=count,
                 first_exposure_s=float(time_s[first[exposed].min()]),
                 exposed_area_cm2=float(areas[exposed].sum()*1e4), exposed_faces=int(exposed.sum()),
                 outer_surface_area_cm2=float(areas.sum()*1e4))
    (dest / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
