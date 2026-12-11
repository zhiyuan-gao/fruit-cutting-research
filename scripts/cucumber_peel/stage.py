"""Render actual torque-driven FK alongside the recorded Taichi material states."""

from pathlib import Path
import argparse
import json
import os
import sys
import time
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

root = Path.cwd()
sys.path.insert(0, str(root / "scripts/peeling"))
from franka_trial import WORLD
from franka_replay import replay
from franka_cucumber import CucumberAsset


def camera_transform(eye, target):
    return (
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    )


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("case", type=Path)
parser.add_argument("--flesh-texture", type=Path, help="Shallow cucumber flesh image, lengthwise fibres horizontal (50 × 33 mm)")
args = parser.parse_args()
case = args.case
(case / "render-start.json").write_text(json.dumps({"monotonic_s": time.monotonic()}) + "\n")
cfg = json.loads((case / "config.json").read_text())
from prepare import fruit_asset
asset = fruit_asset(case, cfg)
from material import canonical
with np.load(canonical(case) / "surface.npz") as surface:
    placement = {}
    if "asset_translation_world_m" in surface:
        placement = dict(asset_translation_world_m=surface["asset_translation_world_m"],
                         outer_face_centers_m=surface["v"][surface["f"]].mean(axis=1))
    elif cfg.get("shape_specific_route"):
        placement = dict(outer_face_centers_m=surface["v"][surface["f"]].mean(axis=1))
fruit_name = cfg.get("fruit", "cucumber")
if cfg["stroke_id"] > 1:
    import franka_replay
    from sequence_view import view_for

    franka_replay.CucumberView = view_for(case)
with (
    np.load(case / "joint-torques.npz") as arm,
    np.load(case / "controls.npz") as c,
    np.load(case / "rollout.npz") as r,
    np.load(case / "stroke.npz") as s,
):
    idx = r["idx"]
    stamps = arm["time_s"][idx]
    origins = arm["solver_origin_world_m"]
    names = arm["body_names"]
    links = arm["links"][idx]
    tip = links[:, names.tolist().index("Knife")]
    cmd = c["executed_trace"]
    np.testing.assert_allclose(tip[:, :3], WORLD.apply(cmd[idx, 1:4]) + origins, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        (
            Rotation.from_quat(np.roll(tip[:, 3:], -1, axis=1)).inv()
            * WORLD
            * Rotation.from_quat(cmd[idx, 4:])
        ).magnitude(),
        0.0,
        atol=1e-7,
    )
    assert np.array_equal(arm["time_s"], cmd[:, 0])
    cuts = r["break_tick"]
    first = cuts[cuts > 0].min(initial=np.iinfo("i4").max)
    parts = r["particles"]
    ids = r["sample_pieces"]
    assert np.isfinite(parts).all()
    if (case / "material-start.npz").exists():
        with np.load(case / "material-start.npz") as init:
            np.testing.assert_array_equal(parts[0], init["x"])
    else:
        np.testing.assert_array_equal(parts[0], s["rest"].astype("f4"))
    np.savez_compressed(
        case / "trajectory.npz",
        fruit=fruit_name,
        **placement,
        fruit_asset=os.path.relpath(asset, case),
        dt=cfg["dt_s"],
        time_s=cmd[:, 0],
        sample_s=stamps,
        recorded_indices=idx,
        links=links,
        body_names=names,
        joint_pos_rad=arm["q_rad"],
        target_joint_pos_rad=arm["reference_q_rad"],
        solver_origin_world_m=origins,
        knife_xyz_m=cmd[:, 1:4],
        knife_quat_xyzw=cmd[:, 4:],
        phase=c["phase"],
        particles=parts,
        sample_pieces=ids,
        sample_cut=idx * cfg["substeps_per_interval"] >= first,
        break_tick=cuts,
        opened_bonds=r["opened_bonds"],
        **{k: s[k] for k in ("rest", "skin", "edges", "verts", "faces")},
    )
del parts, ids
stage_path = (case / "scene.pending.usdc").resolve()
replay(
    case / "trajectory.npz",
    stage_path,
    focus_on_stroke=True,
    island_filename="kitchen_island_local.usdc",
    flesh_texture=args.flesh_texture,
)
stage = Usd.Stage.Open(str(stage_path))
if cfg.get("tool_layout") == "horizontal_sleeve":
    # The source USD already contains the hand, both closed fingers and the tool.
    hand = "/World/Robot/panda_hand"
    for prim in (hand + "/Visual", hand + "/KnifeAdapter", "/World/Robot/panda_leftfinger/Visual",
                 "/World/Robot/panda_rightfinger/Visual", "/World/Robot/Knife/Blade", "/World/Stand"):
        stage.RemovePrim(prim)
    model = UsdGeom.Xform.Define(stage, hand + "/MountedSleeve")
    model.GetPrim().GetReferences().AddReference(os.path.relpath(root / cfg["tool_asset"], stage_path.parent))
    rig = UsdGeom.Xform.Define(stage, hand + "/WristD435")
    rig_file = root / "demo/cucumber-peel/sleeve/d435-rig.usdc"
    rig.GetPrim().GetReferences().AddReference(os.path.relpath(rig_file, stage_path.parent))
    if not UsdGeom.Camera.Get(stage, hand + "/WristD435/OfficialD435/RGB"):
        raise ValueError("Missing official wrist RGB camera")
    lo, hi = np.array(cfg["stand_bounds_world_m"])
    stand = UsdGeom.Cube.Define(stage, "/World/Stand")
    stand.CreateSizeAttr(1)
    stand.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    stand.AddScaleOp().Set(Gf.Vec3f(*(hi - lo)))
    stand.CreateDisplayColorAttr([(0.21, 0.24, 0.26)])
    edge = stage.GetPrimAtPath(hand + "/MountedSleeve/PeelingEdgeFrame")
    for t, pose in zip(stamps, tip):
        mat = np.array(UsdGeom.XformCache(float(t * 1000)).GetLocalToWorldTransform(edge)).T
        np.testing.assert_allclose(mat[:3, 3], pose[:3], atol=2e-6, rtol=0)
        np.testing.assert_allclose(mat[:3, :3], Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix(), atol=2e-6, rtol=0)
fruit = CucumberAsset(WORLD, origins, fruit=fruit_name, asset_path=asset, source_translation=placement.get("asset_translation_world_m"))
center = (fruit.world.max(0) + fruit.world.min(0)) / 2
focus = center + [0, 0, 0.035]
wide = UsdGeom.Camera.Get(stage, "/World/WorkCamera")
close = UsdGeom.Camera.Get(stage, "/World/PeelCloseCamera")
for cam in [wide, close]:
    cam.CreateVerticalApertureAttr(cam.GetHorizontalApertureAttr().Get() * 416 / 640)
if cfg.get("tool_layout") == "horizontal_sleeve":
    wide.GetOrderedXformOps()[0].Set(camera_transform([1.40, -1.28, 1.34], [0, -0.23, 0.96]))
    wide.CreateFocalLengthAttr(44.0)
    wide.CreateHorizontalApertureAttr(36.0)
    wide.CreateVerticalApertureAttr(36.0 * 416 / 640)
else:
    wide.GetOrderedXformOps()[0].Set(camera_transform(focus + [0.045, 0.395, 0.168], focus))
op = close.GetOrderedXformOps()[0]
for k, t in enumerate(stamps):
    focus = tip[k, :3] + [0.001, 0, 0.004]
    xf = camera_transform(focus + [0.040, 0.160, 0.068], focus)
    op.Set(xf, float(t * 1000))
    if k == 0:
        op.Set(xf)
np.testing.assert_allclose(
    np.asarray(
        UsdGeom.Mesh.Get(stage, f"/World/{fruit_name.capitalize()}/ActiveSkin").GetPointsAttr().GetTimeSamples()
    )
    / 1000,
    stamps,
    atol=1e-9,
    rtol=0,
)
stage.GetRootLayer().Save()
del stage
stage_path.replace(case / "scene.usdc")
print("replay", case, "frames", len(stamps), "duration", stamps[-1], flush=True)
