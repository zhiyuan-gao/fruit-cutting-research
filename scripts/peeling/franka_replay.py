"""Build a visual USD replay in metres from the live PhysX and Warp samples."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, Vt

from franka_trial import (
    CACHE,
    ORIGIN,
    RGBD_SIZE,
    WORLD,
    camera,
    policy_cameras,
    mount_visual,
)
from franka_cucumber import CucumberAsset, CucumberView


def recorded_bonds(source, data, rest, samples):
    keys = ("edges", "break_tick", "dt")
    if all(k in data for k in keys):
        return {k: data[k] for k in keys}
    # Earlier IK exports kept the bond clock only in the raw material recording.
    stroke = source.parent / "stroke.npz"
    if stroke.is_file():
        with np.load(stroke) as raw:
            if (all(k in raw for k in (*keys, "rest", "trace", "frame_index", "particles"))
                    and np.array_equal(rest, raw["rest"])
                    and np.array_equal(data["sample_s"], raw["trace"][raw["frame_index"], 0])
                    and np.array_equal(samples, raw["particles"])):
                return {k: raw[k] for k in keys}
    return None


def replay(source, path, *, focus_on_stroke=False, island_filename="kitchen_island.usd", flesh_texture=None):
    data = np.load(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    times = data["sample_s"] * 1000
    stage.SetTimeCodesPerSecond(1000)
    stage.SetFramesPerSecond(50)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(float(times[-1]))
    assets = CACHE / "EmbodiedSWE/robobench"

    def reference(root, asset, pos, scale):
        prim = UsdGeom.Xform.Define(stage, root)
        prim.GetPrim().GetReferences().AddReference(os.path.relpath(asset, path.parent))
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp(opSuffix="world").Set(Gf.Vec3d(*pos))
        xf.AddScaleOp(opSuffix="layout").Set(Gf.Vec3f(*scale))
        return prim

    folder = assets / "suites/cutting/assets"
    fruit_origin = (
        data["solver_origin_world_m"] if "solver_origin_world_m" in data else ORIGIN
    )
    fruit = str(data["fruit"]) if "fruit" in data else "cucumber"
    fruit_asset = CucumberAsset(
        WORLD,
        fruit_origin,
        fruit=fruit,
        asset_path=source.parent / str(data["fruit_asset"]) if "fruit_asset" in data else None,
        source_translation=data.get("asset_translation_world_m"),
        outer_centers=data.get("outer_face_centers_m"),
        tip_section=bool(data["tip_section"]) if "tip_section" in data else False,
    )
    shift = fruit_asset.board_height - 0.882
    reference(
        "/World/Island", folder / island_filename, (0, 0, 0.429 + shift), (1, 1, 1)
    )
    reference(
        "/World/Board",
        folder / "chopping_board.usd",
        (-0.12, 0.13, 0.858 + shift),
        (0.01, 0.01, 0.01),
    )
    reference(
        "/World/Stand",
        folder / island_filename,
        (0, -0.58, 0.429),
        (0.40 / 1.15, 0.40 / 0.761, 1),
    )
    lights = UsdLux.DomeLight.Define(stage, "/World/Light")
    lights.CreateIntensityAttr(630)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1050)
    sun.AddRotateXYZOp().Set((30, -40, -25))
    for idx, name in enumerate(data["body_names"]):
        xf = UsdGeom.Xform.Define(stage, "/World/Robot/" + name)
        if name == "Knife":
            g = UsdGeom.Mesh.Define(stage, str(xf.GetPath()) + "/Blade")
            v = data["verts"]
            f = data["faces"]
            g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype("f")))
            g.CreateFaceVertexCountsAttr([3] * len(f))
            g.CreateFaceVertexIndicesAttr(f.ravel().tolist())
            g.CreateSubdivisionSchemeAttr("none")
            g.CreateDisplayColorAttr([(0.26, 0.32, 0.36)])
        else:
            usd = assets / f"robots/assets/franka/Props/{name}.usd"
            if not usd.is_file():
                raise FileNotFoundError(usd)
            UsdGeom.Xform.Define(
                stage, str(xf.GetPath()) + "/Visual"
            ).GetPrim().GetReferences().AddReference(os.path.relpath(usd, path.parent))
        tp = xf.AddTranslateOp()
        qr = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        for j, (time, pose) in enumerate(zip(times, data["links"][:, idx])):
            val = Gf.Vec3d(*map(float, pose[:3]))
            quat = Gf.Quatf(float(pose[3]), Gf.Vec3f(*map(float, pose[4:])))
            if j == 0:
                tp.Set(val)
                qr.Set(quat)
            tp.Set(val, float(time))
            qr.Set(quat, float(time))
    mount_visual(stage, "/World/Robot/panda_hand")
    rest = data["rest"]
    if len(rest):
        samples = data["particles"]
        bonds = recorded_bonds(source, data, rest, samples) if "sample_pieces" in data else None
        view = CucumberView(stage, fruit_asset, rest, data["skin"], bonds)
        if flesh_texture is not None:
            view.bind_flesh_image(stage, flesh_texture)
        result = source.parent / "result.json"
        if "sample_pieces" in data:
            for time, pts, pieces, cut in zip(
                times, samples, data["sample_pieces"], data["sample_cut"], strict=True
            ):
                tick = round(float(time) * 0.001 / float(bonds["dt"])) if bonds is not None else None
                view.update(pts, pieces, cut, float(time), tick=tick)
        elif result.is_file() and json.loads(result.read_text())["cut_bonds"] == 0:
            pieces = np.zeros(len(rest), dtype=int)
            for time, pts in zip(times, samples, strict=True):
                view.update(pts, pieces, False, float(time))
        else:
            # Old recordings lack time-resolved topology. Show their measured
            # patch particles so the final piece labels do not leak into earlier frames.
            view.mesh.CreateVisibilityAttr("invisible")
            for name, mask, color in [
                ("SkinPoints", view.skin, (0.18, 0.42, 0.11)),
                ("FleshPoints", ~view.skin, (0.72, 0.82, 0.43)),
            ]:
                cloud = UsdGeom.Points.Define(stage, "/World/" + fruit.capitalize() + "/" + name)
                cloud.CreateWidthsAttr(view.interior.GetWidthsAttr().Get())
                cloud.SetWidthsInterpolation("constant")
                cloud.CreateDisplayColorAttr([color])
                for i, (time, pts) in enumerate(zip(times, samples, strict=True)):
                    world = WORLD.apply(pts[mask]) + fruit_origin
                    val = Vt.Vec3fArray.FromNumpy(world.astype("f"))
                    if i == 0:
                        cloud.GetPointsAttr().Set(val)
                    cloud.GetPointsAttr().Set(val, float(time))
    policy_cameras(stage)
    camera(stage, "/World/WorkCamera", [1.08, -1.44, 1.77], [0, -0.27, 1.16], [0, 0, 1])
    camera(stage, "/World/KnifeCamera", [0.062, 0.054, 0.936], [0, 0, 0.913], [0, 0, 1])
    if "solver_origin_world_m" in data:
        edge = data["links"][:, list(data["body_names"]).index("Knife"), :3]
        if fruit != "cucumber" or focus_on_stroke or np.ptp(edge[:, 0]) > 0.029:
            focus = (edge.min(axis=0) + edge.max(axis=0)) / 2
            close = camera(
                stage,
                "/World/PeelCloseCamera",
                focus + ([0.045, 0.15, 0.09] if fruit == "cucumber" else [0.105, 0.050, 0.026]),
                focus,
                [0, 0, 1],
            )
            close.CreateVerticalApertureAttr(
                close.GetHorizontalApertureAttr().Get() * RGBD_SIZE[1] / RGBD_SIZE[0]
            )
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--flesh-texture", type=Path, help="Shallow cucumber flesh image, lengthwise fibres horizontal (50 × 33 mm)")
    args = parser.parse_args()
    replay(args.trial, args.output.resolve(), flesh_texture=args.flesh_texture)
