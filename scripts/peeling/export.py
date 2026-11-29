"""Create an Isaac-readable, Z-up, measured-particle replay and separate cutaway."""

from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt
from scipy.spatial.transform import Rotation
from fruit_setup import recorded_cases, tissue_colors
from report import labels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from sample_view import mesh, points  # noqa: E402
from section import bevel_section  # noqa: E402

# Solver (lateral, outward, reverse stroke) -> right-handed Z-up stage.
WORLD = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
OFFSET = np.array([0, 0.10, 0])


def camera(stage, name, eye, target):
    cam = UsdGeom.Camera.Define(stage, "/World/" + name)
    cam.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    cam.CreateClippingRangeAttr((0.0001, 3))
    cam.CreateFocalLengthAttr(26)
    return cam


def export(folder, path, serial=False):
    cases = ("serial",) if serial else recorded_cases(folder)
    with np.load(folder / (cases[0] + ".npz")) as first:
        fruit = str(first.get("fruit", "cucumber"))
    show_whole = serial or fruit != "cucumber"
    section_offset = OFFSET + np.array([1.0, 0.0, 0.0]) if show_whole else OFFSET
    palette = np.array([[0.17, 0.37, 0.12], [0.66, 0.78, 0.42]])
    if fruit != "cucumber":
        rgb = tissue_colors(fruit) / 255.0
        palette = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    stage = Usd.Stage.CreateNew(str(path.resolve()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.SetTimeCodesPerSecond(24)
    stage.SetFramesPerSecond(24)
    info = world.GetPrim().CreateAttribute("peeling:trial", Sdf.ValueTypeNames.String)
    time = world.GetPrim().CreateAttribute(
        "peeling:timeSeconds", Sdf.ValueTypeNames.Double
    )
    links = world.GetPrim().CreateAttribute(
        "peeling:brokenBonds", Sdf.ValueTypeNames.Int
    )
    volume_check = world.GetPrim().CreateAttribute(
        "peeling:minimumJSoFar", Sdf.ValueTypeNames.Double
    )
    entries = world.GetPrim().CreateAttribute(
        "peeling:knifeEntriesSoFar", Sdf.ValueTypeNames.Int
    )
    eye = np.array([0.033, -0.065, 0.033])
    target = np.array([0, 0, 0.006])
    camera(stage, "CloseupCamera", eye, target)
    camera(
        stage,
        "SectionCamera",
        np.array([0, -0.071, 0.002]) + section_offset,
        np.array([0, 0, 0.002]) + section_offset,
    )
    stage.GetRootLayer().customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*target)}
        }
    }
    start = 0
    sample_frames = {}
    pieces = {}
    if serial:
        held = np.load(ROOT / "outputs/peeling/held-20mm.npz")
        held_node = mesh(
            stage, "/World/HeldFruit", held["vertices"] @ WORLD.T, held["faces"]
        )
        held_node.CreateDisplayColorAttr([(0.12, 0.29, 0.085)])
        camera(
            stage,
            "WholeCamera",
            np.array([0.040, -0.34, 0.17]),
            np.array([0.0, 0.0, -0.015]),
        )
    elif show_whole:
        with np.load(folder / "held.npz") as held:
            exterior = held["vertices"] @ WORLD.T
            node = mesh(stage, "/World/HeldFruit", exterior, held["faces"])
            node.CreateDisplayColorAttr([tuple(palette[0])])
            if "stem_vertices" in held:
                stem = mesh(
                    stage,
                    "/World/Stem",
                    held["stem_vertices"] @ WORLD.T,
                    held["stem_faces"],
                )
                stem.CreateDisplayColorAttr([(0.11, 0.047, 0.019)])
        center = (exterior.min(0) + exterior.max(0)) * 0.5
        eye = center + np.array([0.65, -1.15, 0.95]) * np.ptp(exterior, axis=0).max()
        camera(stage, "WholeCamera", eye, center)
        stage.GetRootLayer().customLayerData = {
            "cameraSettings": {
                "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*center)}
            }
        }
    world.GetPrim().CreateAttribute("peeling:fruit", Sdf.ValueTypeNames.String).Set(
        fruit
    )
    for case in cases:
        with np.load(folder / (case + ".npz")) as file:
            d = dict(file)
        sample_frames[case] = [start, start + len(d["frames"]) - 1]
        if not start:
            tools = []
            groups = []
            for section in (False, True):
                base = "/World/Section" if section else "/World/Closeup"
                UsdGeom.Xform.Define(stage, base)
                for name, rgb, skin in [
                    ("Skin", tuple(palette[0]), True),
                    ("Pulp", tuple(palette[1]), False),
                ]:
                    node = UsdGeom.Points.Define(stage, base + "/" + name)
                    node.CreateDisplayColorAttr([rgb])
                    node.CreateWidthsAttr([float(d["spacing"]) * 1.18])
                    node.SetWidthsInterpolation("constant")
                    groups.append((section, skin, node))
                verts, faces = (
                    bevel_section(d["verts"], d["faces"])
                    if section
                    else (d["verts"], d["faces"])
                )
                knife = mesh(stage, base + "/Knife", verts, faces)
                knife.CreateDisplayColorAttr([(0.43, 0.52, 0.59)])
                tools.append((section, knife.AddTransformOp()))
        for i, step in enumerate(d["frames"]):
            f = start + i
            saved = dict(d)
            x = saved["x"][i]
            R = Rotation.from_quat(d["rot"][i]).as_matrix()
            for section, op in tools:
                transform = np.eye(4)
                transform[:3, :3] = (WORLD @ R).T
                transform[3, :3] = WORLD @ d["origins"][i] + (
                    section_offset if section else 0
                )
                op.Set(Gf.Matrix4d(transform.tolist()), f)
            lab = labels(d, step)
            largest = np.bincount(lab).argmax()
            visible = set()
            for c in np.unique(lab):
                if c == largest:
                    continue
                ids = np.flatnonzero(lab == c)
                name = f"{case}_Piece_{ids[0]}"
                if name not in pieces:
                    node = UsdGeom.Points.Define(stage, "/World/Closeup/" + name)
                    node.CreateWidthsAttr([float(d["spacing"]) * 1.18])
                    node.SetWidthsInterpolation("constant")
                    node.CreateDisplayColorPrimvar("vertex")
                    node.GetVisibilityAttr().Set("invisible", 0)
                    pieces[name] = node
                node = pieces[name]
                visible.add(name)
                pos = x[ids] @ WORLD.T
                node.GetVisibilityAttr().Set("inherited", f)
                node.GetPointsAttr().Set(points(pos), f)
                node.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(ids.astype("i8")), f)
                node.GetDisplayColorAttr().Set(
                    points(
                        np.where(
                            d["skin"][ids, None],
                            palette[0],
                            palette[1],
                        )
                    ),
                    f,
                )
                node.GetExtentAttr().Set(
                    points([pos.min(0) - d["spacing"], pos.max(0) + d["spacing"]]), f
                )
            for name, node in pieces.items():
                if name not in visible:
                    node.GetVisibilityAttr().Set("invisible", f)
            for section, skin, node in groups:
                mask = d["skin"] == skin
                if section:
                    mask &= abs(x[:, 0]) <= float(d["spacing"]) * 0.72
                else:
                    mask &= lab == largest
                ids = np.flatnonzero(mask)
                pos = x[ids] @ WORLD.T + (section_offset if section else 0)
                node.GetPointsAttr().Set(points(pos), f)
                node.GetIdsAttr().Set(Vt.Int64Array.FromNumpy(ids.astype("i8")), f)
                if len(pos):
                    node.GetExtentAttr().Set(
                        points([pos.min(0) - d["spacing"], pos.max(0) + d["spacing"]]),
                        f,
                    )
            volume_check.Set(float(d["min_j"][:step].min()) if step else 1.0, f)
            entries.Set(int(d["crossings"][:step].sum()), f)
            info.Set(case, f)
            time.Set(float(step * d["dt"]), f)
            links.Set(
                int(
                    np.count_nonzero((d["break_step"] > 0) & (d["break_step"] <= step))
                ),
                f,
            )
        start += len(d["frames"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(start - 1)
    stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(str(path.resolve()))
    for case, (lo, hi) in sample_frames.items():
        with np.load(folder / (case + ".npz")) as d:
            saved = dict(d)
            x = saved["x"]
            skin = d["skin"]
            spacing = d["spacing"]
            for f in range(lo, hi + 1):
                ref = x[f - lo]
                lab = labels(saved, saved["frames"][f - lo])
                main = lab == np.bincount(lab).argmax()
                for section in (False, True):
                    count = 0
                    for name, is_skin in (("Skin", True), ("Pulp", False)):
                        base = "/World/Section" if section else "/World/Closeup"
                        pts = UsdGeom.Points.Get(stage, base + "/" + name)
                        ids = np.asarray(pts.GetIdsAttr().Get(f))
                        pos = np.asarray(pts.GetPointsAttr().Get(f))
                        mask = skin == is_skin
                        if section:
                            mask &= abs(ref[:, 0]) <= spacing * 0.72
                        else:
                            mask &= main
                        assert np.array_equal(ids, np.flatnonzero(mask))
                        np.testing.assert_allclose(
                            pos,
                            ref[ids] @ WORLD.T + (section_offset if section else 0),
                            atol=2.0e-8,
                        )
                        count += len(ids)
                    if not section:
                        found = []
                        for name in pieces:
                            node = UsdGeom.Points.Get(stage, "/World/Closeup/" + name)
                            if node.ComputeVisibility(f) == "invisible":
                                continue
                            ids = np.asarray(node.GetIdsAttr().Get(f))
                            found.extend(ids)
                            assert np.array_equal(
                                ids, np.flatnonzero(lab == lab[ids[0]])
                            )
                            np.testing.assert_allclose(
                                np.asarray(node.GetPointsAttr().Get(f)),
                                ref[ids] @ WORLD.T,
                                atol=2.0e-8,
                            )
                        assert np.array_equal(np.sort(found), np.flatnonzero(~main))
                        assert count + len(found) == len(ref)
    print(
        "Verified both time-sampled views against all recorded material positions",
        sample_frames,
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), "--serial" in sys.argv[3:])
