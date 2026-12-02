"""Display the source cucumber rind, driven only within the sampled MPM patch."""

import os
from pathlib import Path

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

from peeling_env.fruit import cucumber_tip_points, local_points, sample_dir, tissue_colors
from franka_cut_surface import CutSurface


class CucumberAsset:
    def __init__(self, rotation, origin, *, tip_section=False, fruit="cucumber", asset_path=None):
        self.fruit = fruit
        self.path = sample_dir(fruit) / "fruit.usdz" if asset_path is None else Path(asset_path)
        source = Usd.Stage.Open(str(self.path))
        mesh = UsdGeom.Mesh.Get(source, "/World/CulinaryCut/Fruit/Peel")
        transform = np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
        )
        points = (
            np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3]
            + transform[3, :3]
        )
        self.local = local_points(points, fruit)
        if tip_section:
            self.local = cucumber_tip_points(self.local)
        self.rotation = rotation
        self.origin = origin
        self.world = rotation.apply(self.local) + origin
        self.faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.uv = np.asarray(
            UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").ComputeFlattened()
        ).reshape(-1, 3, 2)
        self.board_height = float(self.world[:, 2].min())


class CucumberView:
    def __init__(self, stage, asset, rest, skin, topology=None):
        self.asset = asset
        self.rest = np.asarray(rest, dtype=float)
        self.skin = np.asarray(skin, dtype=bool)
        # The solver's rest lattice is uniformly spaced along local Z.
        spacing = float(np.median(np.diff(np.unique(self.rest[:, 2]))))
        particles = cKDTree(self.rest)
        dist, _ = particles.query(asset.local)
        influence = np.clip(2.5 - dist / spacing, 0, 1)
        active = (influence[asset.faces] > 0).any(axis=1)

        root = "/World/" + asset.fruit.capitalize()
        UsdGeom.Xform.Define(stage, root)
        material = UsdShade.Material.Define(stage, root + "/PeelMaterial")
        layer = stage.GetRootLayer()
        ref = (
            str(asset.path)
            if layer.anonymous
            else os.path.relpath(asset.path, Path(layer.realPath).parent)
        )
        material.GetPrim().GetReferences().AddReference(
            ref, "/World/CulinaryCut/Fruit/Looks/Peel"
        )
        for name, selected in [("HeldSkin", ~active), ("ActiveSkin", active)]:
            ids, faces = np.unique(asset.faces[selected], return_inverse=True)
            faces = faces.reshape(-1, 3)
            mesh = UsdGeom.Mesh.Define(stage, root + "/" + name)
            mesh.CreateSubdivisionSchemeAttr("none")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(asset.world[ids].astype("f")))
            mesh.CreateFaceVertexCountsAttr(
                Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype="i"))
            )
            mesh.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(faces.ravel().astype("i"))
            )
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            )
            st.Set(
                Vt.Vec2fArray.FromNumpy(asset.uv[selected].reshape(-1, 2).astype("f"))
            )
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            if name == "ActiveSkin":
                self.mesh = mesh
                self.ids = ids
                self.faces = faces
                self.influence = influence[ids, None]
                d, self.neighbors = particles.query(asset.local[ids], k=8)
                self.weights = 1 / np.maximum(d, 0.05 * spacing) ** 2
        self.surface = None
        if topology is not None:
            self.surface = CutSurface(self.rest, topology["edges"], topology["break_tick"], spacing)
            anchors = self.neighbors[:, 0]
            anchor_pairs = np.stack(np.broadcast_arrays(anchors[:, None], self.neighbors), axis=-1)
            self.weight_until = self.surface.lifetimes(anchor_pairs)
            ids = anchors[self.faces]
            seams = self.surface.lifetimes(
                np.stack((ids, np.roll(ids, 1, axis=1)), axis=-1), outer_surface=True
            )
            self.face_until = seams.min(axis=1)
            self.interior = UsdGeom.Mesh.Define(stage, root + "/CutFlesh")
            self.interior.CreateSubdivisionSchemeAttr("none")
            self.interior.CreateDoubleSidedAttr(True)
            self.interior.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        else:
            self.interior = UsdGeom.Points.Define(stage, root + "/CutFlesh")
            self.interior.CreateWidthsAttr([spacing])
            self.interior.SetWidthsInterpolation("constant")
        flesh = (0.72, 0.82, 0.43)
        if asset.fruit != "cucumber":
            srgb = tissue_colors(asset.fruit)[1].astype(float) / 255
            flesh = tuple(np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4))
        self.interior.CreateDisplayColorAttr([flesh])
        self.interior.CreateVisibilityAttr("invisible")
        self.mesh.CreateHoleIndicesAttr(Vt.IntArray())

    def update(self, points, pieces, cut_started, time=Usd.TimeCode.Default(), *, tick=None):
        # Only blend motions of neighbors on the same physical piece as the closest point.
        labels = pieces[self.neighbors]
        weights = self.weights * (labels == labels[:, :1])
        if self.surface is not None:
            weights *= self.weight_until > tick
        displacement = (points - self.rest)[self.neighbors]
        local = self.asset.local[self.ids] + self.influence * (
            np.einsum("ij,ijk->ik", weights, displacement)
            / weights.sum(axis=1, keepdims=True)
        )
        world = self.asset.rotation.apply(local) + self.asset.origin
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(world.astype("f")), time)
        face_labels = labels[self.faces, 0]
        crossed = np.ptp(face_labels, axis=1) != 0
        if self.surface is not None:
            crossed |= self.face_until <= tick
            # Preserve face-varying UV indexing while removing cut triangles
            # explicitly. RTX backends can ignore holeIndices on polygon meshes.
            faces = self.faces.copy()
            faces[crossed] = faces[crossed, :1]
            self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel().astype("i")), time)
            vertices, cuts = self.surface.geometry(points, tick)
            world = self.asset.rotation.apply(vertices) + self.asset.origin
            self.interior.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(world.astype("f")), time)
            self.interior.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(cuts), 4, dtype="i")), time)
            self.interior.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(cuts.ravel()), time)
            # Average area normals only on the same crack lip. This retains the
            # measured geometry without flat-shading each material lattice face.
            quads = world[cuts]
            area = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
            normals = np.zeros_like(world)
            np.add.at(normals, cuts, area[:, None])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
            self.interior.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype("f")), time)
            self.interior.GetVisibilityAttr().Set("inherited" if len(cuts) else "invisible", time)
            return
        holes = np.flatnonzero(crossed).astype("i")
        self.mesh.GetHoleIndicesAttr().Set(Vt.IntArray.FromNumpy(holes), time)
        if cut_started:
            flesh = self.asset.rotation.apply(points[~self.skin]) + self.asset.origin
            self.interior.GetPointsAttr().Set(
                Vt.Vec3fArray.FromNumpy(flesh.astype("f")), time
            )
        self.interior.GetVisibilityAttr().Set(
            "inherited" if cut_started else "invisible", time
        )
