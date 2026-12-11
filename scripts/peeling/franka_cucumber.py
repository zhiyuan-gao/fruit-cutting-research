"""Display the source cucumber rind, driven only within the sampled MPM patch."""

import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

from peeling_env.fruit import cucumber_tip_points, local_points, sample_dir, tissue_colors
from franka_cut_surface import CutSurface


class CucumberAsset:
    def __init__(self, rotation, origin, *, tip_section=False, fruit="cucumber", asset_path=None, source_translation=None, outer_centers=None):
        self.fruit = fruit
        self.path = sample_dir(fruit) / "fruit.usdz" if asset_path is None else Path(asset_path)
        source = Usd.Stage.Open(str(self.path))
        mesh = UsdGeom.Mesh.Get(source, "/World/CulinaryCut/Fruit/Peel")
        def material_points(mesh):
            transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
            points = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
            local = (local_points(points, fruit) if source_translation is None
                     else rotation.inv().apply(points + source_translation - origin))
            return cucumber_tip_points(local) if tip_section else local

        self.local = material_points(mesh)
        self.pulp = None
        if fruit == "cucumber":
            pulp = UsdGeom.Mesh.Get(source, "/World/CulinaryCut/Fruit/Pulp")
            if pulp:
                color = UsdGeom.PrimvarsAPI(pulp).GetPrimvar("tissueColor")
                if color and color.GetInterpolation() == "vertex" and color.HasValue():
                    rgb = np.asarray(color.ComputeFlattened())
                    material = material_points(pulp)
                    if rgb.shape == material.shape:
                        self.pulp = cKDTree(material), rgb
        self.rotation = rotation
        self.origin = origin
        self.world = rotation.apply(self.local) + origin
        self.faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        self.uv = np.asarray(
            UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").ComputeFlattened()
        ).reshape(-1, 3, 2)
        if outer_centers is not None:
            centers = self.local[self.faces].mean(axis=1)
            mask = cKDTree(outer_centers).query(centers)[0] < 1e-6
            if int(mask.sum()) != len(outer_centers):
                raise ValueError("Exterior render faces disagree with the physical source mesh")
            self.faces = self.faces[mask]
            self.uv = self.uv[mask]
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
        if self.surface is not None and getattr(asset, "pulp", None) is not None:
            self._bind_flesh(stage, root)
        self.interior.CreateVisibilityAttr("invisible")
        self.mesh.CreateHoleIndicesAttr(Vt.IntArray())

    def _bind_flesh(self, stage, root):
        mat = UsdShade.Material.Define(stage, root + "/FleshMaterial")
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.35)
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Color"))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(self.interior.GetPrim()).Bind(mat)
        if len(self.surface.ticks):
            # A dual cell has eight potential owners after cracks form. All eight
            # inherit its stationary material colour, even when the fruit rotates.
            tree, rgb = self.asset.pulp
            distance, indices = tree.query(self.surface.centers, k=4)
            w = 1 / np.maximum(distance, 1e-8)**2
            color = (rgb[indices] * w[..., None]).sum(axis=1) / w.sum(axis=1)[:, None]
            values = np.repeat(color, 8, axis=0).astype("f")
            self.interior.GetDisplayColorPrimvar().SetInterpolation("vertex")
            self.interior.GetDisplayColorAttr().Set(Vt.Vec3fArray.FromNumpy(values))

    def bind_flesh_image(self, stage, path):
        """Map a longitudinal photograph of shallow flesh onto the recorded cut."""
        if self.surface is None or getattr(self.asset, "pulp", None) is None:
            raise ValueError("A cucumber flesh image requires a cut mesh and the source pulp material")
        path = Path(path).resolve(strict=True)
        if not len(self.surface.ticks):
            return
        # Local Z runs along the cucumber. Fold the circumference at its sides
        # so faces can interpolate UVs continuously even across the back seam.
        xy = self.asset.local[:, :2]
        center = (xy.min(axis=0) + xy.max(axis=0)) / 2
        radius = np.ptp(xy, axis=0).mean() / 2
        cells = self.surface.centers
        radial = cells[:, :2] - center
        arc = radius * np.arctan2(abs(radial[:, 1]), radial[:, 0])
        uv = np.column_stack((cells[:, 2] / 0.050, arc / 0.033))
        st = UsdGeom.PrimvarsAPI(self.interior).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        st.Set(Vt.Vec2fArray.FromNumpy(np.repeat(uv, 8, axis=0).astype("f")))

        material, _ = UsdShade.MaterialBindingAPI(self.interior).ComputeBoundMaterial()
        surface = UsdShade.Shader.Get(stage, material.GetPath().AppendChild("Surface"))
        coords = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Coordinates"))
        coords.CreateIdAttr("UsdPrimvarReader_float2")
        coords.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Image"))
        tex.CreateIdAttr("UsdUVTexture")
        layer = stage.GetRootLayer()
        ref = str(path) if layer.anonymous else os.path.relpath(path, Path(layer.realPath).parent)
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(ref))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        # Keep the source fruit's average tissue colour under the scene lights.
        # Use the whole fruit so this offset stays identical after each stroke.
        with Image.open(path) as tile:
            sample = np.asarray(tile.convert("RGB").resize((128, 128), Image.Resampling.BOX)) / 255
        linear = np.where(sample <= 0.04045, sample / 12.92, ((sample + 0.055) / 1.055) ** 2.4)
        offset = self.asset.pulp[1].mean(axis=0) - linear.mean(axis=(0, 1))
        tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((*map(float, offset), 0.0))
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("mirror")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            coords.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        surface.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))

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
            # Retire triangles that straddle a crack. Filling their footprint
            # with green rind can cover the opening behind a lifted peel.
            # RTX can ignore holeIndices, so collapse their indices in place.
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
