"""Fit the visual sleeve liners to the closed hand meshes in the D435 tool asset."""
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Vt
import trimesh

ASSET = Path(__file__).resolve().parents[2] / "demo/cucumber-peel/sleeve/panda-horizontal-blade-d435.usdc"
ROOT = "/PandaSleeve"


def hand_surface(stage, name):
    models = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{ROOT}/ClosedHand/{name}")):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            verts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            model = trimesh.Trimesh(verts, faces)
            model.apply_transform(np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T)
            model.apply_scale(1000)
            models.append(model)
    return trimesh.util.concatenate(models)


def liner(surface, axis, sign, limits, outer_mm, backing_mm):
    # Work in hand-frame mm. Crop the outward-facing CAD facets to a rectangular
    # footprint, then close the back exactly on the flat inner face of the sleeve.
    directions = np.eye(3)
    uv = [i for i in range(3) if i != axis]
    outward = directions[axis] * sign
    use = (surface.face_normals @ outward > .4) & (
        (surface.triangles @ outward).max(axis=1) > outer_mm
    )
    patch = surface.submesh([use], append=True)
    for i, (low, high) in zip(uv, limits):
        d = directions[i]
        for origin, normal in ((d * low, d), (d * high, -d)):
            v, f, _ = trimesh.intersections.slice_faces_plane(patch.vertices, patch.faces, normal, origin)
            patch = trimesh.Trimesh(v, f)
    patch.merge_vertices()
    patch.update_faces(patch.nondegenerate_faces())
    patch.remove_unreferenced_vertices()
    area = np.sum(patch.area_faces * (patch.face_normals @ outward))
    np.testing.assert_allclose(area, np.prod(np.diff(limits, axis=1)), atol=1e-5, rtol=0)
    if not (patch.vertices @ outward < sign * backing_mm).all():
        raise ValueError("Contact surface reaches beyond the sleeve wall")

    front = patch.vertices
    back = front.copy()
    back[:, axis] = backing_mm
    faces = patch.faces
    n = len(front)
    # The front of the liner faces into the hand; the original skin faced out.
    edges = patch.edges[trimesh.grouping.group_rows(patch.edges_sorted, require_count=1)]
    a, b = edges.T
    sides = np.vstack([np.column_stack([a, b, b+n]), np.column_stack([a, b+n, a+n])])
    result = trimesh.Trimesh(np.vstack([front, back]), np.vstack([faces[:, ::-1], faces+n, sides]))
    if result.body_count != 1 or not result.is_volume:
        raise ValueError("Liner must be one closed solid")
    return result


def add_liners(stage):
    group = UsdGeom.Xform.Define(stage, f"{ROOT}/Sleeve/ContactLiners")
    material = UsdShade.Material.Get(stage, f"{ROOT}/Looks/GraphiteAlloy")
    specs = [
        ("PalmNear", "Palm", 0, 1, [(-26, 26), (55.5, 62)], 16, 24.4),
        ("PalmFar", "Palm", 0, -1, [(-26, 26), (55.5, 62)], 16, -24.4),
        ("LeftTip", "LeftFinger", 2, 1, [(-4, 4), (1.8, 8.5)], 112, 113.75),
        ("RightTip", "RightFinger", 2, 1, [(-4, 4), (-8.5, -1.8)], 112, 113.75),
    ]
    for name, hand, axis, sign, bounds, outer, backing in specs:
        model = liner(hand_surface(stage, hand), axis, sign, bounds, outer, backing)
        mesh = UsdGeom.Mesh.Define(stage, group.GetPath().AppendChild(name))
        positions = Vt.Vec3fArray.FromNumpy((model.vertices / 1000).astype("f4"))
        mesh.CreatePointsAttr(positions)
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(positions))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(model.faces.ravel().astype("i4")))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(model.faces), 3, "i4")))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDisplayColorAttr([(0.095, 0.12, 0.14)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


if __name__ == "__main__":
    stage = Usd.Stage.Open(str(ASSET))
    add_liners(stage)
    stage.GetRootLayer().Save()
