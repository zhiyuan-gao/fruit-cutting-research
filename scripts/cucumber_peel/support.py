"""Rasterize the recorded board and worktops in the material solver's frame."""

from pathlib import Path
import numpy as np
from numba import njit
from pxr import Usd, UsdGeom
from panda import ROOT, WORLD


def clearance(points, surface, radius):
    indices = np.floor(
        (points[:, [0, 2]] - surface["origin_xz_m"]) / surface["pitch_m"] + 0.5
    ).astype(int)
    heights = surface["height_m"]
    inside = ((indices >= 0) & (indices < heights.shape)).all(axis=1)
    y = np.full(len(points), surface["floor_y_m"])
    y[inside] = heights[tuple(indices[inside].T)]
    return points[:, 1] - y - radius


@njit(cache=True)
def rasterize(surface, triangles, origin, pitch):
    for tri in triangles:
        p = tri[:, 0]
        q = tri[:, 2]
        det = (q[1] - q[2]) * (p[0] - p[2]) + (p[2] - p[1]) * (q[0] - q[2])
        if abs(det) < 1e-14:
            continue
        lo = np.maximum(
            0, np.ceil((np.array([p.min(), q.min()]) - origin) / pitch).astype(np.int32)
        )
        hi = np.minimum(
            np.array(surface.shape) - 1,
            np.floor((np.array([p.max(), q.max()]) - origin) / pitch).astype(np.int32),
        )
        for i in range(lo[0], hi[0] + 1):
            x = origin[0] + i * pitch - p[2]
            for j in range(lo[1], hi[1] + 1):
                z = origin[1] + j * pitch - q[2]
                u = ((q[1] - q[2]) * x + (p[2] - p[1]) * z) / det
                v = ((q[2] - q[0]) * x + (p[0] - p[2]) * z) / det
                if u >= -1e-8 and v >= -1e-8 and u + v <= 1.00000001:
                    height = u * tri[0, 1] + v * tri[1, 1] + (1 - u - v) * tri[2, 1]
                    surface[i, j] = max(surface[i, j], height)


def for_case(case):
    local = (case / "stroke.npz").resolve().with_name("kitchen-heights.npz")
    return local if local.exists() else ROOT / "configs/cucumber-peel/kitchen-heights.npz"


def bake(scene, reference, output):
    stage = Usd.Stage.Open(str(scene))
    cache = UsdGeom.XformCache()
    with np.load(reference) as data:
        world_origin = data["origin"]
    tops = []
    cube = UsdGeom.Cube.Get(stage, "/World/RobotStand")
    paths = ["/World/Board", "/World/Island"]
    if cube:
        h = cube.GetSizeAttr().Get() / 2
        corners = np.array([[-h,-h,h], [h,-h,h], [h,h,h], [-h,h,h]])
        mat = np.asarray(cache.GetLocalToWorldTransform(cube.GetPrim()))
        world = corners @ mat[:3, :3] + mat[3, :3]
        points = WORLD.inv().apply(world - world_origin)
        tops.append(points[[[0,1,2], [0,2,3]]])
    else:
        paths.append("/World/Stand")
    for path in paths:
        meshes = [
            prim for prim in Usd.PrimRange(stage.GetPrimAtPath(path)) if prim.IsA(UsdGeom.Mesh)
        ]
        for prim in meshes:
            if path != "/World/Board" and prim.GetName() != "Kitchen_InsularShelf":
                continue
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
            world = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
            points = WORLD.inv().apply(world - world_origin)
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            faces = np.split(indices, np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1])
            triangles = np.array(
                [points[[f[0], f[i], f[i + 1]]] for f in faces for i in range(1, len(f) - 1)]
            )
            top = points[:, 1].max()
            tops.append(triangles[triangles[:, :, 1].min(axis=1) > top - 0.015])
    triangles = np.concatenate(tops)
    pitch = 0.001
    plane = triangles[:, :, [0, 2]].reshape(-1, 2)
    origin = np.floor(plane.min(axis=0) / pitch) * pitch - pitch
    shape = np.ceil((plane.max(axis=0) - origin) / pitch).astype(int) + 2
    floor = -world_origin[2]
    surface = np.full(shape, floor, np.float32)
    rasterize(surface, triangles, origin, pitch)
    np.savez_compressed(
        output,
        height_m=surface,
        origin_xz_m=origin,
        pitch_m=pitch,
        floor_y_m=floor,
        solver_origin_world_m=world_origin,
    )
    print("Baked board, worktops and floor", surface.shape, surface.min(), surface.max())


if __name__ == "__main__":
    import sys

    bake(Path(sys.argv[1]), Path(sys.argv[2]), ROOT / "configs/cucumber-peel/kitchen-heights.npz")
