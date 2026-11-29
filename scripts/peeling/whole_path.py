"""Fit full-length knife paths to the actual held cucumber and check the registered tool."""

import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp
import trimesh
from trial import ROOT, knife_geometry, mesh_points
from fruit_setup import sample_dir
from knife_station import register


def exterior(fruit="cucumber"):
    s = Usd.Stage.Open(str(sample_dir(fruit) / "fruit.usdz"))
    g = UsdGeom.Mesh.Get(s, "/World/CulinaryCut/Fruit/Peel")
    v = mesh_points(g, UsdGeom.XformCache(), fruit)
    skin = trimesh.Trimesh(
        v, np.asarray(g.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), process=True
    )
    # The USD rind has an outer boundary and a negatively wound inner interface.
    # Only the closed outer component bounds the held fruit.
    outer = [part for part in skin.split(only_watertight=False) if part.is_volume]
    if len(outer) != 1:
        raise ValueError("Expected a single outward-wound fruit exterior")
    return outer[0]


def surface_height(fruit, x, z):
    x, z = np.broadcast_arrays(x, z)
    shape = x.shape
    origins = np.c_[x.ravel(), np.full(x.size, 0.10), z.ravel()]
    pos, rays, _ = fruit.ray.intersects_location(
        origins, np.tile([0, -1.0, 0], (len(origins), 1)), multiple_hits=False
    )
    h = np.full(x.size, np.nan)
    h[rays] = pos[:, 1]
    return h.reshape(shape)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def waypoints(fruit, offset, length=0.21, middle=0.0, depth=0.0015, clearance=0.003):
    z = np.linspace(middle + length / 2, middle - length / 2, 20)
    lateral = np.linspace(-0.040, 0.040, 101)
    roof = surface_height(fruit, lateral[None, :], z[:, None])
    crest = gaussian_filter1d(lateral[np.nanargmax(roof, axis=1)], 2, mode="nearest")
    x = crest + offset
    h = surface_height(fruit, x, z)
    delta = 0.001
    sx = (surface_height(fruit, x + delta, z) - surface_height(fruit, x - delta, z)) / (
        2 * delta
    )
    sz = (surface_height(fruit, x, z + delta) - surface_height(fruit, x, z - delta)) / (
        2 * delta
    )
    n = unit(np.c_[-sx, np.ones(20), -sz])
    path = np.c_[x, h, z]
    back = unit(-np.gradient(path, axis=0))
    right = unit(np.cross(n, back))
    back = unit(np.cross(right, n))
    pitch = np.deg2rad(7)
    spine = back * np.cos(pitch) + n * np.sin(pitch)
    rot = Rotation.from_matrix(
        np.stack([right, np.cross(spine, right), spine], axis=-1)
    )
    u = np.linspace(0, 1, 20)
    ramp = np.clip(np.minimum(u, 1 - u) / 0.18, 0, 1)
    ramp = ramp**2 * (3 - 2 * ramp)
    return path + (clearance * (1 - ramp) - depth * ramp)[:, None] * n, rot


def check(fruit, verts, faces, origins, rot, offset):
    manager = trimesh.collision.CollisionManager()
    manager.add_object("Cucumber", fruit)
    tool = trimesh.Trimesh(verts, faces, process=False)
    # The registered grip begins at native X=70 mm, 30 mm beyond the registered edge origin.
    triangles = []
    for poly in tool.triangles:
        clipped = []
        for a, b in zip(poly, np.roll(poly, 1, axis=0)):
            if a[0] >= 0.030:
                clipped.append(a)
            if (a[0] >= 0.030) != (b[0] >= 0.030):
                clipped.append(a + (b - a) * (0.030 - a[0]) / (b[0] - a[0]))
        for i in range(1, len(clipped) - 1):
            triangles.append([clipped[0], clipped[i], clipped[i + 1]])
    vertices = np.array(triangles).reshape(-1, 3)
    grip = trimesh.Trimesh(
        vertices, np.arange(len(vertices)).reshape(-1, 3), process=False
    )
    u = np.linspace(0, 1, len(origins))
    sample = np.linspace(0, 1, 201)
    path = PchipInterpolator(u, origins, axis=0)(sample)
    rotations = Slerp(u, rot)(sample)
    station = np.zeros(3) if offset == 0 else register((verts, faces, None), -offset)[1]
    minimum = float("inf")
    collisions = 0
    for xyz, r in zip(path, rotations):
        transform = np.eye(4)
        transform[:3, :3] = r.as_matrix()
        transform[:3, 3] = xyz - r.apply(station)
        if manager.in_collision_single(grip, transform=transform):
            collisions += 1
        minimum = min(minimum, manager.min_distance_single(grip, transform=transform))
    return dict(
        samples=len(sample),
        grip_collision_samples=collisions,
        min_grip_clearance_mm=float(minimum * 1000),
    )


def run(out):
    fruit = exterior()
    verts, faces, edge = knife_geometry(ROOT)
    results = {}
    for x in [0.0, 0.009, -0.009]:
        path, rot = waypoints(fruit, x)
        results[f"{x * 1000:g}mm"] = dict(
            original=check(fruit, verts, faces, path, rot, 0.0),
            guard_offset_60mm=check(fruit, verts, faces, path, rot, 0.060),
            tip_waypoints_solver_m=path.tolist(),
            quaternions_xyzw=rot.as_quat().tolist(),
        )
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
