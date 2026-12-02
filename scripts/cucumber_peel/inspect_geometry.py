"""Rebuild the nominal centre section and optionally the complete material shell."""

import numpy as np
from pxr import Usd, UsdGeom
from geometry import plan_from_geometry
from prepare import SEED
from peeling_env.fruit import local_points


def inspect(asset, check_shell):
    path, section, bounds = plan_from_geometry(asset, 0.010, 0.00325)
    with np.load(SEED / "plan.npz") as seed:
        np.testing.assert_allclose(
            section, seed["center_section_z_top_bottom_m"], rtol=0, atol=1e-8
        )
    print(
        f"Nominal geometry: {len(path.xyz_m)} samples, {np.ptp(bounds[:, 2]) * 1000:.2f} mm cucumber"
    )
    if not check_shell:
        return
    import open3d as o3d
    import trimesh

    stage = Usd.Stage.Open(str(asset))
    peel = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Peel")
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(peel.GetPrim()))
    vertices = np.asarray(peel.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
    faces = np.asarray(peel.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    (mesh,) = [
        part
        for part in trimesh.Trimesh(vertices, faces).split(only_watertight=False)
        if part.is_volume
    ]
    mesh.vertices = local_points(mesh.vertices, "cucumber") * 1000
    scene = o3d.t.geometry.RaycastingScene(nthreads=6)
    scene.add_triangles(
        o3d.core.Tensor(mesh.vertices.astype("f4")), o3d.core.Tensor(mesh.faces.astype("uint32"))
    )
    pitch = 2.0
    phase = np.array([0.0, 0.173, 0.0])
    axes = [
        np.arange(np.ceil(a / pitch - p), np.floor(b / pitch - p) + 1, dtype=np.int32)
        for a, b, p in zip(*mesh.bounds, phase)
    ]
    cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    xyz = ((cells + phase) * pitch).astype("f4")
    depth = -scene.compute_signed_distance(o3d.core.Tensor(xyz), nthreads=6, nsamples=5).numpy()
    kept = (depth >= 0) & (depth <= 12.0)
    with np.load(SEED / "stroke.npz") as seed:
        np.testing.assert_allclose((cells[kept] + phase) * 0.002, seed["rest"], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(depth[kept] <= 2.48, seed["skin"])
    print(f"Verified {kept.sum():,} centres and rind labels")
