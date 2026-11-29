"""Build the held fruit exterior and check the whole blade along a single-stroke demo."""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom

from fixture import clearance_check, outside_mesh
from fruit_setup import sample_dir, stroke_depth
from peeling_env.fruit import DEFAULT_FEED_M_S
from knife_station import register
from trial import ROOT, knife_geometry, mesh_points, patch, trajectory
from whole_path import exterior


def build(
    fruit, folder, out, spacing, base, back, dt, speed, pitch, single_depth_mm=None
):
    xyz, _, _, _, grid = patch(spacing, base, back, fruit)
    x, z, _ = grid
    skin = outside_mesh(
        exterior(fruit),
        x[-1] + spacing / 2,
        z[0] - spacing / 2,
        z[-1] + spacing / 2,
        xyz[:, 1].min() - spacing / 2,
    )
    geometry = dict(vertices=skin.vertices, faces=skin.faces)
    manager = trimesh.collision.CollisionManager()
    manager.add_object("HeldSkin", skin)
    if fruit == "apple":
        stage = Usd.Stage.Open(str(sample_dir(fruit) / "fruit.usdz"))
        stem = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Stem")
        stem_v = mesh_points(stem, UsdGeom.XformCache(), fruit)
        stem_f = np.asarray(stem.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        geometry.update(stem_vertices=stem_v, stem_faces=stem_f)
        manager.add_object("Stem", trimesh.Trimesh(stem_v, stem_f, process=False))
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "held.npz", **geometry)
    (v, f, _), _ = register(knife_geometry(ROOT), -0.060)
    tool = trimesh.Trimesh(v, f, process=False)
    result = {}
    depths = {c: stroke_depth(fruit, c) for c in ("air", "shallow", "middle", "deep")}
    if single_depth_mm is not None:
        depths = {"shallow": single_depth_mm * 0.001}
    for case, depth in depths.items():
        origins, rot, _, phases, _ = trajectory(grid, depth, dt, speed, pitch)
        frames = np.unique(np.r_[np.linspace(0, phases[-1], 401, dtype=int), phases])
        result[case] = clearance_check(manager, tool, origins, rot, frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fruit", choices=["apple", "avocado"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spacing", type=float, default=0.00062)
    parser.add_argument("--base-depth", type=float, default=0.0115)
    parser.add_argument("--back-extent", type=float, default=0.028)
    parser.add_argument("--dt", type=float, default=2e-6)
    parser.add_argument("--speed", type=float, default=DEFAULT_FEED_M_S)
    parser.add_argument("--pitch", type=float, default=18)
    parser.add_argument(
        "--depth-mm", type=float, help="Check one additional single stroke"
    )
    args = parser.parse_args()
    build(
        args.fruit,
        args.folder,
        args.out,
        args.spacing,
        args.base_depth,
        args.back_extent,
        args.dt,
        args.speed,
        args.pitch,
        args.depth_mm,
    )
