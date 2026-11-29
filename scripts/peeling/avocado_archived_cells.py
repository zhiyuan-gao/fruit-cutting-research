"""Geometric volume audit on a replay that stores positions but not deformation gradients."""

import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np


def audit(file):
    with np.load(file) as a:
        frames, x, edges, broken, dt, spacing, skin = (
            a[k]
            for k in ("frames", "x", "edges", "break_step", "dt", "spacing", "skin")
        )
    rest = x[0].astype(float)
    grid = np.rint((rest - rest.min(0)) / spacing).astype(int)
    dims = grid.max(0) + 1
    ids = np.full(dims, -1, int)
    ids[tuple(grid.T)] = np.arange(len(rest))
    corner = np.asarray(list(product(range(2), repeat=3)))
    cubes = np.stack(
        [
            ids[tuple(slice(i, n + i - 1) for n, i in zip(dims, p))].ravel()
            for p in corner
        ],
        axis=1,
    )
    cubes = cubes[(cubes >= 0).all(1)]
    n = len(rest)
    key = np.sort(edges, axis=1)
    key = key[:, 0] * n + key[:, 1]
    order = np.argsort(key)
    intact_until = np.full(len(cubes), frames[-1] + 1)
    for i in range(8):
        for j in range(i):
            if np.abs(corner[i] - corner[j]).sum() != 1:
                continue
            ends = np.sort(cubes[:, [i, j]], axis=1)
            keys = ends[:, 0] * n + ends[:, 1]
            k = order[np.searchsorted(key[order], keys)]
            if not (key[k] == keys).all():
                raise ValueError("Missing reference bond")
            cut = broken[k]
            intact_until = np.minimum(intact_until, np.where(cut, cut, frames[-1] + 1))

    def volumes(xyz, tetra):
        a, b, c, d = (xyz[cubes[:, i]] for i in tetra)
        return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))

    tets = []
    for axes in permutations(range(3)):
        inds = [0, 1 << (2 - axes[0]), (1 << (2 - axes[0])) + (1 << (2 - axes[1])), 7]
        tets.append((inds, volumes(rest, inds)))
    moments = []
    for i, tick in enumerate(frames):
        pos = x[i].astype(float)
        valid = intact_until > tick
        v = np.stack(
            [np.where(valid, volumes(pos, tet) / vol0, np.inf) for tet, vol0 in tets],
            axis=1,
        )
        j, k = np.unravel_index(v.argmin(), v.shape)
        indices = cubes[j, tets[k][0]]
        moments.append(
            dict(
                t_s=float(tick * dt),
                min_signed_ratio=float(v[j, k]),
                inverted_tets=int((v <= 0).sum()),
                uncut_cubes=int(valid.sum()),
                worst_point_ids=indices.tolist(),
                skin_points=int(skin[indices].sum()),
                rest_center_mm=(rest[indices].mean(0) * 1000).tolist(),
                world_center_mm=(pos[indices].mean(0) * 1000).tolist(),
            )
        )
    count = int(np.count_nonzero(broken))
    return dict(total_cubes=len(cubes), broken_bonds=count, frames=moments)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(audit(a.motion), indent=2, allow_nan=False) + "\n")
