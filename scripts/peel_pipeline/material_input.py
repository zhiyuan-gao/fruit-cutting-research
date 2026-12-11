"""Construct the Taichi rest grid with the calibrated reference B-splines and contact parameters."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from peeling_env.fruit import DEFAULT_PROFILE, peeling_material
from peeling_env.material_response import time_settings


def stencil(points, dx, bounds=None):
    """Quadratic reference B-splines and their physical-space derivatives."""
    low, high = (points.min(0), points.max(0)) if bounds is None else bounds
    origin = (np.floor(low / dx) - 2) * dx
    u = (points - origin) / dx
    base = np.floor(u - 0.5).astype(int)
    f = u - base
    w = np.stack(
        [0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2], axis=1
    )
    dw = np.stack([f - 1.5, 2 * (1 - f), f - 0.5], axis=1) / dx
    shape = np.floor((high - origin) / dx - 0.5).astype(int) + 3
    nodes, weights, gradients = [], [], []
    for o in np.ndindex(3, 3, 3):
        nodes.append(np.ravel_multi_index((base + o).T, shape))
        basis = [w[:, k, d] for d, k in enumerate(o)]
        weights.append(np.prod(basis, axis=0))
        gradients.append(
            np.column_stack(
                [
                    dw[:, o[d], d] * basis[(d + 1) % 3] * basis[(d + 2) % 3]
                    for d in range(3)
                ]
            )
        )
    coords = origin + np.indices(shape).reshape(3, -1).T * dx
    return np.stack(nodes, 1), np.stack(weights, 1), np.stack(gradients, 1), coords


def prepare_material(
    out,
    fruit,
    spacing_mm,
    step_us,
    pose,
    phase,
    front,
    back,
    depth,
    path_name,
    *,
    geometry_sample,
    prepared_particles,
    fixture,
    support_mm,
):
    root = Path(__file__).resolve().parents[2]
    calibrated = root / "configs/calibration" / fruit / "data"
    material = peeling_material(fruit, DEFAULT_PROFILE)
    spacing = spacing_mm / 1000
    dt = step_us / 1e6
    settings = time_settings(
        material, spacing, dt, grid_spacing_m=0.002108, cfl_factor=0.6
    )
    rest, skin, depths, properties, _ = prepared_particles
    idx, weight, grad, nodes = stencil(rest, settings["grid_m"])
    anchors = fixture(nodes)
    edges = cKDTree(rest).query_pairs(1.25 * spacing, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(edges), bool), edges.T), shape=(len(rest), len(rest))
    )
    if connected_components(graph, directed=False)[0] != 1 or not anchors.any():
        raise ValueError("Disconnected or unsupported initial material")
    base = idx[:, 0]
    ids = np.argsort(base, kind="stable")
    offsets = np.r_[0, np.flatnonzero(np.diff(base[ids])) + 1, len(ids)]
    with np.load(calibrated / "initial.npz") as grid:
        fields = dict(grid)
    if not (
        np.isclose(fields["radius"], spacing / 2)
        and np.isclose(fields["dt"], dt, atol=1e-14)
        and settings["dt_s"] == dt
    ):
        raise ValueError(
            "Particle or material clock differs from this species calibration"
        )
    np.testing.assert_allclose(np.diff(pose[:, 0]), 0.002, atol=1e-10, rtol=0)
    rho, young, nu = properties.T
    prop = np.c_[
        rho * spacing**3, young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
    ]
    np.savez_compressed(
        out / "initial.npz",
        **fields,
        index=idx.astype("i4"),
        weight=weight.astype("f4"),
        gradient=grad.astype("f4"),
        prop=prop.astype("f4"),
        anchor=np.pad(anchors, (0, len(rest) // 2)).astype("i4"),
        index_cells=ids.astype("i4"),
        offsets=offsets.astype("i4"),
        original_nodes=int(idx.max()) + 1,
    )
    with np.load(calibrated / "stroke.npz") as tool:
        np.savez_compressed(
            out / "stroke.npz",
            **dict(tool),
            rest=rest,
            skin=skin,
            edges=edges,
            depths=depths,
            trace=pose,
            phase=phase,
        )
    digest = hashlib.sha256((geometry_sample / "fruit.usdz").read_bytes()).hexdigest()
    cfg = dict(
        fruit=fruit,
        spacing_mm=spacing_mm,
        grid_spacing_mm=2.108,
        dt_s=dt,
        control_s=0.002,
        particles=len(rest),
        skin_points=int(skin.sum()),
        pulp_points=int((~skin).sum()),
        path=path_name,
        working_depth_mm=depth,
        material_profile=DEFAULT_PROFILE,
        rind_mm=material["outer_layer_mm"],
        intervals=len(pose) - 1,
        substeps_per_interval=round(0.002 / dt),
        device="cuda:0",
        backend="Taichi CUDA direct buckets",
        front_extent_m=front,
        back_extent_m=back,
        patch_base_depth_mm=None,
        support_mm=support_mm,
        fruit_usdz_sha256=digest,
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
