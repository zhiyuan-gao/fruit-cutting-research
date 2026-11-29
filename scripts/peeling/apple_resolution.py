"""Run one resolution of the paired, bottom-fixed apple peeling coupon (SI units)."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import warp as wp

from peeling_env.fruit import (
    DEFAULT_FEED_M_S,
    DEFAULT_PROFILE,
    peeling_material,
    stroke_depth,
)
from peeling_env.material_response import time_settings
from peeling_env.physics import (
    PieceGrid,
    make_cut,
    resolve_blade_friction,
    surface,
    trajectory,
)


def coupon(spacing, material):
    # Both samplings interpolate the same USD surface, independent of the MPM grid.
    x, z, h, _ = surface(0.0001, 0.028, "apple")
    bounds = ((-0.0012, 0.0012), (-0.0052, 0.0010), (0.0056, 0.0116))
    axes = [
        lo + (np.arange(round((hi - lo) / spacing)) + 0.5) * spacing
        for lo, hi in bounds
    ]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    xz = xyz[:, [0, 2]]
    height = RegularGridInterpolator((x, z), h)(xz)
    hx, hz = [RegularGridInterpolator((x, z), g)(xz) for g in np.gradient(h, x, z)]
    depth = (height - xyz[:, 1]) / np.sqrt(1 + hx**2 + hz**2)
    assert np.isfinite(depth).all()
    xyz = xyz[depth >= 0]
    skin = depth[depth >= 0] <= material["outer_layer_mm"] * 0.001
    # Require both continuous projected coverage and a connected skin-only graph.
    columns = np.unique(xyz[skin][:, [0, 2]], axis=0)
    if len(columns) != len(axes[0]) * len(axes[2]):
        raise ValueError("Skin does not cover the coupon")
    a, b = cKDTree(xyz[skin]).query_pairs(1.25 * spacing, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(skin.sum(), skin.sum()))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Skin is disconnected before cutting")
    table = np.array(
        [
            [
                material[t]["density_kg_m3"],
                material[t]["E_MPa"] * 1e6,
                material[t]["nu"],
            ]
            for t in ("Pulp", "Peel")
        ]
    )
    return xyz, skin, table[skin.astype(int)], (x, z, h)


def run(spacing_mm, folder):
    start_wall = perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "run.json").exists():
        raise FileExistsError(f"A completed run is already stored in {folder}")
    spacing = spacing_mm * 0.001
    material = peeling_material("apple", DEFAULT_PROFILE)
    numerics = time_settings(material, spacing, 0.2e-6)
    dt = numerics["dt_s"]
    if dt != 0.2e-6:
        raise ValueError("Both resolutions require the same stable timestep")
    xyz, skin, props, grid = coupon(spacing, material)
    origins, rotations, actions, phases, waypoints = trajectory(
        grid,
        stroke_depth("apple", "shallow"),
        dt,
        DEFAULT_FEED_M_S,
        18,
        stroke_z=(0.0112, 0.0048),
        lift_m=0.004,
        dwell_s=0.012,
    )
    dx = numerics["grid_m"]
    fixed_y = np.floor((xyz[:, 1].min() + 0.5 * dx) / dx) * dx
    np.testing.assert_allclose(fixed_y, -0.0051, atol=1.0e-12)
    wp.init()
    model, graph, broken, tool = make_cut(
        "apple",
        xyz,
        props,
        grid,
        spacing,
        dt,
        actions,
        origins,
        rotations,
        numerics=numerics,
        blade_friction=resolve_blade_friction(material),
    )
    pieces = PieceGrid(model, graph, broken)
    poll = numerics["topology_poll_ticks"]
    frames = np.unique(np.r_[0, np.arange(2 * poll, phases[-1], 2 * poll), phases])
    polls = np.r_[np.arange(poll, phases[0], poll), phases[0]]
    stops = np.union1d(frames, polls)
    lookup = {int(k): i for i, k in enumerate(frames)}
    snapshots = [
        np.lib.format.open_memmap(
            folder / name, mode="w+", dtype="f4", shape=(len(frames), len(xyz), 3)
        )
        for name in ("positions.npy", "velocities.npy")
    ]
    snapshots[0][0] = model.p.x.numpy()
    snapshots[1][0] = model.p.v.numpy()
    with wp.ScopedCapture(device=model.device) as cap:
        for _ in range(8):
            model.substep()
    print(
        f"{spacing_mm:.2f} mm, {len(xyz)} material points, {phases[-1]} substeps",
        flush=True,
    )
    tick = 0
    failure = None
    recorded = 1
    phase_wall = {}
    phase_names = dict(zip(phases, ("forward", "withdrawal", "observation")))
    integration_start = perf_counter()
    for stop in stops[1:]:
        start = tick
        for _ in range((stop - start) // 8):
            wp.capture_launch(cap.graph)
            tick += 8
        while tick < stop:
            model.substep()
            tick += 1
        js = model.log.min_j[start:tick].numpy()
        invalid = np.flatnonzero(~np.isfinite(js) | (js <= 0))
        if len(invalid):
            failure = dict(
                reason="invalid local volume",
                first_bad_tick=int(start + invalid[0] + 1),
            )
            break
        if model.history.h.max_count.numpy()[0] > model.history.h.partner.shape[2]:
            failure = dict(reason="pair contact buffer overflow", detected_tick=tick)
            break
        if tick <= phases[0]:
            pieces.refresh(tick)
        if tick in phase_names:
            wp.synchronize_device(model.device)
            phase_wall[phase_names[tick]] = perf_counter() - integration_start
        if tick in lookup:
            pos, vel = model.p.x.numpy(), model.p.v.numpy()
            if not np.isfinite(pos).all() or not np.isfinite(vel).all():
                failure = dict(reason="nonfinite snapshot", detected_tick=tick)
                break
            i = lookup[tick]
            snapshots[0][i], snapshots[1][i] = pos, vel
            recorded = i + 1
            if i % 25 == 0:
                print(
                    f"t={tick * dt * 1000:.3f} ms, broken={np.count_nonzero(broken.numpy())}",
                    flush=True,
                )
    for snapshot in snapshots:
        snapshot.flush()
    ticks = frames[:recorded]
    np.savez(
        folder / "motion.npz",
        frames=ticks,
        dt=dt,
        phases=phases,
        origins=origins[ticks],
        rot=rotations[ticks],
        rest=xyz,
        skin=skin,
        mass=spacing**3 * props[:, 0],
        spacing=spacing,
        edges=graph.edges,
        break_step=broken.numpy(),
        verts=tool[0],
        faces=tool[1],
        waypoints=waypoints,
    )
    logs = {
        key: getattr(model.log, key)[:tick].numpy()
        for key in ("force_impulse", "tool_work", "min_j", "crossings", "inside")
    }
    if (
        not np.isfinite(logs["force_impulse"]).all()
        or not np.isfinite(logs["tool_work"]).all()
    ):
        failure = failure or dict(reason="nonfinite force or work", detected_tick=tick)
    np.savez_compressed(folder / "trace.npz", **logs)
    result = dict(
        spacing_mm=spacing_mm,
        particles=len(xyz),
        skin_points=int(skin.sum()),
        numerics=numerics,
        material=material,
        feed_mm_s=50,
        pitch_deg=18,
        depth_mm=1.6,
        fixed_nodes_through_y_mm=fixed_y * 1000,
        executed_steps=tick,
        duration_s=float(tick * dt),
        cumulative_integration_wall_s=phase_wall,
        run_wall_s=perf_counter() - start_wall,
        failure=failure,
    )
    (folder / "run.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"completed {spacing_mm} mm, t={tick * dt:.6f} s, failure={failure}", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spacing_mm", type=float, choices=(0.2, 0.1))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.spacing_mm, args.folder)
