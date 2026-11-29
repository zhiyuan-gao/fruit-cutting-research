"""Run the cucumber MLS-MPM settings with the episode-2 peeling geometry."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
import taichi as ti
import trimesh
import yaml

from peeling_env.fruit import DEFAULT_FEED_M_S, ROOT, stroke_depth
from peeling_env.physics import patch, surface, trajectory, knife_geometry
from adapter import TO_WORLD
from blade_geometry import mesh_lower_edge
from rigid_knife import RigidKnifeCollider
from mpmcore import sim as core
from episode_budget import clock, run_in_budget


@ti.data_oriented
class Fixture:
    def __init__(self, sim, bottom):
        self.sim = sim
        self.bottom = bottom
        self.hits = ti.field(ti.i32, shape=())

    @ti.kernel
    def anchor(self):
        # Fixed bottom, as in the peeling fixture, on the native spatial grid.
        for node in ti.grouped(self.sim.grid_m):
            if self.sim.grid_to_world(node)[1] <= self.bottom:
                self.sim.grid_v[node] = ti.Vector.zero(ti.f32, 3)

    @ti.kernel
    def clear_contact(self):
        self.sim.knife.contact_accum_f[None] = 0
        self.sim.knife_mesh_collision_detected[None] = 0

    @ti.kernel
    def count_contact(self):
        if self.sim.knife_mesh_collision_detected[None] > 0:
            self.hits[None] += 1


@ti.data_oriented
class KnifeImpulseTrace:
    """Read the upstream grid reaction on the whole knife in the local coupon frame."""

    def __init__(self, sim, steps):
        self.sim = sim
        self.impulse = ti.Vector.field(3, ti.f32, shape=steps)

    @ti.kernel
    def record_and_clear(self, step: ti.i32):
        # Upstream accumulates the impulse on the material. Report its reaction on the knife.
        self.impulse[step] = -self.sim.knife_impulse_g[None]
        self.sim.knife_impulse_g[None] = ti.Vector.zero(ti.f32, 3)


def geometric_components(positions, spacing):
    """Count separated clusters using the same initial neighbour radius as the TL patch."""
    radius = 1.25 * spacing
    edges = cKDTree(positions[0]).query_pairs(radius, output_type="ndarray")
    counts = []
    n = len(positions[0])
    for points in positions:
        lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
        a, b = edges[lengths <= radius].T
        graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(n, n))
        counts.append(connected_components(graph, directed=False, return_labels=False))
    return dict(
        reference_radius_mm=radius * 1000,
        max_sampled_components=max(counts),
        final_components=counts[-1],
    )


def free_strip(sim, fixture, spacing):
    """Give a free 9 x 3 layer a uniform upward velocity, far from all obstacles."""
    x, z = np.meshgrid(np.arange(-4, 5), np.arange(-1, 2))
    strip = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel())) * spacing
    strip[:, 1] += 0.25
    n = len(strip)
    sim.pcount[None] = n
    p = sim.particles
    # Reuse the first n slots, assigning an undeformed state and the configured density.
    for i in range(n):
        p.x[i] = strip[i]
        p.v[i] = [0.0, 2.51, 0.0]
        p.F[i] = np.eye(3)
        p.C[i] = np.zeros((3, 3))
        p.alpha[i] = p.D[i] = 0.0
    fixture.hits[None] = 0
    heights = [float(p.x.to_numpy()[:n, 1].mean(dtype=float))]
    for i in range(1, 201):
        fixture.clear_contact()
        sim.p2g()
        sim.g2p()
        fixture.count_contact()
        heights.append(float(p.x.to_numpy()[:n, 1].mean(dtype=float)))
        if i == 10:
            speed = float(p.v.to_numpy()[:n, 1].mean(dtype=float))
    assert fixture.hits[None] == 0
    return dict(
        points=n,
        launch_vy_m_s=2.51,
        elapsed_ms=200 * sim.dt * 1000,
        vy_after_10_steps_m_s=speed,
        max_rise_mm=(max(heights) - heights[0]) * 1000,
        rise_at_1ms_mm=(heights[-1] - heights[0]) * 1000,
    )


def run(
    out,
    feed_m_s=DEFAULT_FEED_M_S,
    nominal=False,
    depth_mm=None,
    *,
    subdivide=False,
    forward_prefix_ms=None,
):
    upstream = ROOT / "third_party/EEF-Cutting-Simulation"
    cfg = yaml.safe_load((upstream / "configs/cucumber.yaml").read_text())
    mat = cfg["cutting_mesh"]
    spacing = mat["particle_spacing"]
    xyz, skin, _, _, _ = patch(spacing, 0.0115, fruit="cucumber")
    fixture_bottom = xyz[:, 1].min()
    if subdivide:
        # Keep the same occupied material volume and fixture, including boundary cells.
        offsets = (np.array(list(np.ndindex(2, 2, 2))) - 0.5) * (spacing / 2)
        xyz = (xyz[:, None, :] + offsets).reshape(-1, 3)
        skin = np.repeat(skin, 8)
        spacing /= 2
    # Use the same surface interpolation and physical commands as the fine-grid runs.
    x, z, top, _ = surface(0.00062, 0.020)

    nearest = distance_transform_edt(
        ~np.isfinite(top), return_distances=False, return_indices=True
    )
    top = top[tuple(nearest)]
    if nominal:
        options = dict(lane_mm=0, height_offset_mm=0, pitch_offset_deg=0)
    else:
        options = json.loads(
            (
                ROOT / "records/peeling-env/episodes-v1/cucumber/2/result.json"
            ).read_text()
        )["reset"]
    dt = float(cfg["world"]["dt"])
    depth = (
        stroke_depth("cucumber", "shallow") if depth_mm is None else depth_mm * 0.001
    )
    origins, quats, _, phases, _ = trajectory(
        (x, z, top),
        depth,
        dt,
        feed_m_s,
        7,
        options["lane_mm"] * 0.001,
    )
    origins[:, 1] += options["height_offset_mm"] * 0.001
    rotations = Rotation.from_quat(quats) * Rotation.from_euler(
        "x", -options["pitch_offset_deg"], degrees=True
    )
    # Put the crop away from the native simulation domain walls.
    offset = np.array([0.0, 0.125, 0.0])
    xyz += offset
    origins += offset
    with np.load(ROOT / ".cache/tools/knife.npz") as data:
        pack = dict(data)
    mesh = trimesh.load(upstream / cfg["knife"]["mesh_path"], force="mesh")
    mesh.apply_transform(pack["T_asset_to_world"])
    edge, valid = mesh_lower_edge(mesh, np.array([0.040]), 0.070)
    assert valid.all()
    ref_verts, _, _ = knife_geometry(ROOT)
    np.testing.assert_allclose(
        (mesh.vertices - edge[0]) @ TO_WORLD.T, ref_verts, atol=1e-7
    )
    attitudes = rotations.as_matrix() @ TO_WORLD
    translations = origins - attitudes @ edge[0]
    velocities = np.diff(translations, axis=0) / dt
    if forward_prefix_ms is not None:
        end = round(forward_prefix_ms * 0.001 / dt)
        if not 1 <= end <= phases[0]:
            raise ValueError("Forward prefix must fit within the forward stroke")
        velocities = velocities[:end]
    spins = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt

    core.KnifeCollider = RigidKnifeCollider
    cfg["knife"]["mesh_path"] = str(upstream / cfg["knife"]["mesh_path"])
    cfg["cutting_mesh_pack"] = dict(
        voxel_size=mat["particle_spacing"], T_asset_to_world=np.eye(4)
    )
    cfg["output"]["export"]["enabled"] = cfg["output"]["logging"]["enabled"] = False
    sim = core.MPMCuttingSim(cfg, None, pack, None, viewer=False)
    assert np.isclose(sim.dt, dt, rtol=1e-7, atol=0.0)
    sim.has_board[None] = 0
    # Culling box covers the tool over the entire prescribed trajectory.
    corners = trimesh.bounds.corners(mesh.bounds)
    world_corners = translations[:, None] + corners @ attitudes.transpose(0, 2, 1)
    sim.kmin_f[None] = world_corners.min(axis=(0, 1)) - 2 * sim._dx_py
    sim.kmax_f[None] = world_corners.max(axis=(0, 1)) + 2 * sim._dx_py
    n = len(xyz)
    sim.pcount[None] = n
    p = sim.particles = core.Particle.field(shape=n)
    p.x.from_numpy(xyz.astype("f4"))
    p.F.from_numpy(np.tile(np.eye(3, dtype="f4"), (n, 1, 1)))
    p.Jp.fill(1)
    p.mass.fill(mat["density"] * spacing**3)
    p.vol.fill(spacing**3)
    p.mu0.fill(sim.mu0)
    p.la0.fill(sim.la0)
    fixture = Fixture(sim, fixture_bottom + offset[1] + sim._dx_py * 0.5)
    trace = KnifeImpulseTrace(sim, len(velocities)) if nominal else None
    sample_stride = round(0.02 / dt) if nominal else 50
    control_stride = round(0.1 / dt)
    ticks, positions = [0], [p.x.to_numpy()]
    wall_intervals = []
    start = perf_counter()
    previous = 0
    for k in range(len(velocities)):
        closing = int(k < phases[0] and origins[k + 1, 1] < origins[k, 1])
        sim.knife.set_boundary(
            translations[k + 1], attitudes[k + 1], velocities[k], spins[k], closing
        )
        fixture.clear_contact()
        sim.p2g()
        fixture.anchor()
        sim.g2p()
        fixture.count_contact()
        if trace is not None:
            trace.record_and_clear(k)
        at_end = k + 1 == len(velocities)
        if (k + 1) % sample_stride == 0 or k + 1 in phases or at_end:
            ticks.append(k + 1)
            positions.append(p.x.to_numpy())
        if nominal and ((k + 1) % control_stride == 0 or k + 1 in phases or at_end):
            ti.sync()
            elapsed = perf_counter() - start
            wall_intervals.append(
                dict(start_s=previous * dt, end_s=(k + 1) * dt, wall_s=elapsed)
            )
            print(wall_intervals[-1], flush=True)
            previous = k + 1
            start = perf_counter()
    pos = np.stack(positions)
    jac = np.linalg.det(p.F.to_numpy().astype(float))
    if not np.isfinite(pos).all() or not np.isfinite(jac).all():
        raise FloatingPointError("Nonfinite native response")
    # 'skin' is an anatomical marker only; native cucumber has one homogeneous material.
    dy = (pos[:, :, 1] - pos[0, :, 1]) * 1000
    rise = (pos[:, :, 1] - np.minimum.accumulate(pos[:, :, 1], axis=0)) * 1000
    result = dict(
        feed_m_s=feed_m_s,
        nominal_depth_mm=depth * 1000,
        dt_us=dt * 1e6,
        grid_mm=sim._dx_py * 1000,
        spacing_mm=spacing * 1000,
        subdivisions_per_parent=8 if subdivide else 1,
        forward_prefix_ms=forward_prefix_ms,
        particles=n,
        outer_layer_markers=int(skin.sum()),
        substeps=len(velocities),
        substeps_with_grid_knife_contact=int(fixture.hits[None]),
        end_ms=ticks[-1] * dt * 1000,
        all_points_max_rise_from_start_mm=float(dy.max()),
        all_points_max_rise_from_prior_low_mm=float(rise.max()),
        outer_points_max_rise_from_start_mm=float(dy[:, skin].max()),
        outer_points_max_rise_from_prior_low_mm=float(rise[:, skin].max()),
        end_max_outer_rise_from_start_mm=float(dy[-1, skin].max()),
        final_min_J=float(jac.min()),
        max_final_damage=float(p.D.to_numpy().max()),
    )
    if not result["substeps_with_grid_knife_contact"]:
        raise ValueError("Blade missed material in the native comparison")
    result["geometric_components"] = geometric_components(pos, spacing)
    out.mkdir(exist_ok=True, parents=True)
    if nominal:
        j = trace.impulse.to_numpy().astype(float)
        if not np.isfinite(j).all():
            raise FloatingPointError("Nonfinite knife impulse")
        bin_ticks = np.r_[np.arange(0, len(j), round(0.005 / dt)), len(j)]
        force = np.add.reduceat(j, bin_ticks[:-1], axis=0) / (
            np.diff(bin_ticks)[:, None] * dt
        )
        result.update(
            phase_end_s=(np.asarray(phases) * dt).tolist(),
            mean_stroke_force_N=(j[: phases[0]].mean(axis=0) / dt).tolist(),
            peak_stroke_force_N=float(
                np.linalg.norm(j[: phases[0]], axis=1).max() / dt
            ),
            wall_intervals=wall_intervals,
            control_hz=10,
            scope="28 mm nominal stroke and withdrawal"
            if forward_prefix_ms is None
            else "initial portion of the 28 mm forward stroke",
            force_channel="negative upstream grid knife impulse divided by elapsed time",
        )
        np.savez_compressed(
            out / "trajectory.npz",
            sample_s=np.asarray(ticks) * dt,
            positions=pos - offset.astype("f4"),
            skin=skin,
            pose_s=bin_ticks * dt,
            origins=origins[bin_ticks] - offset,
            rot=rotations[bin_ticks].as_quat(),
            window_end_s=bin_ticks[1:] * dt,
            window_force=force,
            surface_z=z,
            center_surface_y=top[np.flatnonzero(x == 0)[0]],
        )
        (out / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        return

    result["isolated_strip"] = free_strip(sim, fixture, spacing)
    np.savez_compressed(
        out / "motion.npz",
        x=pos - offset.astype("f4"),
        skin=skin,
        frames=ticks,
        dt=dt,
        feed_m_s=feed_m_s,
        origins=origins[ticks] - offset,
        rot=rotations[ticks].as_quat(),
        world_offset=offset,
    )
    (out / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result, flush=True)


def compare_nominal(args):
    run(
        args.out,
        args.speed,
        nominal=True,
        depth_mm=args.depth_mm,
        subdivide=args.subdivide_particles,
        forward_prefix_ms=args.forward_prefix_ms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=DEFAULT_FEED_M_S)
    parser.add_argument(
        "--depth-mm", type=float, help="Nominal depth below the initial surface in mm."
    )
    parser.add_argument(
        "--compare-nominal",
        action="store_true",
        help="Run the full central path with force windows and time supervision.",
    )
    parser.add_argument("--wall-limit-s", type=float, default=600)
    parser.add_argument(
        "--subdivide-particles",
        action="store_true",
        help="Split each initial material cell into eight equal-mass children.",
    )
    parser.add_argument(
        "--forward-prefix-ms",
        type=float,
        help="Record only the initial duration of the full nominal forward stroke.",
    )
    parser.set_defaults(record_motion=None)
    args = parser.parse_args()
    if (
        args.subdivide_particles or args.forward_prefix_ms is not None
    ) and not args.compare_nominal:
        parser.error(
            "Particle subdivision and forward prefixes require --compare-nominal"
        )
    if args.forward_prefix_ms is not None and not 0 < args.forward_prefix_ms < float(
        "inf"
    ):
        parser.error("--forward-prefix-ms must be positive and finite")
    if args.depth_mm is not None and not (
        np.isfinite(args.depth_mm) and args.depth_mm > 0
    ):
        parser.error("--depth-mm must be a finite positive depth")
    if args.compare_nominal:
        print(
            run_in_budget(
                compare_nominal,
                args,
                float(os.environ.get("PEELING_LAUNCH_UPTIME_S", clock())),
            )
        )
    else:
        run(args.out, args.speed, depth_mm=args.depth_mm)
