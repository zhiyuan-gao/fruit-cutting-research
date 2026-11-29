"""Compare matched apple coupon cuts. Use the saved, mass-weighted particle velocities."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import warp as wp

from report import labels


@wp.kernel
def touches_blade(
    local: wp.array(dtype=wp.vec3),
    mesh: wp.uint64,
    radius: float,
    hits: wp.array(dtype=int),
):
    i = wp.tid()
    q = wp.mesh_query_point(mesh, local[i], 1.0)
    if q.result:
        closest = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        if q.sign * wp.length(local[i] - closest) <= radius:
            wp.atomic_add(hits, 0, 1)


@wp.kernel
def check_penetration(
    local: wp.array(dtype=wp.vec3), mesh: wp.uint64, depth: wp.array(dtype=float)
):
    i = wp.tid()
    q = wp.mesh_query_point(mesh, local[i], 0.02)
    if q.result and q.sign < 0.0:
        p = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
        wp.atomic_max(depth, 0, wp.length(local[i] - p))


def sampled_penetration(d, xyz, mesh, frames_inside):
    depth = wp.zeros(1, dtype=float, device="cpu")
    lo, hi = d["verts"].min(axis=0) - 1e-7, d["verts"].max(axis=0) + 1e-7
    for i in frames_inside:
        local = Rotation.from_quat(d["rot"][i]).inv().apply(xyz[i] - d["origins"][i])
        candidates = local[((local >= lo) & (local <= hi)).all(axis=1)]
        if len(candidates):
            wp.launch(
                check_penetration,
                len(candidates),
                inputs=[
                    wp.array(candidates, dtype=wp.vec3, device="cpu"),
                    mesh.id,
                    depth,
                ],
                device="cpu",
            )
    return float(depth.numpy()[0] * 1000)


def release(d, xyz, velocity, strip, mesh):
    edges = d["edges"]
    events = d["break_step"][strip[edges[:, 0]] != strip[edges[:, 1]]]
    if not len(events) or np.any(events <= 0):
        raise ValueError("Missing strip boundary fracture event")
    split = int(max(events))
    ticks, dt, spacing = d["frames"], float(d["dt"]), float(d["spacing"])
    mass = d["mass"][strip]
    cleared = []
    previous = -1
    for i in np.flatnonzero(ticks >= split):
        points = xyz[i, strip]
        local = Rotation.from_quat(d["rot"][i]).inv().apply(points - d["origins"][i])
        hits = wp.zeros(1, dtype=int, device="cpu")
        wp.launch(
            touches_blade,
            len(local),
            inputs=[
                wp.array(local, dtype=wp.vec3, device="cpu"),
                mesh.id,
                spacing / 2,
                hits,
            ],
            device="cpu",
        )
        if hits.numpy()[0] == 0:
            other = xyz[i, ~strip]
            lo, hi = points.min(axis=0) - spacing, points.max(axis=0) + spacing
            other = other[((other >= lo) & (other <= hi)).all(axis=1)]
            if not len(other) or cKDTree(other).query(points, k=1)[0].min() > spacing:
                cleared.append(i)
                if ticks[i] - ticks[cleared[0]] >= round(0.001 / dt):
                    first = cleared[0]
                    com_v = np.average(velocity[first, strip], weights=mass, axis=0)
                    return dict(
                        split_ms=split * dt * 1000,
                        earliest_possible_free_ms=max(
                            split, int(ticks[max(0, previous)])
                        )
                        * dt
                        * 1000,
                        first_clear_sample_ms=float(ticks[first] * dt * 1000),
                        com_v_m_s=com_v.tolist(),
                        com_speed_m_s=float(np.linalg.norm(com_v)),
                    )
                continue
        cleared.clear()
        previous = i
    return dict(split_ms=split * dt * 1000, first_clear_sample_ms=None)


def analyze(path):
    meta = json.loads((path / "run.json").read_text())
    with np.load(path / "motion.npz") as archive:
        d = dict(archive)
    xyz = np.load(path / "positions.npy", mmap_mode="r")
    v = np.load(path / "velocities.npy", mmap_mode="r")
    mesh = wp.Mesh(
        wp.array(d["verts"], dtype=wp.vec3, device="cpu"),
        wp.array(d["faces"].flatten(), dtype=int, device="cpu"),
    )
    frames, dt, skin = d["frames"], float(d["dt"]), d["skin"]
    spacing = meta["spacing_mm"]
    # The last saved frame always predates a detected numerical failure.
    end = int(frames[-1])
    forward = min(int(d["phases"][0]), end)
    with np.load(path / "trace.npz") as log:
        bin_size = round(0.002 / dt)
        n = forward // bin_size
        stop = n * bin_size
        force = log["force_impulse"][:stop].reshape(n, bin_size, 3).sum(
            axis=1, dtype=float
        ) / (dt * bin_size)
        work = float(log["tool_work"][:forward].sum(dtype=float)) * 1000
        min_j = float(log["min_j"][:end].min())
        crossings = int(log["crossings"][:end].sum(dtype=np.int64))
        inside = log["inside"][:end]
        inside_frames = 1 + np.flatnonzero(inside[frames[1:] - 1])
    times = (np.arange(n) + 0.5) * bin_size * dt * 1000
    lab = labels(d, end)
    base = np.unique(
        lab[np.isclose(d["rest"][:, 1], d["rest"][:, 1].min(), atol=1e-10, rtol=0)]
    )
    if len(base) != 1:
        raise ValueError("Bottom layer spans multiple fragments")
    off = lab != base[0]
    _, layers = np.unique(d["rest"][skin][:, [0, 2]], axis=0, return_counts=True)
    n_columns = len(np.unique(d["rest"][:, [0, 2]], axis=0))
    numbers = dict(
        spacing_mm=spacing,
        particles=len(lab),
        grid_mm=meta["numerics"]["grid_m"] * 1000,
        failure=meta["failure"],
        end_ms=end * dt * 1000,
        forward_ms=forward * dt * 1000,
        skin_coverage=len(layers) / n_columns,
        skin_layers=[int(layers.min()), int(layers.max())],
        initial_skin_mm3=float(skin.sum() * spacing**3),
        initial_pulp_mm3=float((~skin).sum() * spacing**3),
        mean_binned_force_norm_N=float(np.linalg.norm(force, axis=1).mean())
        if n
        else None,
        peak_binned_force_norm_N=float(np.linalg.norm(force, axis=1).max())
        if n
        else None,
        mean_axial_force_N=float(force[:, 2].mean()) if n else None,
        forward_external_work_mJ=work,
        min_J_valid=min_j,
        knife_entries_valid=crossings,
        max_simultaneous_inside=int(inside.max()),
        sampled_center_penetration_mm=sampled_penetration(d, xyz, mesh, inside_frames),
        detached_piece_count=len(np.unique(lab[off])),
        detached_skin_mm3=float((off & skin).sum() * spacing**3),
        detached_pulp_mm3=float((off & ~skin).sum() * spacing**3),
        detached_pulp_pct=float(100 * (~skin[off]).mean()) if off.any() else None,
    )
    strip_ids, counts = np.unique(lab[off], return_counts=True)
    eligible = np.isin(strip_ids, lab[skin])
    if eligible.any():
        main = lab == strip_ids[eligible][counts[eligible].argmax()]
        numbers["main_skin_piece"] = dict(
            points=int(main.sum()),
            pulp_mm3=float((main & ~skin).sum() * spacing**3),
            skin_mm3=float((main & skin).sum() * spacing**3),
            span_z_mm=float(np.ptp(d["rest"][main, 2]) * 1000 + spacing),
            **release(d, xyz, v, main, mesh),
        )
    return numbers, times, force, d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [analyze(args.source / name) for name in ("020", "010")]
    a, b = [r[-1] for r in results]
    ticks, ia, ib = np.intersect1d(a["frames"], b["frames"], return_indices=True)
    assert ticks.size > 0
    for key in ["origins", "rot"]:
        np.testing.assert_allclose(a[key][ia], b[key][ib], atol=1e-12, rtol=0)
    for key in ["dt", "phases", "waypoints"]:
        np.testing.assert_array_equal(a[key], b[key])
    length = min(len(r[1]) for r in results)
    coarse, fine = [r[2][:length] for r in results]
    denominator = np.linalg.norm(fine)
    pair = dict(
        common_force_bins=length,
        common_forward_ms=length * 2,
        common_mean_force_norm_N=[
            float(np.linalg.norm(f, axis=1).mean()) for f in (coarse, fine)
        ]
        if length
        else [],
        common_peak_force_norm_N=[
            float(np.linalg.norm(f, axis=1).max()) for f in (coarse, fine)
        ]
        if length
        else [],
        vector_curve_relative_L2=float(np.linalg.norm(coarse - fine) / denominator)
        if denominator
        else None,
    )
    report = dict(cases=[r[0] for r in results], comparison=pair)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (args.output / "force.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["spacing_mm", "time_mid_ms", "Fx_N", "Fy_N", "Fz_N"])
        for numbers, times, forces, _ in results:
            out.writerows([numbers["spacing_mm"], t, *v] for t, v in zip(times, forces))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5.2), layout="constrained")
    for (numbers, times, forces, _), color in zip(results, ("#ad5f30", "#166384")):
        for ax, y in zip(axes, (np.linalg.norm(forces, axis=1), forces[:, 2])):
            ax.step(
                times,
                y,
                where="mid",
                color=color,
                label=f"{numbers['spacing_mm']:.2f} mm",
            )
    for ax, name in zip(axes, ("Resultant force (N)", "Axial reaction +Z (N)")):
        ax.set_ylabel(name)
        ax.grid(alpha=0.22)
    axes[0].legend()
    axes[0].set_title(
        "Apple peeling at 50 mm/s · mean force vector in each 2 ms interval"
    )
    axes[1].set_xlabel("Time from start of forward stroke (ms)")
    fig.savefig(args.output / "force.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
