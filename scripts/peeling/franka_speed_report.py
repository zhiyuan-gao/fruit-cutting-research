"""Compare the same saved peeling stroke across reference, window and grid-transfer runs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_run(folder, plan, rest, edges, *, trace_file="stroke.npz"):
    info = json.loads((folder / "result.json").read_text())
    strip = json.loads((folder / "strip-length.json").read_text())
    with np.load(folder / trace_file) as d:
        t = d["trace"]
        n = len(t)
        phases = d["phase"]
        dt = float(d["dt"])
        np.testing.assert_array_equal(d["rest"], rest)
        np.testing.assert_array_equal(d["edges"], edges)
    np.testing.assert_array_equal(t[:, 0], plan["time_s"][:n])
    np.testing.assert_array_equal(t[:, 1:4], plan["xyz_m"][:n])
    np.testing.assert_array_equal(phases, plan["phase"][:n])
    np.testing.assert_allclose(
        abs((t[:, 4:8] * plan["quat_xyzw"][:n]).sum(axis=1)), 1, atol=1e-12, rtol=0
    )
    assert info["reached_endpoint"] == (n == len(plan["time_s"]))
    wall = folder / "wall-seconds.txt"
    seconds = float(wall.read_text()) if wall.is_file() else None
    active_mean = float(len(rest))
    if info.get("window_halfwidth_mm"):
        updates = np.array(info["active_particle_counts_by_tick"])
        ticks = round(t[-1, 0] / dt)
        updates = updates[updates[:, 0] < ticks]
        active_mean = (
            float(
                np.average(updates[:, 1], weights=np.diff(np.r_[updates[:, 0], ticks]))
            )
            if ticks
            else None
        )
    force = t[:, 13:16]
    flat = phases == "peel"
    data = dict(
        endpoint=info["reached_endpoint"],
        stop=info["stop"],
        wall_s=seconds,
        physics_s=t[-1, 0],
        axial_mm=info["executed_axial_mm"],
        solver_wall_s=info["wall_s"],
        mean_active_particles=active_mean,
        total_particles=len(rest),
        dt_s=dt,
        independent_skin_mm=strip["longest"]["length_mm"],
        candidate_skin_mm=(strip["partial_cut_surface"] or {}).get("skin_span_mm", 0),
        cut_bonds=info["cut_bonds"],
        min_J=strip["min_J"],
        peak_force_N=float(np.linalg.norm(force, axis=1).max()),
        peel_mean_force_norm_N=float(np.linalg.norm(force[flat], axis=1).mean())
        if flat.any()
        else None,
    )
    return data, t[:, 0], 1000 * (t[0, 3] - t[:, 3]), force, phases


def force_difference(run, ref):
    # Compare only full, non-overlapping 20 ms bins in the common peeling phase.
    n = min(len(run[1]), len(ref[1]))
    sl = np.flatnonzero((run[4][:n] == "peel") & (ref[4][:n] == "peel"))
    if not sl.size:
        return None
    sl = sl[: len(sl) // 10 * 10]
    if not sl.size:
        return None
    a, b = (r[3][sl].reshape(-1, 10, 3).mean(axis=1) for r in (run, ref))

    def rms(x):
        return np.sqrt(np.square(x).sum(axis=1).mean())

    return dict(
        relative_rms=float(rms(a - b) / rms(b)),
        rmse_N=float(rms(a - b)),
        compared_peel_mm=float(run[2][sl[-1]] - run[2][sl[0]]),
    )


def report(study, archived):
    archive_trace = (
        "stroke.npz" if (archived / "stroke.npz").is_file() else "reference-trace.npz"
    )
    with np.load(archived / "plan.npz") as plan, np.load(archived / archive_trace) as d:
        rest, edges = d["rest"], d["edges"]
        folders = dict(
            archived=archived,
            reference=study / "reference",
            window=study / "window",
            grouped=study / "grouped",
            combined=study / "combined",
        )
        runs = {
            name: load_run(
                folder,
                plan,
                rest,
                edges,
                trace_file=archive_trace if name == "archived" else "stroke.npz",
            )
            for name, folder in folders.items()
        }
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    results = {}
    for name, run in runs.items():
        data, t, z, f, _ = run
        data["force_vs_archived"] = force_difference(run, runs["archived"])
        data["force_vs_repeat_reference"] = force_difference(run, runs["reference"])
        if data["wall_s"] and data["endpoint"] and runs["reference"][0]["endpoint"]:
            data["completed_speedup_vs_repeat"] = (
                runs["reference"][0]["wall_s"] / data["wall_s"]
            )
        if data["physics_s"]:
            data["throughput_sim_ms_per_wall_s"] = (
                1000 * data["physics_s"] / data["solver_wall_s"]
            )
        results[name] = data
        n = (len(t) - 1) // 10 * 10
        if n:
            y = np.linalg.norm(f[1 : 1 + n], axis=1).reshape(-1, 10).mean(axis=1)
            x = z[1 : 1 + n].reshape(-1, 10).mean(axis=1)
            ax.plot(
                x, y, label=name, lw=1.5, linestyle="--" if name == "archived" else "-"
            )
            if not data["endpoint"]:
                ax.scatter(x[-1], y[-1], marker="x", color=ax.lines[-1].get_color())
    ax.set(
        xlabel="Axial knife travel (mm)",
        ylabel="Force magnitude, 20 ms mean (N)",
        title="60 mm cucumber stroke",
    )
    ax.grid(alpha=0.18)
    ax.legend(ncols=3, frameon=False)
    fig.savefig(study / "force-comparison.png", dpi=150)
    plt.close(fig)
    (study / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(results, indent=2, allow_nan=False))

    diagnostic = study / "window-inversion-probe" / "inversion.json"
    if diagnostic.exists():
        plot_inversion(diagnostic)


def plot_inversion(path):
    record = json.loads(path.read_text())
    first = record["first_inverted_s"]
    if first is None:
        return
    rows = record["rows"]
    t = [1000 * (r["time_s"] - first) for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 6), sharex=True, layout="constrained")
    fields = (
        ("min_J", "Minimum signed volume ratio"),
        ("end_max_speed_m_s", "Fastest point (m/s)"),
        ("force_N", "Blade force (N)"),
    )
    for ax, (field, label) in zip(axes, fields, strict=True):
        ax.plot(t, [r[field] for r in rows], "o-", color="#206451", ms=3)
        ax.axvline(0, color="#9e3e33", linestyle="--")
        ax.grid(alpha=0.18)
        ax.set_ylabel(label)
    axes[0].axhline(0, color="0.5", lw=0.8)
    axes[0].set_title("Cucumber exit, 2 ms observations during diagnostic continuation")
    axes[-1].set_xlabel("Time relative to first inverted substep (ms)")
    fig.savefig(path.with_name("response.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("archived", type=Path)
    args = p.parse_args()
    report(args.study, args.archived)
