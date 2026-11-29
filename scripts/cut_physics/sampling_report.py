"""Reconcile axial work, compare paired depth curves, and audit the reference-area budget."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sampling_study import ROOT, SEEDS, SPACINGS


sys.path.insert(0, str(ROOT))
from cut_physics_trial import block, knife_geometry  # noqa: E402
from reference_sweep import ReferenceSweep  # noqa: E402


PARTS = ["front_normal", "other_normal", "friction", "cap_adjustment"]
BASE = ["regular", *(f"seed-{s}" for s in SEEDS)]
COLORS = ["#303442", "#007a63", "#337eb0", "#bd540b", "#8c549e", "#8a7441"]


def audit(block, edge, spacings, seeds, keff=80.0):
    rows = []
    for spacing_mm in spacings:
        h = spacing_mm * 0.001
        for seed in [None, *seeds]:
            rest = block(h, sample_seed=seed)
            audit = ReferenceSweep(rest, h, edge)
            strips = audit.particle_strips()
            partial = audit.advance(0.003)
            for height in (0.003, -0.001):
                incremental = ReferenceSweep(rest, h, edge)
                incremental.advance(height)
                analytic = strips[:, 0] * np.clip(strips[:, 1] - height, 0, h)
                np.testing.assert_allclose(incremental.area, analytic, atol=1e-17)
            retrace = sum(audit.advance(z) for z in (0.007, 0.003))
            extension = audit.advance(-0.001)
            repeat = sum(audit.advance(z) for z in (0.007, -0.001))
            fine = ReferenceSweep(rest, h, edge)
            for z in np.linspace(0.007, -0.001, 169):
                fine.advance(z)
            np.testing.assert_allclose(audit.area, fine.area, atol=1e-16)
            np.testing.assert_allclose(audit.area.sum(), 0.006**2, atol=1e-14)
            assert 0 < partial < audit.area.sum() and extension > 0
            assert retrace == repeat == 0 and np.all(audit.area >= 0)
            rows.append(
                dict(
                    spacing_mm=spacing_mm,
                    seed=seed,
                    partial_mm2=partial * 1e6,
                    extension_mm2=extension * 1e6,
                    repeated_mm2=(repeat + retrace) * 1e6,
                    total_mm2=audit.area.sum() * 1e6,
                    allocated_budget_mJ=keff * audit.area.sum() * 1e3,
                    max_single_point_budget_uJ=keff * audit.area.max() * 1e6,
                )
            )
    return rows


def read_run(folder, output, h, layout, mode, recut=False):
    r = json.loads((folder / "result.json").read_text())
    assert np.isclose(r["spacing_m"], h / 1000) and np.isclose(
        r["grid_spacing_m"], 0.002
    )
    assert r["case"] == mode and r["lateral_mm"] == 0 and r["dt_s"] == 5e-6
    marks = r["phase_end_steps"]
    start = marks["withdrawn"] if recut else 0
    down = marks["repeat_down"] if recut else marks["down"]
    windows = np.genfromtxt(folder / "wrench.csv", names=True, delimiter=",")
    dt = r["dt_s"]
    windows = windows[
        (windows["time_s"] > start * dt + 1e-12)
        & (windows["time_s"] <= down * dt + 1e-12)
    ]
    ends = np.rint(windows["time_s"] / dt).astype(int) - start
    assert ends[-1] == down - start
    starts = np.r_[0, ends[:-1]]
    with np.load(folder / "substeps.npz") as d:
        entries = d["crossings"]
        inside = d["inside"]
        entered_while_loading = int(entries[start:down].sum())
        inside_while_loading = int(inside[start:down].sum())
        assert int(entries.sum()) == r["segment_entries"]
        axial = d["axial_parts"][start:down]
        speed = -d["action"][start:down, 1]
        assert np.allclose(speed, 0.05)
        f = (
            np.add.reduceat(axial.astype(float), starts, axis=0)
            / ((ends - starts) * dt)[:, None]
        )
        work = (axial.astype(float) * speed[:, None]).sum(0) * 1000
    np.testing.assert_allclose(f.sum(1), windows["Fz_N"], atol=2e-5, rtol=2e-5)
    external = (
        r["repeat_downstroke_external_work_mJ"] if recut else r["downstroke_work_mJ"]
    )
    np.testing.assert_allclose(work.sum(), external, atol=2e-5, rtol=2e-5)
    depth = windows["depth_mm"]
    for row, z in enumerate(depth):
        output.writerow(
            [
                h,
                layout,
                mode,
                f"{z:.6f}",
                f"{windows['Fz_N'][row]:.8g}",
                *[f"{v:.8g}" for v in f[row]],
            ]
        )
    phase_work = {}
    for low, high in [(-1, 0), (0, 1.1), (1.1, 3), (3, 6), (6, 7)]:
        chosen = (depth > low + 1e-8) & (depth <= high + 1e-8)
        if chosen.any():
            phase_work[f"{low:g}..{high:g}"] = dict(
                zip(
                    PARTS,
                    (f[chosen] * ((ends - starts)[chosen] * dt * 0.05 * 1000)[:, None])
                    .sum(0)
                    .tolist(),
                )
            )
    np.testing.assert_allclose(
        sum(sum(row.values()) for row in phase_work.values()),
        work.sum(),
        atol=2e-5,
        rtol=2e-5,
    )
    return dict(
        work_mJ=external,
        parts_mJ=dict(zip(PARTS, work.tolist())),
        by_depth_mJ=phase_work,
        peak_Fz_N=float(windows["Fz_N"].max()),
        gate_active=r["work_gate_active"],
        allocated_budget_mJ=r.get("allocated_budget_mJ"),
        swept_area_mm2=r.get("swept_reference_area_mm2"),
        sides_at_full_depth=r["particles_by_side_down"],
        min_J=r["min_J"],
        particle_entries=r["segment_entries"],
        downstroke_entries=entered_while_loading,
        downstroke_inside_steps=inside_while_loading,
        inside_steps=r["inside_particle_steps"],
        max_simultaneously_inside=r["max_inside_particles"],
        gate_budget_used_mJ=r["cumulative_gate_work_mJ"],
        threshold_reached=r["threshold_reached"],
        momentum_residual_Ns=r["max_momentum_error_Ns"],
        cycle_energy_residual_mJ=r["unallocated_cycle_work_mJ"],
        point_reintegration_samples=r.get("reintegration_samples", 0),
    ), np.stack([depth, windows["Fz_N"]])


def stats(items, curves):
    w = np.array([r["work_mJ"] for r in items])
    for d, _ in curves[1:]:
        np.testing.assert_allclose(d, curves[0][0], atol=1e-9)
    spread = np.ptp(np.stack([c[1] for c in curves]), axis=0)
    return dict(
        n=len(w),
        mean_mJ=w.mean(),
        sd_mJ=w.std(ddof=1),
        min_mJ=w.min(),
        max_mJ=w.max(),
        cv_pct=100 * w.std(ddof=1) / w.mean(),
        max_same_depth_spread_N=spread.max(),
        depth_at_max_spread_mm=curves[0][0][spread.argmax()],
    )


def plot_curves(h, ax, mode, curves, quad=False):
    suffix = "-quad" if quad else ""
    for name, color in zip(BASE, COLORS):
        d, f = curves[(h, name + suffix, mode)]
        ax.plot(d, f, c=color, lw=1.05, label=name)
    if quad:
        controls = [
            ("seed-11-quad-reseed", "contact seed 23"),
            ("seed-11-quad-repitch", "0.75 mm contact pitch"),
            ("seed-11-quad-collocated", "collocated seed 11"),
        ]
    elif mode == "full":
        controls = [
            ("repeat-11", "seed 11 repeat"),
            ("regular-uncapped", "regular, no cap"),
            ("seed-11-uncapped", "seed 11, no cap"),
        ]
    else:
        controls = []
    for (name, label), color in zip(controls, ["#774075", "#c44f4e", "#4f5770"]):
        ax.plot(*curves[h, name, mode], color=color, ls="--", lw=1, label=label)
    ax.set(
        xlabel="Knife depth (mm)",
        ylabel="Axial reaction (N)",
        title=f"{'Intact indentation' if mode == 'indent' else 'Through cut'} · {h:g} mm material points",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_xlim(-0.1, 1.1 if mode == "indent" else 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "outputs/sampling-study")
    parser.add_argument("--out", type=Path, default=ROOT / "records/coupon-sampling")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        staging = Path(tmp)
        generate(args.runs, staging)
        for result in staging.iterdir():
            result.replace(args.out / result.name)


def generate(runs, out):
    rows, curves, summaries = {}, {}, {}
    with (out / "force-depth.csv").open("w", newline="") as fo:
        csvout = csv.writer(fo, lineterminator="\n")
        csvout.writerow(
            [
                "material_spacing_mm",
                "layout",
                "protocol",
                "depth_mm",
                "Fz_N",
                *[n + "_N" for n in PARTS],
            ]
        )
        for h in SPACINGS:
            key = f"{h:g}"
            rows[key] = {}
            for name in BASE:
                for mode in ("indent", "full"):
                    rows[key][name + "/" + mode], curves[h, name, mode] = read_run(
                        runs / f"h{h:g}" / name / mode, csvout, h, name, mode
                    )
            for mode, control in [
                ("full", ["repeat-11", "regular-uncapped", "seed-11-uncapped"]),
                (
                    "indent",
                    [n + "-quad" for n in BASE]
                    + [
                        "seed-11-quad-" + n for n in ("reseed", "repitch", "collocated")
                    ],
                ),
            ]:
                for name in control:
                    rows[key][name + "/" + mode], curves[h, name, mode] = read_run(
                        runs / f"h{h:g}" / name / mode, csvout, h, name, mode
                    )
            variants = [("indent", ""), ("full", ""), ("indent", "-quad")]
            if h in (1, 0.5):
                for layout in BASE:
                    name = layout + "-area"
                    row, curves[h, name, "full"] = read_run(
                        runs / f"h{h:g}" / name / "full", csvout, h, name, "full"
                    )
                    np.testing.assert_allclose(
                        row["allocated_budget_mJ"], 2.88, atol=1e-8
                    )
                    rows[key][name + "/full"] = row
                variants.append(("full", "-area"))
            summaries[key] = {}
            for mode, suffix in variants:
                for title, group in [("seeded", BASE[1:]), ("all", BASE)]:
                    summaries[key][mode + suffix + "-" + title] = stats(
                        [rows[key][n + suffix + "/" + mode] for n in group],
                        [curves[h, n + suffix, mode] for n in group],
                    )
        folder = runs / "h1/seed-11-recut-area/full"
        double = json.loads((folder / "result.json").read_text())
        recut_results = {}
        for repeat, label in [(False, "first"), (True, "repeat")]:
            case, curves[1.0, label, "recut"] = read_run(
                folder, csvout, 1.0, "seed-11-recut-" + label, "full", recut=repeat
            )
            recut_results[label + "_external_work_mJ"] = case["work_mJ"]
        recut_results.update(
            repeat_additional_gate_work_mJ=double["repeat_additional_gate_work_mJ"],
            cumulative_gate_work_mJ=double["cumulative_gate_work_mJ"],
            allocated_budget_mJ=double["allocated_budget_mJ"],
            entries_entire_cycle=double["segment_entries"],
        )
        assert double["repeat_additional_gate_work_mJ"] == 0
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 7.4), sharey="row", layout="constrained"
    )
    for col, h in enumerate(SPACINGS):
        for row, mode in enumerate(["indent", "full"]):
            plot_curves(h, axes[row, col], mode, curves)
        if col == 0:
            for ax in axes[:, 0]:
                ax.legend(ncol=2, fontsize=7, loc="upper left")
    fig.suptitle(
        "Same knife path and material, different particle layouts · 2 mm grid, 5 µs step"
    )
    fig.savefig(out / "particle-layouts.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 7.6), layout="constrained", sharey="row"
    )
    for col, h in enumerate(SPACINGS):
        plot_curves(h, axes[0, col], "indent", curves, True)
        ax = axes[1, col]
        for i, n in enumerate(BASE):
            old = rows[f"{h:g}"][n + "/indent"]["work_mJ"]
            new = rows[f"{h:g}"][n + "-quad/indent"]["work_mJ"]
            ax.plot([0, 1], [old, new], "o-", color=COLORS[i], linewidth=1)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Material points", "Fixed contact points"],
            xlim=(-0.15, 1.15),
            ylabel="Indentation work (mJ)",
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(ncol=2, fontsize=7, loc="upper left")
    fig.suptitle(
        "Separate contact sampling in intact indentation · solid curves use 0.5 mm contact spacing"
    )
    fig.savefig(out / "contact-sampling.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey="row", layout="constrained")
    for col, h in enumerate((1.0, 0.5)):
        for i, n in enumerate(BASE):
            row = rows[f"{h:g}"]
            axes[0, col].plot(
                *curves[h, n + "-area", "full"], color=COLORS[i], label=n, linewidth=1
            )
            axes[1, col].plot(
                [0, 1],
                [row[n + "/full"]["work_mJ"], row[n + "-area/full"]["work_mJ"]],
                "o-",
                color=COLORS[i],
                linewidth=1,
            )
        axes[0, col].set(
            xlabel="Knife depth (mm)",
            ylabel="Axial reaction (N)",
            title=f"{h:g} mm material points",
            xlim=(-0.1, 7),
        )
        axes[1, col].set(
            xticks=[0, 1],
            xticklabels=["Point budget", "Swept-area budget"],
            xlim=(-0.15, 1.15),
            ylabel="Downstroke work (mJ)",
        )
    for label, c in [("first", "#007a63"), ("repeat", "#bd540b")]:
        axes[0, 2].plot(*curves[1.0, label, "recut"], color=c, label=label)
    axes[0, 2].set(
        title="Same specimen and path · 1 mm, seed 11",
        xlabel="Knife depth (mm)",
        xlim=(-0.1, 7),
    )
    axes[0, 2].legend(fontsize=8)
    axes[1, 2].bar(
        ["First stroke", "Second stroke"],
        [recut_results[n + "_external_work_mJ"] for n in ("first", "repeat")],
        color=["#007a63", "#bd540b"],
    )
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("Full cuts with the projected reference-area work cap")
    fig.savefig(out / "swept-area.png", dpi=150)
    plt.close(fig)
    # Show where the difference develops along a single identical trajectory.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for ax, h in zip(axes, (1.0, 0.5)):
        row = rows[f"{h:g}"]
        old = row["regular/full"]["by_depth_mJ"]
        shifted = row["seed-11/full"]["by_depth_mJ"]
        intervals = list(old)
        xx = np.arange(len(intervals))
        for col, (term, color) in enumerate(
            zip(PARTS, ["#007a63", "#337eb0", "#bd540b", "#8c549e"])
        ):
            ax.bar(
                xx + 0.19 * (col - 1.5),
                [shifted[k][term] - old[k][term] for k in intervals],
                0.18,
                color=color,
                label=term.replace("_", " "),
            )
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set(
            xticks=xx,
            xticklabels=[k.replace("..", " to ") for k in intervals],
            xlabel="Insertion depth interval (mm)",
            title=f"{h:g} mm material points",
        )
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Additional work, seed 11 minus regular (mJ)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Source of the full-cut work difference by depth")
    fig.savefig(out / "work-by-depth.png", dpi=150)
    plt.close(fig)
    result = dict(
        protocol=dict(
            seeds=SEEDS,
            speed_m_s=0.05,
            dt_s=5e-6,
            grid_spacing_mm=2,
            keff_J_m2=80,
            material_sample="seed-2026 cucumber Pulp, homogeneous elastic 6 x 12 x 6 mm",
            material=json.loads(
                (ROOT / "examples/cucumber/2026_0000/sample.json").read_text()
            )["materials"]["Pulp"],
            friction=0.03,
            cut_depth_mm={"indent": 1.1, "full": 7.0},
            fixture="Reference grid nodes at |Y| >= 5 mm clamped (first active row at 6 mm on the 2 mm grid), gravity off.",
            layout="One material point per cell. Independent XZ column pairs move in opposite Y directions by up to 0.45 spacing; outer Y columns stay fixed. Depth samples use 1 ms force windows. Regular is a deterministic control; seeded statistics use five layouts, repeats are excluded.",
            contact_model="Particle sphere, radius half its sampling pitch. Spatial study refines particle sampling only. Fixed centered knife and grid, pure elastic coupon, unchanged clamps and total material mass.",
            parts="Signed work by the moving knife. Front normal is classified geometrically ahead of the edge, other normal includes all remaining normals. Friction is its axial contribution to tool work. Cap adjustment is the signed difference after clipping. These four terms sum to external downstroke work; none is an independent fracture-energy measurement.",
            quadrature="Intact mode only. Fixed contact samples move on the material grid. Their volume weights enter the existing penalty and friction laws without adding mass or another contact force. Contact seed and pitch controls vary these samples alone.",
        ),
        runs=rows,
        same_path_recut=recut_results,
        spread=summaries,
        area_check=audit(block, knife_geometry(ROOT)[2], SPACINGS, SEEDS),
        area_scope="Undeformed reference coupon, mid-strip projected XZ area along a single vertically translating knife. A historical minimum suppresses repeated area. In the full-area runs the budget caps the existing directional impulse; extra area alone adds no force. The area geometry omits material deformation and natural fracture.",
    )
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Archived",
        sum(map(len, rows.values())) + 1,
        "solver runs and",
        len(result["area_check"]),
        "area checks",
    )


if __name__ == "__main__":
    main()
