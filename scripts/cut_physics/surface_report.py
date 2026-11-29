"""Archive the intact face-area indentation study from its solver traces."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from surface_check import checks, knife_geometry, coupon_top
from surface_study import DENSE_PROBES, cases
from sampling_study import ROOT, SEEDS, SPACINGS


def read_case(folder, spec, writer):
    name, h, seed, pitch, sseed, opts = spec
    r = json.loads((folder / "result.json").read_text())
    model = r["surface_contact"]
    assert (
        r["sample_seed"] == seed
        and model["seed"] == sseed
        and np.isclose(r["spacing_m"], h / 1000)
    )
    assert r["case"] == opts.get("case", "indent") and not r["work_gate_active"]
    assert np.isclose(r["dt_s"] * 1e6, opts.get("dt", 5e-6) * 1e6)
    assert np.isclose(r["knife_friction"], opts.get("friction", 0.03))
    assert np.isclose(r["lateral_mm"], opts.get("lateral_mm", 0))
    assert np.isclose(r["grid_spacing_m"] * 1000, opts.get("grid_mm", 2))
    assert model["pitch_mm"] == pitch and model["pressure_Pa_m"] == opts.get(
        "surface_pressure", 1e13
    )
    assert np.isclose(r["anchor_abs_y_m"] * 1000, opts.get("anchor_mm", 5))
    win = np.genfromtxt(folder / "wrench.csv", names=True, delimiter=",")
    if r["case"] == "indent":
        np.testing.assert_allclose(
            win["depth_mm"].max(), opts.get("indent_mm", 1.1), atol=1e-6
        )
    with (
        np.load(folder / "substeps.npz") as t,
        np.load(folder / "surface.npz") as surface,
    ):
        ends = np.rint(win["time_s"] / r["dt_s"]).astype(int)
        starts = np.r_[0, ends[:-1]]
        duration = (ends - starts) * r["dt_s"]
        f = (
            np.add.reduceat(t["force_impulse"].astype(float), starts, axis=0)
            / duration[:, None]
        )
        m = (
            np.add.reduceat(t["moment_impulse"].astype(float), starts, axis=0)
            / duration[:, None]
        )
        for i, axis in enumerate("xyz"):
            np.testing.assert_allclose(f[:, i], win[f"F{axis}_N"], rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(
                m[:, i], win[f"M{axis}_Nm"], rtol=2e-5, atol=2e-7
            )
        if name == "air":
            assert not t["force_impulse"].any() and not t["moment_impulse"].any()
        force_parts = t["axial_parts"].sum(1, dtype=float)
        np.testing.assert_allclose(
            force_parts, t["force_impulse"][:, 2], rtol=5e-5, atol=1e-10
        )
        net = np.cumsum(t["tool_work"], dtype=float)
        slip = np.cumsum(t["friction_loss"], dtype=float)
        residual = (
            net - slip - t["energy"].sum(1, dtype=float) - surface["penalty_energy"]
        )
        assert np.isfinite(residual).all() and not surface["invalid"].any()
        assert (
            np.min(t["friction_loss"]) >= -1e-12
            and np.min(surface["friction_split_loss"]) >= -1e-12
        )
        down = r["phase_end_steps"]["down"]
        np.testing.assert_allclose(net[down - 1] * 1e3, r["downstroke_work_mJ"])
        np.testing.assert_allclose(
            r["segment_clearance_lower_bound_mm"], t["min_segment_bound"].min() * 1e3
        )
        assert (
            r["segment_entries"] == t["crossings"].sum()
            and r["inside_particle_steps"] == t["inside"].sum()
        )
        for i, end in enumerate(ends):
            writer.writerow(
                [
                    name,
                    "in" if end <= down else "out",
                    f"{win['time_s'][i]:.7f}",
                    f"{win['depth_mm'][i]:.6f}",
                    *[
                        f"{val:.9g}"
                        for val in [
                            *f[i],
                            *m[i],
                            net[end - 1] * 1e3,
                            slip[end - 1] * 1e3,
                            surface["contact_area"][end - 1] * 1e6,
                        ]
                    ],
                ]
            )
        row = dict(
            max_commanded_depth_mm=float(win["depth_mm"].max()),
            material_spacing_mm=h,
            material_seed=seed,
            surface_pitch_mm=pitch,
            surface_seed=sseed,
            pressure_Pa_per_m=model["pressure_Pa_m"],
            grid_mm=1000 * r["grid_spacing_m"],
            dt_us=r["dt_s"] * 1e6,
            friction=r["knife_friction"],
            lateral_mm=r["lateral_mm"],
            work_mJ=r["downstroke_work_mJ"],
            peak_Fz_N=r["peak_window_Fz_N"],
            net_cycle_work_mJ=net[-1] * 1e3,
            accepted_slip_loss_mJ=slip[-1] * 1e3,
            intermediate_friction_update_loss_mJ=surface["friction_split_loss"].sum(
                dtype=float
            )
            * 1e3,
            final_energy_residual_mJ=residual[-1] * 1e3,
            max_abs_energy_residual_mJ=np.abs(residual).max() * 1e3,
            peak_contact_energy_mJ=surface["penalty_energy"].max() * 1e3,
            minimum_volume_ratio=r["min_J"],
            momentum_residual_Ns=r["max_momentum_error_Ns"],
            center_entries=r["segment_entries"],
            inside_particle_steps=r["inside_particle_steps"],
            time_with_any_center_inside_ms=np.count_nonzero(t["inside"])
            * r["dt_s"]
            * 1e3,
            minimum_center_gap_mm=r["minimum_center_clearance_mm"],
            segment_lower_bound_mm=r["segment_clearance_lower_bound_mm"],
            max_normal_overlap_mm=model["max_normal_overlap_mm"],
            peak_area_mm2=model["max_area_mm2"],
            max_abs_overlap_moment_correction_Nm=np.max(
                np.abs(
                    np.add.reduceat(
                        surface["moment_shift"].astype(float), starts, axis=0
                    )
                    / duration[:, None]
                )
            ),
            point_samples=r.get("reintegration_samples", 0),
            force_reintegration_error_Ns=r.get("max_reintegration_error_force_Ns"),
            torque_reintegration_error_Nms=r.get("max_reintegration_error_torque_Nms"),
        )
    return row, win[ends <= down]


def compare(names, rows, curves):
    work = np.array([rows[n]["work_mJ"] for n in names])
    for n in names[1:]:
        np.testing.assert_allclose(
            curves[n]["depth_mm"], curves[names[0]]["depth_mm"], atol=1e-6
        )
    forces = np.stack([curves[n]["Fz_N"] for n in names])
    spread = np.ptp(forces, axis=0)
    return dict(
        n=len(names),
        min_mJ=work.min(),
        max_mJ=work.max(),
        range_over_mean_percent=100 * np.ptp(work) / work.mean(),
        max_same_depth_delta_Fz_N=spread.max(),
        depth_of_max_delta_mm=curves[names[0]]["depth_mm"][spread.argmax()],
        entries=sum(rows[n]["center_entries"] for n in names),
        min_segment_bound_mm=min(rows[n]["segment_lower_bound_mm"] for n in names),
    )


def figure(out, rows, curves, old):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    colors = ["#2a3140", "#077960", "#267baa", "#b05a20", "#7b568d", "#888042"]
    for i, h in enumerate(SPACINGS):
        for k, seed in enumerate([None, *SEEDS]):
            prev = "regular" if seed is None else f"seed-{seed}"
            current = f"h{h:g}-m{seed or 0}"
            recon = current if not seed else f"h{h:g}-m11-s{seed}"
            if seed is None:
                recon = f"h{h:g}-m11"
            pick = (
                (old["material_spacing_mm"] == h)
                & (old["protocol"] == "indent")
                & (old["layout"] == prev)
            )
            axes[0, i].plot(
                old["depth_mm"][pick], old["Fz_N"][pick], color=colors[k], lw=1
            )
            axes[1, i].plot(
                curves[current]["depth_mm"],
                curves[current]["Fz_N"],
                color=colors[k],
                lw=1,
            )
            axes[1, i].plot(
                curves[recon]["depth_mm"],
                curves[recon]["Fz_N"],
                color=colors[k],
                lw=1,
                ls="--",
            )
        axes[0, i].set_title(f"{h:g} mm material spacing")
    for ax in axes.flat:
        ax.set(
            xlabel="Indentation depth (mm)",
            ylabel="Vertical reaction (N)",
            xlim=(-0.05, 1.1),
            ylim=(-0.06, 4),
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Identical centered stroke · top: archived particle contact · bottom: integrated surface contact\nSolid: vary material points · dashed: vary surface triangles with material seed 11"
    )
    fig.savefig(out / "indentation-curves.png", dpi=160)
    plt.close(fig)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    probes = [
        "pressure1e+10",
        "pressure1e+11",
        "pressure1e+12",
        "pressure3e+12",
        "h0.5-m11",
        "pressure3e+13",
    ]
    x = [rows[n]["pressure_Pa_per_m"] for n in probes]
    for ax, y, label in [
        (a, "work_mJ", "Insertion work (mJ)"),
        (b, "segment_lower_bound_mm", "Particle clearance lower bound (mm)"),
    ]:
        ax.semilogx(x, [rows[n][y] for n in probes], "o-", color="#177c7a")
        ax.set(xlabel="Normal contact stiffness (Pa/m)", ylabel=label)
        ax.grid(alpha=0.18)
    b.axhline(0, lw=1, color="#a14739")
    fig.suptitle(
        "Contact stiffness sensitivity · same material, geometry and trajectory"
    )
    fig.savefig(out / "stiffness-and-clearance.png", dpi=160)
    plt.close(fig)


def resolution_figure(out, rows, runs, rejected):
    fig, (work, gap, shallow) = plt.subplots(
        1, 3, figsize=(15, 4.6), layout="constrained"
    )
    for label, names in [
        ("0.50 mm particles", ["grid2-dt1.25", "grid1-dt1.25", "grid0.75-dt1.25"]),
        ("0.25 mm particles", ["dense-grid1", "dense-grid0.5"]),
    ]:
        work.plot(
            [rows[n]["grid_mm"] for n in names],
            [rows[n]["work_mJ"] for n in names],
            "o-",
            label=label,
        )
    work.set(
        xlabel="Grid spacing (mm)",
        ylabel="Insertion work (mJ)",
        title="Same stroke, time step and support nodes",
    )
    work.legend()
    for name, label in [
        ("dense-grid0.5", "0.50 mm, nominal"),
        ("dense-fine-surface", "0.25 mm, nominal"),
        ("dense-stiffer", "0.50 mm, 3× stiffness"),
        ("dense-fine-stiffer", "0.25 mm, 3× stiffness"),
    ]:
        if name in rejected:
            gap.axvline(
                rejected[name]["first_invalid_time_ms"],
                color="#9d5b35" if "stiffer" not in name else "#735a97",
                ls=":",
                alpha=0.75,
                label=f"{label}: geometry limit",
            )
            continue
        with np.load(runs / name / "substeps.npz") as t:
            clearance = t["min_center_gap"] * 1e6
            time = np.arange(1, len(clearance) + 1) * rows[name]["dt_us"] * 1e-3
            # Reduce each short window by its minimum to retain brief entries.
            starts = np.arange(0, len(clearance), 100)
            gap.plot(time[starts], np.minimum.reduceat(clearance, starts), label=label)
    gap.axhline(0, color="black", lw=0.9)
    gap.set(
        xlabel="Time (ms)",
        ylabel="Minimum particle-center gap (µm)",
        title="Dense coupon · surface pitch and stiffness",
        xlim=(27, 57),
        ylim=(-12, 55),
    )
    gap.legend(fontsize=8)
    for pitch in (0.25, 0.5):
        name = f"dense-shallow-p{pitch:g}"
        wrench = np.genfromtxt(runs / name / "wrench.csv", names=True, delimiter=",")
        shallow.plot(
            wrench["time_s"] * 1000, wrench["Fz_N"], label=f"{pitch:g} mm surface"
        )
    shallow.set(
        xlabel="Time (ms)",
        ylabel="Vertical reaction (N)",
        title="0.8 mm indentation and full withdrawal",
    )
    shallow.legend(fontsize=8)
    for ax in (work, gap, shallow):
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "grid-and-penetration.png", dpi=160)
    plt.close(fig)


def section_figure(out, folder):
    import trimesh
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    d = json.loads((folder / "result.json").read_text())
    with np.load(folder / "states.npz") as states:
        top = states["contact_top_down"]
        points = states["x_down"]
        rest = states["rest"]
    sensor = d["surface_contact"]
    _, faces = coupon_top(sensor["pitch_mm"] * 0.001, sensor["seed"])
    knife_vertices, knife_faces, _ = knife_geometry(ROOT)
    with np.load(folder / "substeps.npz") as raw:
        index = d["phase_end_steps"]["down"] - 1
        height, velocity = raw["action"][index, :2]
    knife_vertices[:, 2] += height + velocity * d["dt_s"]
    blade = trimesh.Trimesh(knife_vertices, knife_faces, process=False)
    skin = trimesh.Trimesh(top, faces, process=False)
    x = 0.00025
    blade_path = blade.section([1, 0, 0], [x, 0, 0])
    polygons = [path[:, 1:] * 1000 for path in blade_path.discrete]
    lines = (
        trimesh.intersections.mesh_plane(skin, [1, 0, 0], [x, 0, 0])[:, :, 1:] * 1000
    )
    # Show the deformed material row that initially occupied this X slice.
    dots = points[np.isclose(rest[:, 0], x), 1:] * 1000
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax in (left, right):
        for shape in polygons:
            ax.add_patch(
                Polygon(shape, facecolor="#e3a960", edgecolor="#85441b", linewidth=1.5)
            )
        ax.add_collection(LineCollection(lines, colors="#006d65", linewidths=2))
        ax.scatter(dots[:, 0], dots[:, 1], s=12, c="#338777", alpha=0.8)
        ax.axhline(6, color="#77818b", lw=0.8, ls="--")
        ax.set(aspect="equal", xlabel="Transverse position (mm)", ylabel="Height (mm)")
    left.set(xlim=(-3.2, 3.2), ylim=(2.3, 7), title="Loaded coupon")
    right.set(
        xlim=(-0.45, 0.45), ylim=(4.45, 5.55), title="Knife tip and deformed surface"
    )
    fig.suptitle(
        "1.1 mm indentation · orange: blade · green line: upper surface · dots: material centers"
    )
    fig.savefig(out / "loaded-section.png", dpi=160)
    plt.close(fig)


def generate(runs, out):
    rows, curves, rejected = {}, {}, {}
    with (out / "force-depth.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "case phase time_s depth_mm Fx_N Fy_N Fz_N Mx_Nm My_Nm Mz_Nm cumulative_external_mJ cumulative_slip_mJ instantaneous_area_mm2".split()
        )
        for spec in cases():
            name = spec[0]
            rejection = runs / name / "surface-domain.json"
            if rejection.is_file():
                detail = json.loads(rejection.read_text())
                assert (
                    name in DENSE_PROBES
                    and detail["status"] == "outside_surface_contact_domain"
                )
                assert detail["invalid_substeps"] > 0
                assert (
                    detail["max_folded_faces"] + detail["max_out_of_bounds_faces"] > 0
                )
                assert (detail["pitch_mm"], detail["pressure_Pa_m"]) == DENSE_PROBES[
                    name
                ]
                rejected[name] = detail
                continue
            rows[name], curves[name] = read_case(runs / name, spec, w)
    groups = {}
    for h in SPACINGS:
        groups[f"{h:g}mm_vary_material"] = compare(
            [f"h{h:g}-m{n or 0}" for n in [None, *SEEDS]], rows, curves
        )
        groups[f"{h:g}mm_vary_surface"] = compare(
            [f"h{h:g}-m11"] + [f"h{h:g}-m11-s{n}" for n in SEEDS], rows, curves
        )
    groups["held_out_offset"] = compare(["holdout-s0", "holdout-s307"], rows, curves)
    groups["dense_shallow_surface_pitches"] = compare(
        ["dense-shallow-p0.5", "dense-shallow-p0.25"], rows, curves
    )
    assert (
        rows["air"]["work_mJ"]
        == rows["air"]["peak_Fz_N"]
        == rows["air"]["peak_area_mm2"]
        == 0
    )
    assert rows["no-friction"]["accepted_slip_loss_mJ"] == 0
    # Change the reference point only. M_new = M_old - (r_new-r_old) x F.
    base = curves["h0.5-m11"]
    mirror = curves["wrist-mirror"]
    e = np.abs(mirror["My_Nm"] - (base["My_Nm"] - 0.2 * base["Fz_N"])).max()
    metrics = dict(
        geometry=checks(),
        groups=groups,
        cases=rows,
        rejected_geometry_probes=rejected,
        wrist_reference_max_My_difference_Nm=e,
        scope="Intact height-field top, fixed vertical stroke, purely elastic coupon. Linear normal pressure, pressure-area quadrature on clipped downward-facing blade triangles. Force and torque referenced on the blade. Slide work uses accepted grid-point trajectories. Intermediate grid kinetic-energy decrement is diagnostic only. The stored penalty energy is evaluated at the start and body energy at the end of each substep.",
        archive="Point-contact and volume-contact sampling controls are records/coupon-sampling.",
    )
    old = np.genfromtxt(
        ROOT / "records/coupon-sampling/force-depth.csv",
        names=True,
        delimiter=",",
        dtype=None,
        encoding="utf-8",
    )
    figure(out, rows, curves, old)
    resolution_figure(out, rows, runs, rejected)
    section_figure(out, runs / "repeat")
    (out / "results.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Verified",
        len(rows),
        "complete loading/unloading runs;",
        len(rejected),
        "outside the geometry domain.",
        groups,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "outputs/surface-indentation")
    p.add_argument("--out", type=Path, default=ROOT / "records/surface-indentation")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        generate(args.runs, Path(tmp))
        for f in Path(tmp).iterdir():
            f.replace(args.out / f.name)


if __name__ == "__main__":
    main()
