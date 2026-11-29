"""Reproduce the single-cut paper-method trials and plot their measured wrenches."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (11, 23, 37, 53, 71, 7, 13, 17, 19, 29, 31, 41, 43, 47, 59, 61, 67, 73, 79, 83)


def cases():
    yield "air", "air", []
    yield "half", "half", []
    yield "full-regular", "full", []
    yield "indent-regular", "indent", []
    for mode in ("full", "indent"):
        for seed in SEEDS:
            yield f"{mode}-{seed}", mode, ["--sample-seed", str(seed)]
    for mode in ("full", "indent"):
        yield (
            f"{mode}-refined",
            mode,
            [
                "--spacing",
                ".00025",
                "--grid-mm",
                ".5",
                "--dt",
                ".00000125",
                "--sample-seed",
                "11",
                "--anchor-mm",
                "6",
            ],
        )
        yield f"{mode}-half-dt", mode, ["--dt", ".0000025", "--sample-seed", "11"]
    yield (
        "work-full-refined",
        "full",
        [
            "--spacing",
            ".00025",
            "--grid-mm",
            ".5",
            "--dt",
            ".00000125",
            "--sample-seed",
            "11",
            "--contact-work-audit",
        ],
    )
    yield "repeat-11", "full", ["--sample-seed", "11"]
    for mode in ("indent", "full"):
        yield f"work-{mode}-11", mode, ["--sample-seed", "11", "--contact-work-audit"]
    yield (
        "work-full-uncapped-11",
        "full",
        ["--sample-seed", "11", "--contact-work-audit", "--no-work-gate"],
    )
    yield "work-full-regular", "full", ["--contact-work-audit"]
    yield "frictionless-indent", "indent", ["--sample-seed", "11", "--friction", "0"]


def run(args):
    for name, mode, opts in cases():
        if args.only and name not in args.only:
            continue
        folder = args.runs / name
        folder.mkdir(parents=True, exist_ok=True)
        if not args.resume or not (folder / "result.json").is_file():
            print(name, flush=True)
            # ±6 mm is the first clamped node on the original 2 mm grid and
            # the same physical row on the finer grid.
            command = [
                sys.executable,
                str(ROOT / "cut_physics_trial.py"),
                mode,
                "--blademaster",
                "--anchor-mm",
                "6",
                "--out",
                str(folder),
                *opts,
            ]
            if name in ("air", "full-11", "indent-regular", "repeat-11"):
                command.append("--contact-samples")
            with (folder / "run.log").open("w") as f:
                subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
        if name in ("half", "full-regular", "full-11", "full-refined") and (
            not args.resume or not (folder / "piece_probe.json").is_file()
        ):
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/cut_physics/piece_probe.py"),
                    str(folder),
                ],
                check=True,
            )


def report(runs, out):
    rows, curves, probes = {}, {}, {}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "wrench.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "phase",
                "depth_mm",
                "time_s",
                "Fx_N",
                "Fy_N",
                "Fz_N",
                "Mx_Nm",
                "My_Nm",
                "Mz_Nm",
            ]
        )
        for name, mode, opts in cases():
            folder = runs / name
            d = json.loads((folder / "result.json").read_text())
            assert d["case"] == mode and "blademaster" in d
            wanted_seed = (
                int(opts[opts.index("--sample-seed") + 1])
                if "--sample-seed" in opts
                else None
            )
            assert d["sample_seed"] == wanted_seed
            assert np.isclose(d["anchor_abs_y_m"], 0.006) and d["keff_J_m2"] == 80
            assert np.isclose(
                d["grid_spacing_m"] * 1000, 0.5 if name.endswith("-refined") else 2
            )
            assert np.isclose(
                d["spacing_m"] * 1000, 0.25 if name.endswith("-refined") else 1
            )
            assert np.isclose(
                d["dt_s"] * 1e6,
                1.25
                if name.endswith("-refined")
                else (2.5 if name.endswith("-half-dt") else 5),
            )
            assert d["knife_friction"] == (0 if name == "frictionless-indent" else 0.03)
            assert ("accepted_contact_work_mJ" in d) == ("--contact-work-audit" in opts)
            t = np.genfromtxt(folder / "wrench.csv", names=True, delimiter=",")
            with np.load(folder / "substeps.npz") as sub:
                end = d["phase_end_steps"]["down"]
                assert np.isfinite(sub["energy"]).all() and d["min_J"] > 0
                np.testing.assert_allclose(
                    sub["tool_work"][:end].sum(dtype=float) * 1000,
                    d["downstroke_work_mJ"],
                )
                np.testing.assert_allclose(
                    sub["axial_parts"].sum(axis=1),
                    sub["force_impulse"][:, 2],
                    atol=1e-9,
                )
                ends = np.rint(t["time_s"] / d["dt_s"]).astype(int)
                starts = np.r_[0, ends[:-1]]
                duration = (ends - starts) * d["dt_s"]
                for key, prefix, unit in (
                    ("force_impulse", "F", "N"),
                    ("moment_impulse", "M", "Nm"),
                ):
                    integrated = (
                        np.add.reduceat(sub[key].astype(float), starts, axis=0)
                        / duration[:, None]
                    )
                    reported = np.column_stack(
                        [t[f"{prefix}{axis}_{unit}"] for axis in "xyz"]
                    )
                    np.testing.assert_allclose(
                        integrated, reported, rtol=1e-6, atol=1e-8
                    )
                if name == "air":
                    assert (
                        not sub["force_impulse"].any()
                        and not sub["moment_impulse"].any()
                    )
            assert d["work_gate_active"] == (
                mode in ("half", "full") and "--no-work-gate" not in opts
            )
            mask = t["time_s"] <= end * d["dt_s"] + 1e-12
            curves[name] = t[mask]
            for i, row in enumerate(t):
                writer.writerow(
                    [
                        name,
                        "down" if mask[i] else "up",
                        *[
                            float(row[k])
                            for k in (
                                "depth_mm",
                                "time_s",
                                "Fx_N",
                                "Fy_N",
                                "Fz_N",
                                "Mx_Nm",
                                "My_Nm",
                                "Mz_Nm",
                            )
                        ],
                    ]
                )
            rows[name] = {
                k: d[k]
                for k in (
                    "sample_seed",
                    "spacing_m",
                    "grid_spacing_m",
                    "dt_s",
                    "normal_impulse_scale",
                    "downstroke_work_mJ",
                    "cycle_work_mJ",
                    "peak_window_Fz_N",
                    "My_at_Fz_peak_Nm",
                    "min_J",
                    "max_momentum_error_Ns",
                    "segment_entries",
                    "max_inside_particles",
                    "minimum_center_clearance_mm",
                    "threshold_reached",
                    "cumulative_gate_work_mJ",
                    "blademaster",
                )
            }
            if "accepted_contact_work_mJ" in d:
                rows[name]["accepted_contact_work_mJ"] = d["accepted_contact_work_mJ"]
            rows[name]["final_mechanical_energy_mJ"] = (
                float(t["kinetic_J"][-1] + t["strain_J"][-1]) * 1000
            )
            if (folder / "piece_probe.json").exists():
                probes[name] = json.loads((folder / "piece_probe.json").read_text())
                assert probes[name]["physics_profile"] == "blademaster-single-cut"
    assert set(probes) == {"half", "full-regular", "full-11", "full-refined"}
    assert all(
        p["load_selection"] == "right connected piece" and p["components"] == 2
        for n, p in probes.items()
        if n.startswith("full")
    )
    assert probes["half"]["components"] == 1
    assert rows["frictionless-indent"]["blademaster"]["signed_tangential_work_mJ"] == [
        0,
        0,
    ]
    for n in ("full-11", "full-regular", "full-refined"):
        open_push = probes[n]["already_open_push"]
        assert open_push["normal_contact_Ns"] == [0, 0]
        assert (
            abs(open_push["left_extra_mm"]) < 0.001
            and open_push["right_extra_mm"] > 0.28
        )
        assert all(phase["stable_side"] for phase in probes[n]["loaded"])
    groups = {}
    previous = json.loads((ROOT / "records/coupon-sampling/results.json").read_text())
    paired = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for mode, ax in zip(("indent", "full"), axes):
        base = curves[f"{mode}-11"]
        names = [f"{mode}-{seed}" for seed in SEEDS]
        forces = np.stack([curves[n]["Fz_N"] for n in names])
        work = [rows[n]["downstroke_work_mJ"] for n in names]
        for n in names:
            np.testing.assert_allclose(curves[n]["depth_mm"], base["depth_mm"])
        for j, force in enumerate(forces):
            ax.plot(
                base["depth_mm"],
                force,
                color="#8e9cab",
                lw=0.75,
                alpha=0.5,
                label="20 individual runs" if j == 0 else None,
            )
        ax.plot(
            base["depth_mm"], forces.mean(0), color="#186869", label="Mean of 20", lw=2
        )
        for suffix, label, color in (
            ("regular", "Regular layout", "#c65e21"),
            ("refined", "Refined grid and particles", "#493b8d"),
        ):
            curve = curves[f"{mode}-{suffix}"]
            ax.plot(curve["depth_mm"], curve["Fz_N"], color=color, lw=1.4, label=label)
        matching = [
            f"{mode}-regular",
            *[f"{mode}-{s}" for s in previous["protocol"]["seeds"]],
        ]
        old = previous["spread"]["1"][mode + "-all"]
        paired[mode] = dict(
            layouts=matching,
            previous_max_same_depth_spread_N=old["max_same_depth_spread_N"],
            current_max_same_depth_spread_N=float(
                np.ptp([curves[n]["Fz_N"] for n in matching], axis=0).max()
            ),
            previous_work_range_mJ=[old["min_mJ"], old["max_mJ"]],
            current_work_range_mJ=[
                min(rows[n]["downstroke_work_mJ"] for n in matching),
                max(rows[n]["downstroke_work_mJ"] for n in matching),
            ],
        )
        spread = np.ptp(forces, axis=0)
        groups[mode] = dict(
            layouts=len(names),
            work_range_mJ=[min(work), max(work)],
            mean_work_mJ=np.mean(work),
            max_same_depth_force_range_N=float(spread.max()),
            depth_of_max_spread_mm=float(base["depth_mm"][spread.argmax()]),
            runs_with_center_entry=sum(rows[n]["segment_entries"] > 0 for n in names),
            min_center_gap_mm=min(
                rows[n]["minimum_center_clearance_mm"] for n in names
            ),
        )
        ax.set(
            xlabel="Depth below undeformed top (mm)",
            ylabel="Axial reaction (N)",
            title="Intact indentation" if mode == "indent" else "Through cut",
            xlim=(0, None),
        )
        ax.grid(alpha=0.18)
    axes[0].legend(fontsize=8)
    fig.savefig(out / "forces.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, names, field, title in [
        (
            axes[0],
            ["half", "full-regular", "full-11", "full-refined"],
            "delta_out_mm",
            "First push after withdrawal · 12 ms",
        ),
        (
            axes[1],
            ["full-regular", "full-11", "full-refined"],
            "already_open_push",
            "Second outward push · 6 ms",
        ),
    ]:
        x = np.arange(len(names))
        for j, (side, color) in enumerate([("left", "#8996a2"), ("right", "#167472")]):
            key = side if field == "delta_out_mm" else side + "_extra_mm"
            ax.bar(
                x + (j - 0.5) * 0.32,
                [probes[n][field][key] for n in names],
                0.32,
                color=color,
                label=side.capitalize(),
            )
        labels = {
            "half": "Half cut",
            "full-regular": "Full cut\nregular layout",
            "full-11": "Full cut\nlayout 11",
            "full-refined": "Full cut\nrefined",
        }
        ax.set_xticks(x, [labels[n] for n in names])
        ax.set(title=title, ylabel="Extra motion vs. unloaded replay (mm)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.legend()
    fig.savefig(out / "piece-motion.png", dpi=160)
    plt.close(fig)
    (out / "results.json").write_text(
        json.dumps(
            dict(
                groups=groups,
                matched_previous_coupon=paired,
                cases=rows,
                piece_probes=probes,
                repeat_max_axial_difference_N=float(
                    np.max(
                        np.abs(curves["repeat-11"]["Fz_N"] - curves["full-11"]["Fz_N"])
                    )
                ),
                scope="Single vertical cut in a clamped elastic cucumber-pulp coupon. Paper equations, project material, tool, fixture, contact parameters and particle sampling. No matched real measurement.",
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT / "outputs/blademaster")
    p.add_argument("--out", type=Path, default=ROOT / "records/blademaster-coupon")
    p.add_argument("--only", nargs="+", choices=[n for n, _, _ in cases()])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        args.out.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out) as staging:
            report(args.runs, Path(staging))
            for f in Path(staging).iterdir():
                f.replace(args.out / f.name)
    else:
        run(args)
