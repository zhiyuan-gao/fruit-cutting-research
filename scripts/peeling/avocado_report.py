"""Summarize replay-matched accuracy and kernel timings for the avocado audit."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def measure_variant(path, reference):
    run = read(path / "result.json")
    differences = []
    for file in sorted(path.glob("trial-*.npz")):
        with np.load(file) as trial:
            dr = (trial["x"] - reference["x"]).astype(float) * 1000

            def relative(key):
                return float(
                    np.linalg.norm(trial[key] - reference[key])
                    / np.linalg.norm(reference[key])
                )

            differences.append(
                dict(
                    force_relative_l2=relative("force"),
                    torque_relative_l2=relative("torque"),
                    particle_rms_mm=float(np.sqrt(np.square(dr).sum(1).mean())),
                    particle_max_mm=float(np.linalg.norm(dr, axis=1).max()),
                    min_J=float(trial["min_J"].min()),
                    different_bond_states=int(
                        np.sum((trial["broken"] > 0) != (reference["broken"] > 0))
                    ),
                    knife_entries=int(trial["crossings"].sum()),
                    inside_particle_steps=int(trial["inside"].sum()),
                )
            )
    return dict(**run, differences=differences)


def main(source, output):
    output.mkdir(parents=True, exist_ok=True)
    report = dict()
    for folder in ("2us", "1us"):
        results = source / folder
        report[folder] = read(results / "summary.json")
    control = read(source / "controls/controls.json")
    report["branches"] = control["controls"]
    report["point_history"] = control["prehistory"]
    replay = read(source / "archive-cells.json")
    previous = None
    for frame in replay["frames"]:
        if frame["inverted_tets"]:
            report["first_archived_geometric_fold"] = dict(
                previous=previous, observed=frame
            )
            break
        previous = frame
    perf = {}
    for file in sorted(source.glob("*/result.json")):
        data = read(file)
        if "first_tick" not in data:
            continue
        tick = data["first_tick"]
        base = source / (
            "bench-standard" if tick == 120000 else f"perf-{tick}-standard"
        )
        with np.load(base / "trial-0.npz") as ref:
            perf.setdefault(str(tick), {})[data["variant"]] = measure_variant(
                file.parent, ref
            )
    report["benchmarks"] = perf
    (output / "measurements.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.6), layout="constrained")
    for folder, color in [("2us", "#a34a34"), ("1us", "#1d7081")]:
        dt = report[folder]["dt_us"] * 1e-6
        with np.load(source / folder / "trace.npz") as a:
            j = a["min_j"]
            n = round(0.001 / dt)
            spans = np.arange(0, len(j), n)
            axes[0].plot(
                (spans + 1) * dt,
                np.minimum.reduceat(j, spans),
                label=f"{folder[0]} microsecond",
                color=color,
            )
    for name, label, style in [
        ("standard", "Reference", "-"),
        ("repeat", "Reference repeat", ":"),
        ("fixed_grid_assignment", "Fixed grid assignment", "-."),
        ("no_knife_force", "No blade contact force", "--"),
        ("no_gravity", "No gravity", "-."),
        ("hold_tool", "Stationary blade", "-"),
    ]:
        b = next((b for b in control["controls"] if b["name"] == name), None)
        if b is None:
            continue
        history = [
            v
            for v in b["history"]
            if b["first_bad_s"] is None or v["t_s"] <= b["first_bad_s"] + 0.001
        ]
        axes[1].plot(
            [v["t_s"] * 1000 for v in history],
            [v["J"] for v in history],
            style,
            label=label,
        )
    for ax in axes:
        ax.axhline(0, color="#525252", lw=0.8)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].axvline(0.56, color="#777", ls=":", lw=1)
    axes[0].set(
        xlabel="Time from start of stroke (s), withdrawal begins at 0.56 s",
        ylabel="Minimum volume ratio J",
        title="Minimum over all material points, in 1 ms bins",
    )
    axes[1].set(
        xlabel="Time from start of stroke (ms)",
        ylabel="Volume ratio J at reference point",
        title="Same-state controls on the first point to invert in the 2 microsecond run",
    )
    fig.savefig(output / "inversion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.source, a.output)
