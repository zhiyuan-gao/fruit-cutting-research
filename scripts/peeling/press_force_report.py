"""Check where vertical knife impulse goes during the matched cucumber press trials."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.spatial.transform import Rotation

from fruit_setup import ROOT
from section import bevel_section

NAMES = {
    "baseline": "原设置",
    "baseline-map": "原设置复跑",
    "soft-contact": "刀面接触系数降至 ¼",
    "side-support": "底面中央留空",
    "precut": "预先分开主片",
    "raised-spine": "刀背抬至 24°",
    "deeper-support": "试块加深至 24 mm",
    "end-entry": "从试块端面进刀",
}
CHANNELS = [
    "edge_normal",
    "rear_normal",
    "ahead_normal",
    "outside_edge_span_normal",
    "friction",
    "work_gate",
    "existing_overlap_normal",
    "approach_normal",
    "fixture_on_material",
    "upstream_of_entry",
    "entry_ramp_material",
    "rest_of_material",
]
START, END = 0.150, 0.280


def report(base, archive, out):
    out.mkdir(exist_ok=True, parents=True)
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    fig, (force_ax, section_ax) = plt.subplots(
        1, 2, figsize=(12, 4.7), layout="constrained"
    )
    summary, csv_rows = {}, []
    with np.load(archive / "3.8/trajectory.npz") as a:
        ref_t, ref_x, ref_q = a["pose_s"], a["origins"], a["rot"]
        ref_rest = a["rest"]
    for name, label in NAMES.items():
        directory = base / name
        if not (directory / "result.json").exists():
            continue
        m = json.loads((directory / "result.json").read_text())
        with np.load(directory / "trajectory.npz") as data:
            t = data["window_end_s"]
            parts = data["window_press_N"]
            fy = data["window_wrench"][:, 1]
            starts = np.r_[0.0, t[:-1]]
            # Failures may contain a final partial bin; retain only complete bins before a fault.
            cutoff = (
                t[-1]
                if not m["stop_reason"]
                else (m["stop_reason"]["first_step"] - 1) * m["dt_s"]
            )
            valid = (t <= cutoff + 1e-9) & np.isclose(t - starts, 0.005, atol=1e-8)
            np.testing.assert_allclose(parts[:, :6].sum(axis=1), fy, atol=3e-3)
            np.testing.assert_allclose(
                parts[:, :4].sum(axis=1), parts[:, 6:8].sum(axis=1), atol=3e-3
            )
            if parts.shape[1] == 12:
                np.testing.assert_allclose(parts[:, 9:].sum(axis=1), fy, atol=3e-3)
            offset = m.get("reference_time_offset_s", 0)
            pose_time = data["pose_s"] - offset
            pose_idx = np.clip(
                np.rint(pose_time / 0.005).astype(int), 0, len(ref_t) - 1
            )
            regular = np.isclose(pose_time, ref_t[pose_idx], atol=1e-8)
            if name == "end-entry":
                regular &= pose_time >= 0.14 - 1e-9
            np.testing.assert_allclose(
                data["origins"][regular], ref_x[pose_idx[regular]], atol=1e-10
            )
            if name != "raised-spine":
                np.testing.assert_allclose(
                    data["rot"][regular], ref_q[pose_idx[regular]], atol=1e-10
                )
            if name != "deeper-support":
                np.testing.assert_array_equal(data["rest"], ref_rest)
            instantaneous = (
                valid & (starts - offset >= START - 1e-9) & (t - offset <= END + 1e-9)
            )
            complete_window = bool(
                abs(np.sum((t - starts)[instantaneous]) - (END - START)) < 1e-8
            )
            rest = data["rest"]
            under = (
                (np.abs(rest[:, 0]) <= 0.00301)
                & (np.abs(rest[:, 2]) <= 0.00301)
                & (rest[:, 1] <= -0.006)
                & (rest[:, 1] >= -0.009)
            )
            near_bottom = (
                (np.abs(rest[:, 0]) <= 0.00301)
                & (np.abs(rest[:, 2]) <= 0.00301)
                & (rest[:, 1] < rest[:, 1].min() + 0.00201)
            )
            dy = (data["final_positions"][:, 1] - rest[:, 1]) * 1000
            row = dict(
                mode=name,
                full_comparison_window=complete_window,
                stopped_at_s=float(t[-1]),
                reference_time_offset_s=offset,
                stop_reason=m["stop_reason"],
                min_J=min(x["min_J"] for x in m["intervals"]),
                entries=sum(x["entries"] for x in m["intervals"]),
                initial_broken=m["initial_broken"],
                end_broken=m["intervals"][-1]["broken_total"],
                particles=m["particles"],
                wall_s=m["wall_time_s"],
                anchor_count=m["initial_anchored_nodes"],
                final_lower_flesh_median_dy_mm=float(np.median(dy[under])),
                final_bottom_median_dy_mm=float(np.median(dy[near_bottom])),
            )
            if complete_window:
                row["vertical_N"] = float(fy[instantaneous].mean())
                force = data["window_wrench"][instantaneous, :3]
                row["mean_absolute_vertical_N"] = float(np.abs(force[:, 1]).mean())
                row["mean_absolute_feed_component_N"] = float(
                    np.abs(force[:, 2]).mean()
                )
                row["mean_force_magnitude_N"] = float(
                    np.linalg.norm(force, axis=1).mean()
                )
                row["peak_5ms_resultant_N"] = float(np.linalg.norm(force, axis=1).max())
                row["mean_channels_N"] = dict(
                    zip(CHANNELS, parts[instantaneous].mean(axis=0).tolist())
                )
            for i in np.flatnonzero(valid):
                csv_rows.append([name, starts[i], t[i], fy[i], *parts[i]])
            if name != "baseline-map" and valid.any():
                force_ax.stairs(
                    fy[valid], np.r_[0.0, t[valid]] - offset, label=label, baseline=None
                )
            summary[name] = row
    phase_rows = {}
    for depth in ("3.8", "4.4"):
        with np.load(archive / depth / "trajectory.npz") as data:
            t = data["window_end_s"]
            fy = data["window_wrench"][:, 1]
            phase_rows[depth] = {}
            for name, a, b in [
                ("entry", 0.0, 0.135),
                ("middle", 0.135, 0.425),
                ("exit", 0.425, 0.560),
            ]:
                keep = (t > a + 1e-9) & (t <= b + 1e-9)
                phase_rows[depth][name] = float(fy[keep].mean())
    force_ax.axvspan(START, END, alpha=0.09, color="#4c733b")
    force_ax.set(
        title="同一刃尖刀路的竖直反力",
        xlabel="按原刀路轴向位置对齐的时间 (s)",
        ylabel="黄瓜对刀向上的力 (N)",
        xlim=(0, END),
    )
    force_ax.legend(fontsize=8)
    force_ax.grid(alpha=0.18)
    with np.load(ROOT / "outputs/peeling/feed-50/cucumber/motion.npz") as mesh:
        hull, _ = bevel_section(mesh["verts"], mesh["faces"], visible_length=0.025)
    mid = np.argmin(np.abs(ref_t - END))
    vertices = (Rotation.from_quat(ref_q[mid]).apply(hull) + ref_x[mid]) * 1000
    section_ax.fill(
        vertices[:, 2],
        vertices[:, 1],
        facecolor="#9fbac7",
        edgecolor="#486875",
        alpha=0.85,
        label="7° 刀具中央纵剖面",
    )
    angle_archive = base / "raised-spine" / "trajectory.npz"
    if angle_archive.exists():
        with np.load(angle_archive) as other:
            if np.isclose(other["pose_s"][-1], END):
                tilted = (
                    Rotation.from_quat(other["rot"][-1]).apply(hull)
                    + other["origins"][-1]
                ) * 1000
                closed = np.vstack((tilted, tilted[:1]))
                section_ax.plot(
                    closed[:, 2],
                    closed[:, 1],
                    color="#72588c",
                    lw=1.3,
                    ls=":",
                    label="24° 刀具轮廓",
                )
    section_ax.plot(
        ref_x[: mid + 1, 2] * 1000,
        ref_x[: mid + 1, 1] * 1000,
        color="#9b420e",
        lw=2,
        label="刃尖此前经过的位置",
    )
    # The matched CulinaryCut archive stores the interpolated initial fruit surface before sampling.
    with np.load(
        ROOT / "outputs/peeling/culinarycut-depth-50/3.8/trajectory.npz"
    ) as fruit:
        section_ax.plot(
            1000 * fruit["surface_z"],
            1000 * fruit["center_surface_y"],
            ls="--",
            color="#398360",
            label="变形前的瓜面",
        )
    z = 10.0
    intersections = [
        a[1] + (b[1] - a[1]) * (z - a[2]) / (b[2] - a[2])
        for a, b in zip(vertices, np.roll(vertices, 1, axis=0))
        if (a[2] < z) != (b[2] < z)
    ]
    previous_tip = float(
        np.interp(z, ref_x[: mid + 1, 2][::-1] * 1000, ref_x[: mid + 1, 1][::-1] * 1000)
    )
    underside = float(min(intersections))
    section_ax.vlines(z, underside, previous_tip, colors="#b0252e", lw=2.4)
    section_ax.text(
        z + 0.25,
        (underside + previous_tip) / 2 - 0.28,
        f"{previous_tip - underside:.1f} mm",
        color="#93202b",
        fontsize=10,
    )
    section_ax.set(
        title="走到中点时，刀身下表面与先前的刃尖刀路",
        xlabel="刃尖后方距离 (mm)",
        ylabel="局部高度 (mm)",
        xlim=(-1, 18),
        ylim=(-5, 4),
    )
    section_ax.set_aspect("equal", adjustable="box")
    section_ax.legend(fontsize=8)
    fig.savefig(out / "load.png", dpi=160)
    plt.close(fig)
    full = {}
    full_dir = base / "raised-spine-full"
    if (full_dir / "result.json").exists():
        from coarse_strip_report import measure

        for label, directory in [("7deg", archive / "3.8"), ("24deg", full_dir)]:
            meta = json.loads((directory / "result.json").read_text())
            with np.load(directory / "trajectory.npz") as data:
                full[label] = measure(meta, dict(data))
                if full[label]["completed"]:
                    end = meta["phase_end_s"][0]
                    forward = data["window_end_s"] <= end + 1e-9
                    f = data["window_wrench"][forward, :3]
                    weights = np.diff(np.r_[0.0, data["window_end_s"][forward]])
                    full[label]["forward_mean_5ms_magnitude_N"] = float(
                        np.average(np.linalg.norm(f, axis=1), weights=weights)
                    )
                    full[label]["forward_mean_absolute_vertical_N"] = float(
                        np.average(np.abs(f[:, 1]), weights=weights)
                    )
                times = data["pose_s"]
                idx = np.rint(times / 0.005).astype(int).clip(0, len(ref_t) - 1)
                shared = np.isclose(ref_t[idx], times, atol=1e-9)
                np.testing.assert_allclose(
                    data["origins"][shared], ref_x[idx[shared]], atol=1e-10
                )
    (out / "summary.json").write_text(
        json.dumps(
            dict(
                comparison_s=[START, END],
                full_stroke_angle_check=full,
                full_stroke_phase_mean_vertical_N=phase_rows,
                midstroke_geometry=dict(
                    behind_mid_tip_mm=z,
                    old_tip_y_mm=previous_tip,
                    blade_underside_y_mm=underside,
                ),
                trials=summary,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    with (out / "windows.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["mode", "start_s", "end_s", "vertical_N", *[n + "_N" for n in CHANNELS]]
        )
        for row in csv_rows:
            writer.writerow(row + [""] * (4 + len(CHANNELS) - len(row)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report(args.base, args.archive, args.out)
