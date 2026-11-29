"""Compare registered knife depth and sampled separation on the central cucumber section."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, font_manager
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import cKDTree

from fruit_setup import ROOT
from paired_report import pose_at, geometric_labels, detached_peel
from section import bevel_section


def run(shallow, deep, out):
    out.mkdir(exist_ok=True, parents=True)
    trials = []
    for directory in (shallow, deep / "3.8", deep / "6.0"):
        meta = json.loads((directory / "result.json").read_text())
        with np.load(directory / "trajectory.npz") as raw:
            data = dict(raw)
        trials.append((meta, data))
    z = trials[1][1]["surface_z"] * 1000
    surface_y = trials[1][1]["center_surface_y"] * 1000
    rest = trials[0][1]["positions"][0]
    center = (abs(rest[:, 0]) < 1e-7) & (abs(rest[:, 2]) < 1e-7)
    col = np.flatnonzero(center)
    top = col[np.argmax(rest[col, 1])]
    times = trials[0][1]["sample_s"]
    mid = int(np.argmin(abs(times - 0.28)))
    with np.load(ROOT / "outputs/peeling/feed-50/cucumber/motion.npz") as mesh:
        bevel, _ = bevel_section(mesh["verts"], mesh["faces"])
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.059, right=0.995, bottom=0.19, top=0.72, wspace=0.045)
    handles = [
        Line2D([], [], color="#466453", ls="--", label="初始黄瓜表面"),
        Line2D([], [], marker="o", color="#42966b", ls="", label="外层粒子中心"),
        Line2D([], [], marker="o", color="#c2ad61", ls="", label="内部粒子中心"),
        Line2D([], [], marker="o", color="#d04528", ls="", label="刀刃工作点"),
        Line2D([], [], marker="o", color="#8951a2", ls="", label="已与瓜身分开的粒子"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.9),
        ncol=5,
        frameon=False,
    )
    title = fig.suptitle("", fontsize=17, y=0.975)
    fig.supxlabel("沿走刀方向的位置 (mm)", y=0.048)
    axes[0].set_ylabel("高度 (mm)")
    artists = []
    rows = []
    view_points = []
    for ax, (meta, d) in zip(axes, trials):
        np.testing.assert_array_equal(d["positions"][0], rest)
        np.testing.assert_array_equal(d["skin"], trials[0][1]["skin"])
        np.testing.assert_allclose(d["sample_s"], times, atol=1e-10, rtol=0)
        np.testing.assert_allclose(d["rot"], trials[0][1]["rot"], atol=1e-12)
        np.testing.assert_allclose(
            d["origins"][:, [0, 2]], trials[0][1]["origins"][:, [0, 2]], atol=1e-12
        )
        tip, rot = pose_at(d, times)
        tip *= 1000
        assert abs(tip[mid, 2]) < 1e-5
        initial_gap = 1000 * rest[top, 1] - tip[mid, 1]
        current = d["positions"][mid, top] * 1000
        final = d["positions"][-1]
        end_forward = np.flatnonzero(
            np.isclose(times, meta["phase_end_s"][0], atol=1e-9, rtol=0)
        ).item()
        forward_labels = geometric_labels(
            rest, d["positions"][end_forward], meta["spacing_mm"] / 1000
        )
        labels = geometric_labels(rest, final, meta["spacing_mm"] / 1000)
        components = sorted(np.bincount(labels).tolist(), reverse=True)
        detached = labels != np.bincount(labels).argmax()
        assert len(components) == meta["geometric_components"]["final_components"]
        depth = meta.get("nominal_depth_mm", 1.5)
        rows.append(
            dict(
                depth_mm=depth,
                center_surface_depth_mm=float(
                    np.interp(tip[mid, 2], z, surface_y) - tip[mid, 1]
                ),
                depth_below_initial_top_center_mm=float(initial_gap),
                layers_above_tip_midpoint_initial=int(
                    np.sum(rest[col, 1] * 1000 > tip[mid, 1])
                ),
                depth_below_tracked_top_center_mm=float(current[1] - tip[mid, 1]),
                mid_s=float(times[mid]),
                tip_y_mid_mm=float(tip[mid, 1]),
                max_outer_rise_mm=meta["outer_points_max_rise_from_start_mm"],
                final_component_sizes=components,
                detached_outer_points=int(np.count_nonzero(detached & d["skin"])),
                detached_inner_points=int(np.count_nonzero(detached & ~d["skin"])),
                closest_detached_center_to_body_center_mm=(
                    float(
                        1000 * cKDTree(final[~detached]).query(final[detached])[0].min()
                    )
                    if detached.any()
                    else None
                ),
                max_sampled_components=meta["geometric_components"][
                    "max_sampled_components"
                ],
                detached_target_peel=detached_peel(
                    rest, d["skin"], labels, meta["spacing_mm"] / 1000
                ),
                detached_target_peel_at_end_of_stroke=detached_peel(
                    rest, d["skin"], forward_labels, meta["spacing_mm"] / 1000
                ),
                max_damage=meta["max_final_damage"],
                min_J_final=meta["final_min_J"],
                wall_s=meta["wall_time_s"],
            )
        )
        ax.set_title(f"指令刀深 {depth:g} mm", fontsize=14)
        ax.set_axisbelow(True)
        ax.grid(alpha=0.16)
        ax.set_aspect("equal")
        ax.plot(-z, surface_y, "--", color="#466453", lw=1.7, zorder=2)
        scat = ax.scatter([], [], s=23, zorder=3)
        patch = Polygon(
            np.zeros((len(bevel), 2)),
            closed=True,
            facecolor="#a6b9c4",
            edgecolor="#586f80",
            lw=1,
            zorder=4,
        )
        ax.add_patch(patch)
        marker = ax.scatter([], [], s=25, color="#d04528", zorder=5)
        artists.append((scat, patch, marker, tip, rot, d))
        p = d["positions"] * 1000
        view_points.append(p[np.abs(p[:, :, 0]) < 1])

    def draw(i):
        phase = "走刀" if times[i] <= 0.560001 else "撤刀与停留"
        title.set_text(f"CulinaryCut 黄瓜中央纵剖面  ·  {phase}  {times[i]:.3f} s")
        for scat, patch, marker, tip, rot, d in artists:
            p = d["positions"][i] * 1000
            intersect = abs(p[:, 0]) < 1
            scat.set_offsets(np.column_stack((-p[intersect, 2], p[intersect, 1])))
            labels = geometric_labels(rest, d["positions"][i], 0.002)
            colors = np.where(d["skin"], "#42966b", "#c2ad61")
            colors[labels != np.bincount(labels).argmax()] = "#8951a2"
            scat.set_color(colors[intersect])
            vertices = rot[i].apply(bevel) * 1000 + tip[i]
            patch.set_xy(np.column_stack((-vertices[:, 2], vertices[:, 1])))
            marker.set_offsets([[-tip[i, 2], tip[i, 1]]])

    axes[0].set(xlim=(-10, 10), ylim=(-9, 3.7))
    draw(mid)
    for ax, row in zip(axes, rows):
        ax.set_title(
            f"{row['depth_mm']:g} mm · 刀刃上方原有 {row['layers_above_tip_midpoint_initial']} 层粒子中心",
            fontsize=13,
        )
    fig.savefig(out / "center.png", dpi=145)
    for ax, row in zip(axes, rows):
        ax.set_title(f"指令刀深 {row['depth_mm']:g} mm", fontsize=14)
    p = np.concatenate(view_points)
    fig.set_size_inches(13.2, 5.4)
    axes[0].set(
        xlim=(-p[:, 2].max() - 2, -p[:, 2].min() + 2),
        ylim=(min(-13, p[:, 1].min() - 2), max(15, p[:, 1].max() + 2)),
    )
    writer = animation.FFMpegWriter(
        fps=6,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(out / "depth.mp4"), dpi=100):
        for i in range(len(times)):
            draw(i)
            writer.grab_frame()
    plt.close(fig)
    (out / "depth.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shallow", type=Path)
    parser.add_argument("deep", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.shallow, args.deep, args.out)
