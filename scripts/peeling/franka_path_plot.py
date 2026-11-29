"""Plot a saved pre-cut knife path against the actual centre section of the cucumber."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter


def plot(folder, video=False):
    family = font_manager.FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    ).get_name()
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})
    with np.load(folder / "plan.npz") as data:
        section = data["center_section_z_top_bottom_m"] * 1000
        points = data["xyz_m"] * 1000
        phases = data["phase"]
        time_s = data["time_s"]
    z, top, bottom = section.T
    origin = points[0, 2]
    fig, ax = plt.subplots(figsize=(10.6, 3.9), layout="constrained")
    ax.fill_between(
        origin - z, bottom, top, color="#dcedb3", label="未变形的黄瓜纵剖面"
    )
    ax.plot(origin - z, top, color="#3c733b", lw=1.5)
    for phase, label, color in [
        ("entry", "入刀", "#8a5424"),
        ("peel", "平削", "#215a98"),
        ("exit", "出刀", "#99374e"),
    ]:
        ids = np.flatnonzero(phases == phase)
        if len(ids):
            pts = points[max(0, ids[0] - 1) : ids[-1] + 1]
            ax.plot(origin - pts[:, 2], pts[:, 1], c=color, lw=2.2, label=label)
    for idx, label in [(0, "起点"), (-1, "终点")]:
        y, zp = points[idx, 1:]
        ax.scatter(origin - zp, y, c="#1c2831", s=18, zorder=5)
        ax.annotate(
            label,
            (origin - zp, y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("从入刀起点沿瓜轴的距离（mm）")
    ax.set_ylabel("高度（mm）")
    ax.set_title(
        f"开刀前生成的刀刃路线   |   轴向行程 {origin - points[-1, 2]:.1f} mm",
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncols=4, frameon=False)
    fig.savefig(folder / "planned-path.png", dpi=150)
    if video:
        fps = 25
        (position,) = ax.plot([], [], "o", color="#ad2b30", markersize=7, zorder=6)
        time_label = ax.text(
            0.985, 0.065, "", ha="right", transform=ax.transAxes, color="#273b44"
        )
        ax.set_title("整瓜预定刀路  |  红点为刀刃中心，果形为切前几何", loc="left")
        writer = FFMpegWriter(
            fps=fps,
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        tmp = folder / "planned-path.tmp.mp4"
        with writer.saving(fig, str(tmp), dpi=120):
            for frame in range(int(np.ceil(time_s[-1] * fps)) + fps + 1):
                t = min(frame / fps, time_s[-1])
                axial = origin - np.interp(t, time_s, points[:, 2])
                y = np.interp(t, time_s, points[:, 1])
                position.set_data([axial], [y])
                time_label.set_text(
                    f"{t:.2f} s     {axial:.1f} / {origin - points[-1, 2]:.1f} mm"
                )
                writer.grab_frame()
        tmp.replace(folder / "planned-path.mp4")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--video", action="store_true", help="Animate the planned edge position"
    )
    args = parser.parse_args()
    plot(args.folder, args.video)
