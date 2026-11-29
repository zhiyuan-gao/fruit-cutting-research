"""Render two solved trajectories in the cucumber's central longitudinal section."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import numpy as np


def movie(root):
    runs = [
        np.load(root / name / "trajectory.npz") for name in ("nominal", "lift-deeper")
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    writer = FFMpegWriter(
        fps=10,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(root / "cucumber.mp4"), dpi=110):
        for k in range(len(runs[0]["time_s"])):
            for ax, data, title in zip(
                axes, runs, ["Constant depth", "Lift and re-enter deeper"]
            ):
                ax.clear()
                poly = data["body_outline_zy_m"] * 1000
                ax.fill(*poly.T, color="#d6e6c9", edgecolor="#698d56", linewidth=0.9)
                count = data["node_count"][k]
                pos = data["strip_zy_m"][k, :count] * 1000
                connected = data["links"][k, : max(count - 1, 0)]
                for segment in np.split(pos, np.flatnonzero(~connected) + 1):
                    if len(segment):
                        ax.plot(*segment.T, color="#943851", linewidth=2.0)
                tip = data["tip_zy_m"][k] * 1000
                spine = tip + 20 * data["blade_back_zy"][k]
                ax.plot([tip[0], spine[0]], [tip[1], spine[1]], color="#334b5a", lw=4)
                ax.scatter(*tip, s=18, color="#e1901b", zorder=5)
                force = (
                    np.linalg.norm(data["mean_wrench_at_edge"][k - 1, :3]) if k else 0.0
                )
                ax.set_title(
                    f"{title}     {data['time_s'][k]:.2f} s     {force:.1f} N",
                    loc="left",
                    fontsize=11,
                )
                ax.set(
                    xlim=(
                        max(180, pos[:, 0].max() + 10) if len(pos) else 180,
                        min(-185, pos[:, 0].min() - 10) if len(pos) else -185,
                    ),
                    ylim=(-80, 85),
                    aspect="equal",
                    ylabel="Height (mm)",
                )
                ax.spines[["top", "right"]].set_visible(False)
            axes[-1].set_xlabel("Longitudinal position (mm)")
            writer.grab_frame()
    plt.close(fig)
    for d in runs:
        d.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    movie(p.parse_args().root)
