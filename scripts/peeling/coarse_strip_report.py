"""Measure attached flesh in a cucumber peel stroke, including early stops."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from fruit_setup import ROOT
from movie import blade, make_view, write
from paired_report import pose_at, summarize_force
from report import labels
from peeling_env.fruit import peeling_material


def component_labels(data, tick):
    return labels(
        {"break_step": data["broken"], "edges": data["edges"], "skin": data["skin"]},
        tick,
    )


def main_mask(data, group):
    rest, skin = data["rest"] * 1000, data["skin"]
    body = np.bincount(group).argmax()
    band = (abs(rest[:, 0]) <= 3) & (abs(rest[:, 2]) <= 14)
    candidates = np.unique(group[(group != body) & skin & band])
    if not len(candidates):
        return None
    main = max(candidates, key=lambda g: np.count_nonzero(group == g))
    return group == main


def strip_at(data, spacing_mm, tick):
    rest, skin = data["rest"] * 1000, data["skin"]
    group = component_labels(data, tick)
    piece = main_mask(data, group)
    if piece is None:
        return None
    body = np.bincount(group).argmax()
    cells = np.rint(rest[piece][:, [0, 2]] / spacing_mm).astype(int)
    footprint = len(np.unique(cells, axis=0))
    pulp = int((~skin & piece).sum())
    pulp_footprint = len(np.unique(cells[~skin[piece]], axis=0))
    return dict(
        length_mm=float(np.ptp(rest[piece, 2]) + spacing_mm),
        width_mm=float(np.ptp(rest[piece, 0]) + spacing_mm),
        skin_points=int((skin & piece).sum()),
        pulp_points=pulp,
        pulp_volume_mm3=pulp * spacing_mm**3,
        footprint_columns=footprint,
        columns_with_pulp=pulp_footprint,
        mean_pulp_thickness_mm=pulp * spacing_mm / footprint,
        pulp_volume_fraction=float(pulp / piece.sum()),
        detached_points_outside_main=int(((group != body) & ~piece).sum()),
    )


def measure(meta, data):
    dt = meta["dt_s"]
    intervals = meta["intervals"]
    ends = data["window_end_s"]
    forward_end, _, episode_end = meta["phase_end_s"]
    stop = meta["stop_reason"]
    first_fault = (stop["first_step"] * dt) if stop else None
    completed = meta["scores"] is not None and np.isclose(ends[-1], episode_end)
    cutoff = min(forward_end, first_fault - dt if stop else ends[-1])
    keep = (ends <= cutoff + 1e-10) & (np.diff(np.r_[0.0, ends]) >= 0.005 - 1.1 * dt)
    force = data["window_wrench"][keep, :3]
    bins = ends[keep]
    stats = summarize_force(force, bins, bins[-1]) if len(bins) else {}
    assert len(np.unique(component_labels(data, 0))) == 1
    last_check = int(round((first_fault if stop else ends[-1]) / dt)) - int(bool(stop))
    group = component_labels(data, last_check)
    sample = np.flatnonzero(data["sample_s"] <= last_check * dt + 1e-10)[-1]
    displacement = (
        np.linalg.norm(data["positions"][sample] - data["rest"], axis=1) * 1000
    )
    sampled_group = component_labels(data, round(data["sample_s"][sample] / dt))
    maximum_point = int(np.argmax(displacement))
    spacing = meta["particle_spacing_m"] * 1000
    strip = main_mask(data, group) if completed else None
    peak_rise = None
    if strip is not None:
        material = peeling_material("cucumber", meta["tissue_profile"])
        weights = np.where(
            data["skin"][strip],
            material["Peel"]["density_kg_m3"],
            material["Pulp"]["density_kg_m3"],
        )
        heights = np.average(data["positions"][:, strip, 1], weights=weights, axis=1)
        peak_rise = float(1000 * (heights.max() - heights[0]))
    return dict(
        depth_mm=meta["nominal_depth_mm"],
        points=meta["particles"],
        spacing_mm=spacing,
        mass_g=meta["total_material_mass_kg"] * 1000,
        wall_s=meta["wall_time_s"],
        grid_mm=meta["grid_m"] * 1000,
        dt_us=dt * 1e6,
        completed=bool(completed),
        minimum_volume_ratio=min(r["min_J"] for r in intervals),
        particle_entries=sum(r["entries"] for r in intervals),
        first_particle_entry_s=meta["first_knife_entry_s"],
        first_inversion_s=first_fault,
        advance_at_fault_mm=first_fault * meta["feed_m_s"] * 1000 if stop else None,
        stopped_at_s=float(ends[-1]),
        force_measured_through_s=float(bins[-1]) if len(bins) else None,
        forward_force=stats,
        maximum_displacement_mm_at_last_saved_valid_frame=float(displacement.max()),
        peak_sampled_main_center_of_mass_rise_from_rest_mm=peak_rise,
        size_of_piece_with_farthest_point=int(
            (sampled_group == sampled_group[maximum_point]).sum()
        ),
        components_at_last_valid_step=sorted(np.bincount(group).tolist(), reverse=True),
        cut_bonds_at_last_valid_step=int(
            np.count_nonzero((data["broken"] > 0) & (data["broken"] <= last_check))
        ),
        main_strip_at_forward_end=strip_at(data, spacing, round(forward_end / dt))
        if cutoff >= forward_end - 1e-10
        else None,
        main_strip_at_episode_end=strip_at(data, spacing, last_check)
        if completed
        else None,
        material_scores=meta["scores"],
    )


def movie(out, trials):
    with np.load(ROOT / "outputs/peeling/feed-50/cucumber/motion.npz") as tool:
        triangles = [blade(tool, section) for section in (False, True)]
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x520",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for m, d, stats in trials:
            times = d["sample_s"]
            origins, rot = pose_at(d, times)
            camera = dict(
                x=d["positions"],
                origins=origins,
                rot=rot.as_quat(),
                spacing=m["particle_spacing_m"],
            )
            for i, t in enumerate(times):
                fault = stats["first_inversion_s"]
                if fault and t >= fault:
                    break
                group = component_labels(d, round(t / m["dt_s"]))
                detached = group != np.bincount(group).argmax()
                colors = np.where(
                    d["skin"][:, None], [85, 157, 87], [221, 217, 159]
                ).astype("u1")
                colors[detached & d["skin"]] = [38, 196, 185]
                colors[detached & ~d["skin"]] = [235, 145, 64]
                canvas = Image.new("RGB", (1280, 520), (21, 32, 33))
                draw = ImageDraw.Draw(canvas)
                phase = "走刀" if t <= m["phase_end_s"][0] + 1e-10 else "撤刀与停留"
                write(
                    draw,
                    (17, 4),
                    f"黄瓜  ·  粒距 {stats['spacing_mm']:g} mm  ·  刀深 {stats['depth_mm']:g} mm",
                    25,
                    bold=True,
                )
                write(draw, (800, 5), f"{phase}    {t:.3f} s", 22)
                piece = main_mask(d, group)
                follow = piece is not None and (piece & ~d["skin"]).any()
                for k, section in enumerate((False, True)):
                    center = None
                    if k == 1 and follow:
                        section = False
                        center = d["positions"][i, piece].mean(axis=0) * 1000
                    canvas.paste(
                        make_view(
                            camera,
                            i,
                            section,
                            *triangles[int(section)],
                            colors,
                            18,
                            panel_width=640,
                            center_mm=center,
                        ),
                        (640 * k, 43),
                    )
                view_label = "右侧跟随带肉削片" if follow else "右侧为中央纵剖面"
                write(draw, (14, 457), f"固定视角    /    {view_label}", 18)
                write(
                    draw,
                    (645, 457),
                    "绿色  瓜皮       浅黄  瓜肉       青色  脱离的皮       橙色  脱离的肉",
                    16,
                )
                last = i == len(times) - 1 or (fault and times[i + 1] >= fault)
                if last:
                    if fault:
                        message = f"模拟在 {fault:.3f} s 出现局部体积翻转；画面停在最后一个有效采样"
                    else:
                        message = "已完成走刀和撤刀"
                    write(draw, (15, 484), message, 18, (244, 192, 110))
                for _ in range(20 if last else 4):
                    ff.stdin.write(canvas.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoding failed")


def run(paths, out):
    out.mkdir(parents=True, exist_ok=True)
    trials = []
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    for path in paths:
        m = json.loads((path / "result.json").read_text())
        with np.load(path / "trajectory.npz") as raw:
            d = dict(raw)
        stats = measure(m, d)
        t = d["window_end_s"]
        keep = t <= stats["force_measured_through_s"] + 1e-10
        ax.stairs(
            np.linalg.norm(d["window_wrench"][keep, :3], axis=1),
            np.r_[0.0, t[keep]],
            baseline=None,
            label=f"{stats['depth_mm']:g} mm",
        )
        trials.append((m, d, stats))
    ax.set(
        xlim=(0, trials[0][0]["phase_end_s"][0]),
        ylim=(0, None),
        xlabel="Forward stroke (s)",
        ylabel="Knife reaction (N)",
        title="Cucumber · 1 mm particles · force averaged over 5 ms",
    )
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "force.png", dpi=150)
    plt.close(fig)
    (out / "results.json").write_text(
        json.dumps([s for _, _, s in trials], indent=2, allow_nan=False) + "\n"
    )
    movie(out / "replay.mp4", trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.trials, args.out)
