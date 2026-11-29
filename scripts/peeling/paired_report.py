"""Audit, plot and replay the full nominal 50 mm/s CulinaryCut and TLMPM runs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from fruit_setup import ROOT
from movie import blade, make_view, write
from report import labels as cut_labels


def summarize_force(force, ends, forward_end):
    starts = np.r_[0, ends[:-1]]
    durations = np.clip(forward_end - starts, 0, ends - starts)
    avg = np.average(force, axis=0, weights=durations)
    return dict(
        mean_vector_N=avg.tolist(),
        mean_vector_norm_N=float(np.linalg.norm(avg)),
        largest_window_norm_N=float(
            np.linalg.norm(force[ends <= forward_end + 1e-8], axis=1).max()
        ),
    )


def geometric_labels(rest, final, spacing):
    radius = 1.25 * spacing
    edges = cKDTree(rest).query_pairs(radius, output_type="ndarray")
    a, b = edges.T
    keep = np.linalg.norm(final[a] - final[b], axis=1) <= radius
    graph = coo_matrix(
        (np.ones(keep.sum(), bool), (a[keep], b[keep])), shape=(len(rest), len(rest))
    )
    return connected_components(graph, directed=False)[1]


def detached_peel(rest, skin, labels, spacing):
    body = np.bincount(labels).argmax()
    target = (np.abs(rest[:, 0]) <= 0.003) & (np.abs(rest[:, 2]) <= 0.014)
    pieces = []
    for label in np.unique(labels[skin & target & (labels != body)]):
        mask = labels == label
        points = rest[mask]
        _, layers = np.unique(
            np.rint(points[:, [0, 2]] / spacing).astype(int), axis=0, return_counts=True
        )
        pieces.append(
            dict(
                points=int(mask.sum()),
                skin_points=int(skin[mask].sum()),
                length_mm=float(1000 * (np.ptp(points[:, 2]) + spacing)),
                width_mm=float(1000 * (np.ptp(points[:, 0]) + spacing)),
                median_thickness_mm=float(1000 * spacing * np.median(layers)),
            )
        )
    return sorted(pieces, key=lambda p: p["points"], reverse=True)


def pose_at(data, times):
    t = data["pose_s"]
    times = np.clip(times, t[0], t[-1])
    x = np.column_stack([np.interp(times, t, v) for v in data["origins"].T])
    r = Slerp(t, Rotation.from_quat(data["rot"]))(times)
    return x, r


def replay(out, trials, mesh):
    tri, colors_tri = blade(mesh, False)
    last = min(d["sample_s"][-1] for d in trials.values())
    times = np.r_[np.arange(0, last - 1e-8, 0.02), last]
    views = []
    for data in trials.values():
        positions = data["positions"]
        origin, rotation = pose_at(data, data["sample_s"])
        camera = dict(
            x=positions, origins=origin, rot=rotation.as_quat(), spacing=data["spacing"]
        )
        colors = np.where(data["skin"][:, None], [99, 158, 83], [217, 225, 163]).astype(
            np.uint8
        )
        indices = np.abs(times[:, None] - data["sample_s"]).argmin(axis=1)
        views.append((data, camera, colors, indices))
    fps = 25
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x516",
        "-r",
        str(fps),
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
        for i, t in enumerate(times):
            frame = Image.new("RGB", (1280, 516), (20, 30, 30))
            draw = ImageDraw.Draw(frame)
            for k, (data, camera, colors, indices) in enumerate(views):
                shade = colors
                if "broken" in data:
                    tick = round(data["sample_s"][indices[i]] / data["dt_s"])
                    labels = cut_labels(
                        dict(
                            break_step=data["broken"],
                            edges=data["edges"],
                            skin=data["skin"],
                        ),
                        tick,
                    )
                    shade = colors.copy()
                    shade[labels != np.bincount(labels).argmax()] = [251, 155, 72]
                view = make_view(
                    camera,
                    indices[i],
                    False,
                    tri,
                    colors_tri,
                    shade,
                    18.0,
                    panel_width=640,
                )
                frame.paste(view, (640 * k, 49))
            write(draw, (14, 6), "CulinaryCut · 原黄瓜材料配置", 25, bold=True)
            write(draw, (654, 6), "当前三维 MPM · 黄瓜皮与肉分别建模", 25, bold=True)
            phase = "走刀" if t <= 0.56001 else ("撤刀" if t <= 0.82001 else "停留")
            write(
                draw,
                (14, 465),
                f"50 mm/s    {phase}    仿真时间 {t:.3f} s    约 1/8 速度回放",
                22,
            )
            write(draw, (755, 465), "绿色为初始外层，右图橙色为已脱离部分", 18)
            for _ in range(4):
                ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait() != 0:
            raise RuntimeError("Could not encode the paired replay")


def run(base, out):
    out.mkdir(exist_ok=True, parents=True)
    result, trials, rows = {}, {}, []
    fig, axs = plt.subplots(
        2, 1, sharex=True, figsize=(8, 5.4), constrained_layout=True
    )
    for ax, name in zip(axs, ("culinarycut", "tlmpm")):
        meta = json.loads((base / name / "result.json").read_text())
        with np.load(base / name / "trajectory.npz") as raw:
            data = dict(raw)
        trials[name] = data
        spacing = (
            meta["spacing_mm"] / 1000
            if name == "culinarycut"
            else meta["particle_spacing_m"]
        )
        data["spacing"] = spacing
        if name == "tlmpm":
            data["dt_s"] = meta["dt_s"]
        force = (
            data["window_force"]
            if name == "culinarycut"
            else data["window_wrench"][:, :3]
        )
        ends = data["window_end_s"]
        if not np.all(np.diff(ends) > 0) or not np.isfinite(force).all():
            raise ValueError("Invalid force windows")
        labels = geometric_labels(data["positions"][0], data["positions"][-1], spacing)
        summary = summarize_force(force, ends, min(meta["phase_end_s"][0], ends[-1]))
        result[name] = dict(
            run=meta,
            forward_force=summary,
            geometrically_connected_sizes_final=sorted(
                np.bincount(labels).tolist(), reverse=True
            ),
            final_sample_s=float(data["sample_s"][-1]),
        )
        if name == "tlmpm":
            a, b = data["edges"][data["broken"] == 0].T
            graph = coo_matrix(
                (np.ones(len(a), bool), (a, b)), shape=(len(labels), len(labels))
            )
            labels = connected_components(graph, directed=False)[1]
        displacement = np.linalg.norm(
            data["positions"][-1] - data["positions"][0], axis=1
        )
        result[name]["end_displacement_by_component"] = [
            dict(
                points=int((labels == label).sum()),
                max_mm=float(1000 * displacement[labels == label].max()),
            )
            for label in np.argsort(-np.bincount(labels))
        ]
        result[name]["target_peel_pieces"] = detached_peel(
            data["positions"][0], data["skin"], labels, spacing
        )
        for start, end, f in zip(np.r_[0, ends[:-1]], ends, force):
            rows.append([name, start, end, *f, np.linalg.norm(f)])
        ax.stairs(
            np.linalg.norm(force, axis=1),
            np.r_[0, ends],
            baseline=None,
            color="#15625f",
            label="This run (5 ms means)",
        )
        ax.axvline(meta["phase_end_s"][0], ls="--", color="#9c6237", lw=1)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Knife force (N)")
        ax.set_title(
            "CulinaryCut · grid reaction"
            if name == "culinarycut"
            else "3D TLMPM · tool contact reaction",
            loc="left",
            fontsize=11,
        )
        ax.grid(axis="y", alpha=0.24)
    archive = ROOT / "records/peeling-env/feed-50/cucumber"
    historical = json.loads((archive / "result.json").read_text())
    with np.load(archive / "trajectory.npz") as raw:
        fine_force = raw["measured_wrench"][:, :3]
    fine_ends = np.linspace(0.56 / len(fine_force), 0.56, len(fine_force))
    result["archived_default_tlmpm"] = dict(
        scores=historical["scores"],
        min_J=historical["min_J"],
        knife_entries=historical["knife_entries"],
        wall_time_s=historical.get("wall_time_s"),
        forward_force=summarize_force(fine_force, fine_ends, 0.56),
    )
    axs[-1].stairs(
        np.linalg.norm(fine_force, axis=1),
        np.r_[0, fine_ends],
        baseline=None,
        color="#bf7138",
        alpha=0.75,
        lw=1.2,
        label="Archived fine grid (20 ms means)",
    )
    for start, end, f in zip(np.r_[0, fine_ends[:-1]], fine_ends, fine_force):
        rows.append(["archived_default_tlmpm", start, end, *f, np.linalg.norm(f)])
    axs[-1].legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("Simulation time (s)    |    dashed line: end of forward stroke")
    fig.savefig(out / "force.png", dpi=160)
    plt.close(fig)
    times = trials["tlmpm"]["pose_s"]
    times = times[times <= trials["culinarycut"]["pose_s"][-1] + 1e-12]
    a, r = pose_at(trials["culinarycut"], times)
    b, s = pose_at(trials["tlmpm"], times)
    diff = dict(
        max_tip_error_mm=float(1000 * np.linalg.norm(a - b, axis=1).max()),
        max_angle_error_deg=float(np.rad2deg((r * s.inv()).magnitude()).max()),
        compared_pose_count=len(times),
    )
    if diff["max_tip_error_mm"] > 0.002 or diff["max_angle_error_deg"] > 0.005:
        raise ValueError(f"Tool path mismatch: {diff}")
    result["pose_comparison"] = diff
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    with (out / "force.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["solver", "start_s", "end_s", "Fx_N", "Fy_N", "Fz_N", "vector_norm_N"]
        )
        writer.writerows(rows)
    with np.load(ROOT / "outputs/peeling/feed-50/cucumber/motion.npz") as mesh:
        replay(out / "replay.mp4", trials, mesh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.runs, args.out)
