"""Render a Gymnasium motion recording at the selected playback rates."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from fruit_setup import NAMES, ROOT, tissue_colors
from movie import blade, fruit_overview, make_view, whole_frame, write
from report import labels


def render(folder, motion, output, held=None, playback=(0.024,)):
    result = json.loads((folder / "result.json").read_text())
    fruit = result["reset"]["fruit"]
    if held is None:
        assets = ROOT / "outputs/peeling"
        held = assets / (
            "held-20mm.npz" if fruit == "cucumber" else f"stage-one/{fruit}/held.npz"
        )
    with np.load(motion) as file:
        data = dict(file)
    palette = (
        tissue_colors(fruit)
        if fruit != "cucumber"
        else np.array([[99, 158, 83], [217, 225, 163]])
    )
    colors = np.where(data["skin"][:, None], *palette).astype(np.uint8)
    with np.load(held) as mesh:
        overview = fruit_overview(mesh, fruit, palette[0])
    whole_knife = data["verts"][data["faces"]] * 1000
    close, section = (blade(data, v) for v in (False, True))
    ticks = data["frames"]
    times = ticks * float(data["dt"]) * 1000
    # The final Gym action includes withdrawal. A failed segment has no
    # validated intermediate state in the saved episode.
    failed_after = ticks[-1]
    if result["truncated"]:
        trace_file = folder / "trajectory.npz"
        if trace_file.exists():
            with np.load(trace_file) as trace:
                last_valid_fraction = float(trace["knife"][-2, 5])
            failed_after = round(data["phases"][0] * last_valid_fraction)
        else:
            failed_after = ticks[-2]
    detached = []
    follow_from = len(ticks)
    if "edges" in data:
        for tick in ticks:
            pieces = labels(data, tick)
            detached.append(pieces != np.bincount(pieces).argmax())
        sizes = np.bincount(pieces)
        if len(sizes) > 1 and "material_json" in data:
            strip = pieces == np.argsort(-sizes)[1]
            a, b = data["edges"].T
            boundary = strip[a] != strip[b]
            split = data["break_step"][boundary].max(initial=0)
            follow_from = int(np.searchsorted(ticks, split))
            material = json.loads(str(data["material_json"]))
            weights = np.where(
                data["skin"][strip],
                material["Peel"]["density_kg_m3"],
                material["Pulp"]["density_kg_m3"],
            )
            centers = 1000 * np.average(data["x"][:, strip, :], axis=1, weights=weights)
    # Assign display frames by real time; the archive samples the three phases at different rates.
    fps = 24
    schedule = []
    for rate in playback:
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Playback rates must be positive and finite")
        display = np.r_[np.arange(0, times[-1], rate * 1000 / fps), times[-1]]
        nearest = np.abs(display[:, None] - times).argmin(axis=1)
        schedule.extend((i, rate) for i in nearest)
    limits = np.maximum(
        15.0,
        np.maximum(
            np.nanpercentile(data["x"][:, :, 1], 99.95, axis=1) * 1000,
            data["origins"][:, 1] * 1000,
        )
        + 3.5,
    )
    tops = np.convolve(np.pad(limits, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    w, h = 1440, 530
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".writing.mp4")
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
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    last = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        try:
            for i, rate in schedule:
                if (i, rate) != last:
                    im = Image.new("RGB", (w, h), (20, 30, 30))
                    draw = ImageDraw.Draw(im)
                    t = ticks[i]
                    phase = (
                        "沿表面走刀"
                        if t <= data["phases"][0]
                        else ("抬刀退出" if t <= data["phases"][1] else "撤刀后观察")
                    )
                    write(draw, (16, 7), NAMES[fruit] + "  /  整果", 22, bold=True)
                    if "feed_m_s" in data:
                        write(
                            draw,
                            (174, 7),
                            f"走刀 {1000 * float(data['feed_m_s']):g} mm/s",
                            22,
                        )
                    follow = i >= follow_from
                    write(
                        draw,
                        (464, 7),
                        "跟随脱离块" if follow else "刀口近景",
                        22,
                        bold=True,
                    )
                    close_colors = colors
                    if detached:
                        close_colors = colors.copy()
                        close_colors[detached[i]] = (255, 170, 65)
                        write(draw, (590, 7), "橙色表示已脱离", 20, (255, 170, 65))
                    write(draw, (980, 7), "沿刀路的纵截面", 22, bold=True)
                    label = "原速 1×" if rate == 1 else f"回放 {rate:g}×"
                    write(draw, (1256, 7), label, 22, (250, 209, 143), True)
                    im.paste(
                        whole_frame(data, i, colors, whole_knife, overview), (8, 50)
                    )
                    im.paste(
                        make_view(
                            data,
                            i,
                            False,
                            *close,
                            close_colors,
                            16.0 if follow else tops[i],
                            panel_width=502,
                            center_mm=centers[i] if follow else None,
                        ),
                        (456, 50),
                    )
                    im.paste(
                        make_view(
                            data,
                            i,
                            True,
                            *section,
                            colors,
                            max(15.0, data["origins"][i, 1] * 1000 + 3.5),
                            panel_width=458,
                        ),
                        (974, 50),
                    )
                    cut = np.count_nonzero(
                        (data["break_step"] > 0) & (data["break_step"] <= t)
                    )
                    write(draw, (18, 477), phase, 24, (222, 230, 222), True)
                    write(draw, (296, 477), f"仿真时间  {times[i]:5.1f} ms", 23)
                    write(draw, (733, 477), f"已断开的材料连接  {cut}", 23)
                    if follow and t <= failed_after:
                        rise = centers[i, 1] - centers[follow_from, 1]
                        write(
                            draw,
                            (1110, 477),
                            f"脱离后升降 {rise:+.1f} mm",
                            21,
                            (250, 209, 143),
                        )
                    if t > failed_after:
                        write(
                            draw,
                            (1120, 477),
                            "该段数值检查失败",
                            23,
                            (250, 170, 116),
                            True,
                        )
                    pix = im.tobytes()
                    last = i, rate
                ff.stdin.write(pix)
        finally:
            ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg could not encode the episode")
    tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("motion", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--held", type=Path)
    p.add_argument("--playback", type=float, nargs="+", default=[0.024], metavar="RATE")
    a = p.parse_args()
    render(a.folder, a.motion, a.output, a.held, a.playback)
