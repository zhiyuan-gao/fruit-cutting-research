"""Side-by-side longitudinal cut through the actual saved apple particle motion."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from section import bevel_section


WIDTH, HEIGHT = 1120, 752
SCALE = 51  # pixels per mm, identical for both panels throughout
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def font(size):
    return ImageFont.truetype(FONT, size)


def load_case(folder):
    with np.load(folder / "motion.npz") as archive:
        d = dict(archive)
    x = d["rest"][:, 0]
    section = x == x[x > 0].min()
    d["points"] = np.load(folder / "positions.npy", mmap_mode="r")[
        : len(d["frames"]), section
    ]
    d["section_skin"] = d["skin"][section]
    d["bevel"] = bevel_section(d["verts"], d["faces"])[0]
    return d


def panel(d, tick):
    bg = "#faf8f3"
    im = Image.new("RGB", (544, 430), bg)
    draw = ImageDraw.Draw(im)
    i = min(int(np.searchsorted(d["frames"], tick)), len(d["frames"]) - 1)

    def xy(points):
        return np.column_stack(
            [(points[:, 2] * 1000 - 3.25) * SCALE, (2.75 - points[:, 1] * 1000) * SCALE]
        )

    points = xy(d["points"][i])
    radius = 0.51 * float(d["spacing"]) * 1000 * SCALE
    for skin, color in ((False, "#deba76"), (True, "#b6383d")):
        for x, y in points[d["section_skin"] == skin]:
            if -radius < x < 544 + radius and -radius < y < 430 + radius:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=color
                )
    blade = Rotation.from_quat(d["rot"][i]).apply(d["bevel"]) + d["origins"][i]
    draw.polygon(
        list(map(tuple, xy(blade))), fill="#586e83", outline="#314456", width=1
    )
    draw.rectangle((7, 6, 266, 41), fill=bg)
    draw.text(
        (13, 8), f"粒距 {float(d['spacing']) * 1000:.2f} mm", fill="#242827", font=LABEL
    )
    draw.line((18, 408, 18 + SCALE, 408), fill="#283331", width=3)
    draw.text((19, 376), "1 mm", fill="#293432", font=SMALL)
    if tick > d["frames"][-1]:
        draw.rectangle((180, 375, 531, 420), fill=bg)
        draw.text(
            (192, 380),
            f"止于 {d['frames'][-1] * d['dt'] * 1000:.1f} ms",
            font=LABEL,
            fill="#9b3235",
        )
    return im


def overview(d, tick, center, scale):
    i = min(int(np.searchsorted(d["frames"], tick)), len(d["frames"]) - 1)
    im = Image.new("RGB", (544, 211), "#f6f5ef")
    draw = ImageDraw.Draw(im)

    def xy(points):
        return (points[:, [2, 1]] * 1000 - center) * [scale, -scale] + [272, 105]

    points = xy(d["points"][i])
    radius = max(0.8, float(d["spacing"]) * 500 * scale)
    for skin, color in ((False, "#bc9355"), (True, "#b6383d")):
        for x, y in points[d["section_skin"] == skin]:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    x, y = xy(d["origins"][i : i + 1])[0]
    draw.line((x - 3, y, x + 3, y), fill="#314456", width=2)
    draw.line((x, y - 3, x, y + 3), fill="#314456", width=2)
    draw.text((9, 2), "全程视野", font=SMALL, fill="#42544b")
    draw.line((17, 193, 17 + 5 * scale, 193), fill="#283331", width=2)
    draw.text((15, 160), "5 mm", font=SMALL, fill="#293432")
    return im


def render(source, target):
    data = [load_case(source / name) for name in ("020", "010")]
    low = np.min([d["points"].min(axis=(0, 1))[[2, 1]] for d in data], axis=0) * 1000
    high = np.max([d["points"].max(axis=(0, 1))[[2, 1]] for d in data], axis=0) * 1000
    center = (high + low) / 2
    scale = min(np.array([485, 183]) / (high - low))
    dt = float(data[0]["dt"])
    ticks = np.union1d(data[0]["frames"], data[1]["frames"])
    ticks = np.unique(np.r_[ticks[::2], ticks[-1]])
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
        for tick in ticks:
            canvas = Image.new("RGB", (WIDTH, HEIGHT), "#eeeee8")
            draw = ImageDraw.Draw(canvas)
            draw.text((15, 7), "苹果局部削皮  ·  50 mm/s", font=TITLE, fill="#26312e")
            phases = data[0]["phases"]
            stage = (
                "走刀"
                if tick <= phases[0]
                else "抬刀"
                if tick <= phases[1]
                else "停刀观察"
            )
            draw.text(
                (827, 10),
                f"{stage}   {tick * dt * 1000:6.1f} ms",
                font=LABEL,
                fill="#38443f",
            )
            for col, d in enumerate(data):
                canvas.paste(panel(d, tick), (10 + col * 556, 51))
                canvas.paste(overview(d, tick, center, scale), (10 + col * 556, 488))
            for x, color, caption in [
                (16, "#b6383d", "果皮"),
                (126, "#deba76", "果肉"),
                (238, "#586e83", "刀身"),
            ]:
                draw.rectangle((x, 717, x + 15, 732), fill=color)
                draw.text((x + 22, 707), caption, fill="#2a342e", font=SMALL)
            draw.text(
                (425, 707),
                "中央材料层投影  ·  同排同尺度  ·  十字标示刀尖",
                fill="#48564f",
                font=SMALL,
            )
            ff.stdin.write(canvas.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    LABEL, SMALL, TITLE = font(23), font(18), font(30)
    render(args.source, args.target)
