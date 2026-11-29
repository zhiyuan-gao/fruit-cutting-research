"""Render a continuous slow-motion view of the solved peel and its complete height trace."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from fruit_setup import ROOT
from movie import FONT, BOLD, raster

BG = (19, 28, 30)
FG = (230, 235, 225)
SUB = (159, 184, 177)
GOLD = (255, 194, 89)
GREEN = (148, 213, 162)


def txt(canvas, xy, value, size=20, color=FG, bold=False, anchor="la"):
    canvas.text(
        xy,
        value,
        font=ImageFont.truetype(BOLD if bold else FONT, size, index=2),
        fill=color,
        anchor=anchor,
    )


def lights(triangles, base_color, double_sided=False):
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    shading = n @ np.array([0.3, 0.87, 0.38])
    shading = np.abs(shading) if double_sided else np.maximum(shading, 0)
    return ((0.61 + 0.37 * shading[:, None]) * np.asarray(base_color)).astype("uint8")


def render(folder):
    info = json.loads((folder / "result.json").read_text())
    with np.load(folder / "motion.npz") as file:
        m = dict(file)
    with np.load(ROOT / "outputs/peeling/held-20mm.npz") as shell:
        triangles = shell["vertices"][shell["faces"]] * 1000
    xyz, ids = m["x"], m["strip"]
    centers = m["center"] * 1000
    h = m["height_m"] * 100
    ts = m["frames"] * float(m["dt"]) * 1000
    peak = int(np.argmax(h))
    split = info["split_ms"]
    contact = {
        "held fruit": "触到黄瓜",
        "simulated fruit": "触到模拟材料",
        "knife": "触到刀面",
        "table": "首次触及台面",
    }[info["landing"]]
    color = np.where(ids[:, None], [177, 220, 121], [89, 144, 72]).astype("u1")
    color[~m["skin"]] = [214, 218, 160]
    # Side-on orthographic view keeps both gravity and the tabletop vertical coordinates exact.
    lateral = centers[-1] - centers[0]
    right = np.array([lateral[0], 0, lateral[2]])
    if np.linalg.norm(right) < 1e-4:
        right = np.array([0.0, 0, 1.0])
    right /= np.linalg.norm(right)
    # Show the length of the cucumber as well as the strip's sideways travel.
    right[2] += np.copysign(1.0, right[2])
    right /= np.linalg.norm(right)
    basis = np.stack((right, [0, -1, 0], np.cross([0, 1, 0], right)), axis=1)
    w, hp = 898, 425
    shell_projection = triangles.reshape(-1, 3) @ basis
    strip_projection = (xyz[:, ids].reshape(-1, 3) * 1000) @ basis
    bound = np.vstack([shell_projection[:, :2], strip_projection[:, :2]])
    lo, hi = bound.min(0) - [12, 10], bound.max(0) + [14, 13]
    plane = info["plane_y_m"] * 1000
    hi[1] = max(hi[1], -plane + 12)
    scale = min((w - 36) / (hi[0] - lo[0]), (hp - 28) / (hi[1] - lo[1]))
    mat = basis * scale
    off = np.r_[(np.array((w, hp)) - (lo + hi) * scale) / 2, 0.0]
    floor_px = float(-plane * scale + off[1])
    fruit_colors = lights(triangles, [111, 162, 80])
    empty = np.empty((0, 3))
    under, zbuf = raster(
        empty,
        empty.astype("u1"),
        1.0,
        shell_projection.reshape(triangles.shape) * scale + off,
        fruit_colors,
        w,
        hp,
    )
    under[int(np.clip(np.ceil(floor_px), 0, hp)) :, :, :] = [70, 63, 50]
    wide_trace = centers @ mat + off
    knife = m["verts"][m["faces"]] * 1000
    # A second oblique camera follows the center of the identical particle set at a fixed magnification.
    eye = np.array([0.84, 0.41, -0.35])
    eye /= np.linalg.norm(eye)
    horizontal = np.cross([0, 1, 0], eye)
    horizontal /= np.linalg.norm(horizontal)
    close_basis = np.stack((horizontal, -np.cross(eye, horizontal), eye), axis=1)
    close_w, close_h = 438, 425
    relative = xyz[:, ids] * 1000 - centers[:, None]
    projected = relative.reshape(-1, 3) @ close_basis
    extent = 2 * np.max(np.abs(projected[:, :2]), axis=0)
    magnification = min(
        (close_w - 36) / max(extent[0], 24), (close_h - 56) / max(extent[1], 22)
    )
    close_mat = close_basis * magnification
    px0, py0, pw, ph = 96, 624, 1215, 103
    height_min = min(0, np.floor(h.min() / 2) * 2)
    height_max = max(2, np.ceil(h.max() / 2) * 2)
    chron = px0 + ts / ts[-1] * pw
    level = py0 + ph - (h - height_min) / (height_max - height_min) * ph
    frame_times = np.r_[np.zeros(10), np.arange(0, ts[-1], 2.0), np.full(22, ts[-1])]
    closest = np.searchsorted(ts, frame_times).clip(0, len(ts) - 1)
    prev = (closest - 1).clip(0, len(ts) - 1)
    nearest = np.where(
        abs(ts[prev] - frame_times) < abs(ts[closest] - frame_times), prev, closest
    )
    part = folder / "full-flight.writing.mp4"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1400x780",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(part),
    ]
    last = -1
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in nearest:
            if i != last:
                frame = Image.new("RGB", (1400, 780), BG)
                draw = ImageDraw.Draw(frame)
                txt(draw, (25, 14), "黄瓜皮从切下到落回", 32, bold=True)
                txt(draw, (1365, 26), "慢放   1 帧 ≈ 2 毫秒", 19, SUB, anchor="ra")
                txt(draw, (27, 78), "全程侧视", 21, bold=True)
                txt(draw, (899, 80), "金圈标出皮条中心", 17, SUB, anchor="ra")
                txt(draw, (932, 78), "皮条近景", 21, bold=True)
                txt(draw, (1365, 80), "跟随皮条中心", 17, SUB, anchor="ra")
                tri = (
                    Rotation.from_quat(m["rot"][i])
                    .apply(knife.reshape(-1, 3))
                    .reshape(knife.shape)
                    + m["origins"][i] * 1000
                )
                kcolor = lights(tri, [181, 197, 206], True)
                patch = xyz[i] * 1000
                wide, _ = raster(
                    patch @ mat + off,
                    color,
                    max(0.7, float(m["spacing"]) * 650 * scale),
                    tri @ mat + off,
                    kcolor,
                    w,
                    hp,
                    under,
                    zbuf,
                )
                overview = Image.fromarray(wide)
                ov = ImageDraw.Draw(overview)
                ov.line([(0, floor_px), (w, floor_px)], fill=(176, 155, 111), width=1)
                if i == len(ts) - 1 and info["landing"] == "table":
                    strip = patch[ids]
                    landing_x = (strip[np.argmin(strip[:, 1])] @ mat + off)[0]
                    ov.line(
                        (landing_x - 8, floor_px, landing_x + 8, floor_px),
                        fill=GOLD,
                        width=4,
                    )
                if ts[i] >= split:
                    tr = wide_trace[(ts >= split) & (ts <= ts[i]), :2]
                    if len(tr) > 1:
                        ov.line(list(map(tuple, tr)), fill=(179, 143, 75), width=2)
                    u, v = wide_trace[i, :2]
                    ov.ellipse((u - 8, v - 8, u + 8, v + 8), outline=GOLD, width=2)
                ov.line([(18, hp - 24), (18 + 50 * scale, hp - 24)], fill=FG, width=2)
                txt(ov, (18, hp - 49), "5 cm", 15)
                frame.paste(overview, (25, 111))
                co = np.array([close_w / 2, close_h / 2, 0]) - centers[i] @ close_mat
                local = patch @ close_mat + co
                depth_mm = close_w / (2 * magnification)
                around = (np.abs(patch - centers[i]) < depth_mm).all(axis=1)
                nearby_blade = np.all(
                    tri.min(axis=1) < centers[i] + depth_mm, axis=1
                ) & np.all(tri.max(axis=1) > centers[i] - depth_mm, axis=1)
                keep = (
                    (local[:, 0] > -9)
                    & (local[:, 0] < close_w + 9)
                    & (local[:, 1] > -9)
                    & (local[:, 1] < close_h + 9)
                )
                detail, _ = raster(
                    local[keep & around],
                    color[keep & around],
                    float(m["spacing"]) * 680 * magnification,
                    tri[nearby_blade] @ close_mat + co,
                    kcolor[nearby_blade],
                    close_w,
                    close_h,
                )
                inset = Image.fromarray(detail)
                ci = ImageDraw.Draw(inset)
                if info["landing"] == "table":
                    # Draw the cross-section through the tracked center on this oblique camera.
                    cy = close_h / 2 + (plane - centers[i, 1]) * close_mat[1, 1]
                    if 0 <= cy < close_h:
                        ci.line((0, cy, close_w, cy), fill=(174, 153, 112), width=1)
                ci.line(
                    (18, close_h - 24, 18 + 5 * magnification, close_h - 24),
                    fill=FG,
                    width=2,
                )
                txt(ci, (18, close_h - 49), "5 mm", 15)
                frame.paste(inset, (932, 111))
                phase = (
                    "沿瓜面削皮"
                    if ts[i] < split
                    else "皮条上升"
                    if i < peak
                    else "到达最高点"
                    if i == peak
                    else contact
                    if i == len(ts) - 1
                    else "皮条下落"
                )
                txt(draw, (28, 549), phase, 23, GOLD, True)
                txt(draw, (296, 551), f"仿真时间   {ts[i]:.1f} ms", 20)
                txt(draw, (622, 551), f"质心相对起点   {h[i]:+.2f} cm", 20)
                if i >= peak:
                    txt(
                        draw,
                        (1365, 551),
                        f"最高上升   {h[peak]:.2f} cm",
                        20,
                        GREEN,
                        anchor="ra",
                    )
                for value in np.linspace(height_min, height_max, 3):
                    y = py0 + ph - (value - height_min) / (height_max - height_min) * ph
                    draw.line((px0, y, px0 + pw, y), fill=(59, 73, 71))
                    txt(draw, (px0 - 12, y), f"{value:g}", 15, SUB, anchor="rm")
                if i:
                    draw.line(
                        list(zip(chron[: i + 1], level[: i + 1])), fill=GREEN, width=3
                    )
                for tmark, label in [
                    (split, "切断"),
                    (ts[peak], "最高点"),
                    (ts[-1], "触面"),
                ]:
                    if ts[i] >= tmark:
                        x = px0 + tmark / ts[-1] * pw
                        draw.line((x, py0, x, py0 + ph), fill=(110, 117, 100))
                        txt(draw, (x, py0 - 3), label, 15, SUB, anchor="ms")
                cx, cy = chron[i], level[i]
                draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=GOLD)
                txt(draw, (28, 590), "质心高度（cm）", 17, SUB)
                txt(draw, (px0, py0 + ph + 6), "0 ms", 15, SUB)
                txt(
                    draw,
                    (px0 + pw, py0 + ph + 6),
                    f"{ts[-1]:.0f} ms",
                    15,
                    SUB,
                    anchor="ra",
                )
                payload = frame.tobytes()
                last = i
            proc.stdin.write(payload)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg encoding failed")
    part.replace(folder / "full-flight.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    render(p.parse_args().folder)
