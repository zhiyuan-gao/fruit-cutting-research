"""Whole held cucumber and a magnified view of the measured serial trial."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from movie import W, H, write, raster, make_view, blade
from serial_report import summarize


def overview(held):
    width, height = 758, 410
    right = np.array([0.20, 0, -0.98])
    right /= np.linalg.norm(right)
    view = np.array([0.98, 0.85, 0.20])
    view /= np.linalg.norm(view)
    up = np.cross(view, right)
    scale = 2.17
    transform = np.array([right, up, view]).T * np.array([scale, -scale, scale])
    offset = np.array([width * 0.51, height * 0.54, 0])
    tri = held["vertices"][held["faces"]] * 1000
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-13)
    lighting = 0.61 + 0.37 * np.maximum(0.0, normal @ np.array([0.23, 0.93, 0.28]))
    colors = (lighting[:, None] * [91, 147, 73]).astype("uint8")
    bg, depth = raster(
        np.empty((0, 3)),
        np.empty((0, 3), dtype="u1"),
        1.0,
        tri @ transform + offset,
        colors,
        width,
        height,
    )
    return bg, depth, transform, offset, scale


def render(file, held, out):
    d = dict(np.load(file))
    skin = d["skin"]
    colors = np.where(skin[:, None], [[99, 158, 83]], [[217, 225, 163]]).astype("uint8")
    bg, zbuf, tf, offset, scale = overview(np.load(held))
    width, height = bg.shape[1], bg.shape[0]
    local = d["verts"][d["faces"]] * 1000
    front, frontcol = blade(d, False)
    outcomes = summarize(d)
    pipe = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for i, step in enumerate(d["frames"]):
        im = Image.new("RGB", (W, H), (15, 25, 26))
        draw = ImageDraw.Draw(im)
        write(draw, (36, 20), "同一根黄瓜，连续两次走刀", 41, bold=True)
        write(
            draw,
            (37, 86),
            f"两条相邻刀路  /  横向间距 9 mm  /  刀脊角 {float(d['pitch']):g}°",
            25,
            (169, 208, 152),
        )
        write(draw, (36, 148), "整瓜与刀具", 23, bold=True)
        write(draw, (816, 148), "接触区域放大", 23, bold=True)
        r = Rotation.from_quat(d["rot"][i])
        xyz = d["x"][i] * 1000
        tri = (
            r.apply(local.reshape(-1, 3)).reshape(local.shape) + d["origins"][i] * 1000
        )
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-12)
        col = (
            (0.65 + 0.33 * abs(normal @ np.array([0.23, 0.93, 0.28])))[:, None]
            * [189, 204, 212]
        ).astype("uint8")
        whole, _ = raster(
            xyz @ tf + offset,
            colors,
            float(d["spacing"]) * scale * 700,
            tri @ tf + offset,
            col,
            width,
            height,
            bg,
            zbuf,
        )
        im.paste(Image.fromarray(whole), (36, 190))
        close = make_view(d, i, False, front, frontcol, colors, 16.0, panel_width=604)
        im.paste(close, (816, 190))
        stroke = np.searchsorted(d["stroke_starts"], step, side="right") - 1
        phase = (
            "沿表面走刀"
            if step <= d["stroke_phases"][stroke, 0]
            else (
                "抬刀退出"
                if step <= d["stroke_phases"][stroke, 2]
                else "移至下一刀起点"
            )
        )
        write(
            draw,
            (36, 618),
            f"第 {stroke + 1} 刀  ·  {phase}     仿真时间 {1000 * step * d['dt']:.0f} ms",
            24,
        )
        write(
            draw,
            (36, 665),
            "整瓜由夹具固定，接触区域内的皮和肉参与动力学计算。两次走刀共用同一份材料状态。",
            20,
            (164, 182, 177),
        )
        if np.any(d["min_j"][:step] <= 0):
            write(
                draw,
                (36, 715),
                "检测到局部材料翻转，本段仅供诊断",
                24,
                (249, 175, 118),
                True,
            )
        elif np.any(d["inside"][:step] > 0) or np.any(d["crossings"][:step] > 0):
            write(
                draw,
                (36, 715),
                "检测到粒子进入刀身，本段仅供诊断",
                24,
                (249, 175, 118),
                True,
            )
        elif i == len(d["frames"]) - 1:
            row = outcomes[-1]
            write(
                draw,
                (36, 715),
                f"第二刀新增 {row['new_detached_components']} 个独立材料块",
                24,
                (222, 211, 151),
                True,
            )
        for _ in range(30 if i in (0, len(d["frames"]) - 1) else 2):
            pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
