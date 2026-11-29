"""Render the same measured trajectory in an oblique view and a longitudinal section."""

from pathlib import Path
import subprocess
import sys

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from fruit_setup import NAMES, recorded_cases, stroke_depth, tissue_colors
from report import analyze
from section import bevel_section

W, H = 1440, 800
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD = FONT.replace("Regular", "Bold")


def write(draw, xy, text, size, color=(221, 230, 226), bold=False):
    draw.text(
        xy,
        text,
        fill=color,
        font=ImageFont.truetype(BOLD if bold else FONT, size, index=2),
    )


@njit(cache=True)
def raster(uv, colors, radius, tri, color_tri, width, height, under=None, depth=None):
    im = np.empty((height, width, 3), np.uint8)
    buf = np.full((height, width), -1.0e9)
    for y in range(height):
        im[y, :, 0] = 23 + y * 5 // height
        im[y, :, 1] = 34 + y * 6 // height
        im[y, :, 2] = 35 + y * 6 // height
    if under is not None and depth is not None:
        im[:] = under
        buf[:] = depth
    for p in range(len(uv)):
        x, y, z = uv[p]
        for j in range(max(0, int(y - radius)), min(height, int(y + radius) + 1)):
            dy = (y - j) / radius
            for i in range(max(0, int(x - radius)), min(width, int(x + radius) + 1)):
                dx = (i - x) / radius
                q = 1 - dx * dx - dy * dy
                if q <= 0:
                    continue
                nz = np.sqrt(q)
                zz = z + radius * nz
                if zz > buf[j, i]:
                    buf[j, i] = zz
                    light = 0.78 + 0.22 * max(0.0, -0.4 * dx + 0.65 * dy + 0.65 * nz)
                    for c in range(3):
                        im[j, i, c] = colors[p, c] * light
    for f in range(len(tri)):
        a, b, c = tri[f]
        u = b - a
        v = c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-8:
            continue
        for j in range(
            max(0, int(min(a[1], b[1], c[1]))),
            min(height, int(max(a[1], b[1], c[1])) + 1),
        ):
            for i in range(
                max(0, int(min(a[0], b[0], c[0]))),
                min(width, int(max(a[0], b[0], c[0])) + 1),
            ):
                t = ((i - a[0]) * v[1] - (j - a[1]) * v[0]) / det
                s = ((j - a[1]) * u[0] - (i - a[0]) * u[1]) / det
                zz = a[2] + t * u[2] + s * v[2]
                if min(t, s) >= 0 and t + s <= 1 and zz > buf[j, i]:
                    buf[j, i] = zz
                    im[j, i] = color_tri[f]
    return im, buf


def cut_polygon(poly, axis, level, sign):
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        va, vb = sign * (a[axis] - level), sign * (b[axis] - level)
        if va >= 0:
            out.append(a)
        if (va >= 0) != (vb >= 0):
            out.append(a + (b - a) * va / (va - vb))
    return out


def blade(d, section):
    if section:
        v, f = bevel_section(d["verts"], d["faces"])
        return v[f] * 1000, np.tile([173, 195, 201], (len(f), 1)).astype("uint8")
    tri = []
    cols = []
    for face in d["verts"][d["faces"]] * 1000:
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= max(1e-16, np.linalg.norm(normal))
        p = list(face)
        width = 0.35 if section else 20.0
        for axis, val, sign in [(0, -width, 1), (0, width, -1), (2, 9.0, -1)]:
            p = cut_polygon(p, axis, val, sign)
            if not p:
                break
        for i in range(1, len(p) - 1):
            tri.append([p[0], p[i], p[i + 1]])
            cols.append(np.array([160, 183, 193]) * (0.79 + 0.21 * abs(normal[1])))
    return np.array(tri), np.array(cols).astype("uint8")


def make_view(
    data,
    frame,
    section,
    tri,
    color_tri,
    colors,
    vertical_top,
    panel_width=None,
    center_mm=None,
):
    width = panel_width or (600 if section else 760)
    height = 410
    xyz = data["x"][frame] * 1000
    if section:
        basis = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.0]])
        mask = (
            abs(xyz[:, 0] - 1000 * float(data.get("lane", 0)))
            < float(data["spacing"]) * 720
        )
    else:
        right = np.array([0.42, 0, -0.908])
        right /= np.linalg.norm(right)
        view = np.array([0.908, 0.38, 0.42])
        view /= np.linalg.norm(view)
        up = np.cross(view, right)
        basis = np.vstack((right, up, view))
        mask = np.ones(len(xyz), bool)
    top = vertical_top if not section else max(13.0, vertical_top * 0.92)
    bottom = -13.0 if section else -16.0
    scale = min((width - 42) / (46 if section else 54), (height - 26) / (top - bottom))
    offset = np.array([width * 0.5, (height + (top + bottom) * scale) * 0.5, 0])
    transform = basis.T * np.array([scale, -scale, scale])
    if center_mm is not None:
        offset = np.array([width / 2, height / 2, 0]) - center_mm @ transform
    rot = Rotation.from_quat(data["rot"][frame])
    tris = (
        rot.apply(tri.reshape(-1, 3)).reshape(tri.shape) + data["origins"][frame] * 1000
    )
    uv = xyz[mask] @ transform + offset
    pixels, _ = raster(
        uv,
        colors[mask],
        float(data["spacing"]) * scale * 690,
        tris @ transform + offset,
        color_tri,
        width,
        height,
    )
    im = Image.fromarray(pixels)
    dr = ImageDraw.Draw(im)
    if section:
        tip = data["origins"][frame] * 1000 @ transform + offset
        tx, ty = tip[:2]
        r = 3.0
        dr.ellipse((tx - r, ty - r, tx + r, ty + r), fill=(255, 183, 83))
        dr.line(
            (tx, ty - 3, tx + 12, ty - 25, tx + 26, ty - 25),
            fill=(255, 183, 83),
            width=2,
        )
        write(dr, (tx + 27, ty - 41), "刀刃", 16, (255, 203, 124))
    dr.line(
        (18, height - 20, 18 + 5 * scale, height - 20), fill=(211, 224, 216), width=2
    )
    write(dr, (17, height - 48), "5 mm", 15)
    return im


def fruit_overview(held, fruit, peel_rgb):
    """Render the stationary shell outside the simulated patch once, with a depth buffer."""
    width, height = 430, 410
    triangles = held["vertices"][held["faces"]] * 1000
    palette = np.tile(peel_rgb, (len(triangles), 1))
    if "stem_vertices" in held:
        stem = held["stem_vertices"][held["stem_faces"]] * 1000
        triangles = np.concatenate([triangles, stem])
        palette = np.concatenate([palette, np.tile([91, 60, 32], (len(stem), 1))])
    view = np.array([0.85, 0.34, 0.40] if fruit == "apple" else [0.83, 0.32, -0.45])
    view /= np.linalg.norm(view)
    up = np.array([0, 0, 1.0]) if fruit == "apple" else np.array([0, 1.0, 0])
    right = np.cross(up, view)
    right /= np.linalg.norm(right)
    basis = np.stack((right, -np.cross(view, right), view)).T
    projected = triangles.reshape(-1, 3) @ basis
    scale = min(
        (width - 32) / np.ptp(projected[:, 0]), (height - 54) / np.ptp(projected[:, 1])
    )
    offset = (
        np.array([width / 2, height / 2 + 8, 0])
        - (projected.max(0) + projected.min(0)) * scale / 2
    )
    normal = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-16)
    light = 0.68 + 0.32 * np.maximum(0, normal @ np.array([0.38, 0.84, 0.38]))
    bg, zbuf = raster(
        np.empty((0, 3)),
        np.empty((0, 3), dtype="u1"),
        1,
        projected.reshape(triangles.shape) * scale + offset,
        (palette * light[:, None]).astype("u1"),
        width,
        height,
    )
    return bg, zbuf, basis * scale, offset, scale


def whole_frame(d, i, colors, knife_tri, overview):
    bg, zbuf, transform, offset, scale = overview
    rot = Rotation.from_quat(d["rot"][i])
    tri = (
        rot.apply(knife_tri.reshape(-1, 3)).reshape(knife_tri.shape)
        + d["origins"][i] * 1000
    )
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-16)
    light = 0.65 + 0.33 * np.abs(normal @ np.array([0.23, 0.93, 0.28]))
    pixels, _ = raster(
        d["x"][i] * 1000 @ transform + offset,
        colors,
        float(d["spacing"]) * scale * 700,
        tri @ transform + offset,
        (light[:, None] * [189, 204, 212]).astype("u1"),
        bg.shape[1],
        bg.shape[0],
        bg,
        zbuf,
    )
    return Image.fromarray(pixels)


def movie(folder, out, cases=None):
    fps = 24
    ff = subprocess.Popen(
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
            str(fps),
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
    overview = None
    for case in cases or recorded_cases(folder):
        title = {
            "air": "空走",
            "shallow": "浅削",
            "middle": "中间刀深",
            "deep": "深削",
        }[case]
        with np.load(folder / (case + ".npz")) as file:
            d = dict(file)
        r = analyze(d)
        skin = d["skin"]
        fruit = str(d.get("fruit", "cucumber"))
        depth_mm = float(d.get("command_depth_m", stroke_depth(fruit, case))) * 1000
        depth = (
            f"高出表面 {abs(depth_mm):g} mm"
            if depth_mm < 0
            else f"指令深度 {depth_mm:g} mm"
        )
        palette = (
            tissue_colors(fruit)
            if fruit != "cucumber"
            else np.array([[99, 158, 83], [217, 225, 163]])
        )
        colors = np.where(skin[:, None], palette[0], palette[1]).astype("uint8")
        if fruit != "cucumber" and overview is None:
            with np.load(folder / "held.npz") as held:
                overview = fruit_overview(held, fruit, palette[0])
        knife_tri = d["verts"][d["faces"]] * 1000
        meshes = [blade(d, s) for s in (False, True)]
        maxh = np.percentile(d["x"][:, :, 1], 99.95, axis=1) * 1000
        ceiling = np.maximum(14.0, np.maximum(maxh, d["origins"][:, 1] * 1000) + 4.0)
        tops = np.convolve(
            np.pad(ceiling, 2, mode="edge"), np.ones(5) / 5, mode="valid"
        )
        for i, step in enumerate(d["frames"]):
            top = tops[i]
            im = Image.new("RGB", (W, H), (15, 25, 26))
            draw = ImageDraw.Draw(im)
            write(draw, (38, 16), NAMES[fruit] + "削皮  /  单刀深度对照", 42, bold=True)
            write(draw, (40, 82), title + "     " + depth, 26, (167, 208, 151))
            if overview is None:
                panels = [(38, 760, "斜上方近景"), (820, 600, "沿刀路的中央截面")]
            else:
                write(draw, (38, 143), "整果与刀具", 22, bold=True)
                im.paste(whole_frame(d, i, colors, knife_tri, overview), (38, 186))
                panels = [(482, 482, "刀口附近"), (978, 430, "沿刀路的中央截面")]
            for k, ((left, width, label), (tri, col)) in enumerate(zip(panels, meshes)):
                write(draw, (left, 143), label, 22, bold=True)
                im.paste(
                    make_view(d, i, bool(k), tri, col, colors, top, panel_width=width),
                    (left, 186),
                )
            phase = (
                "沿表面走刀"
                if step <= d["phases"][0]
                else ("抬刀退出" if step <= d["phases"][1] else "撤刀后观察")
            )
            n = np.count_nonzero((d["break_step"] > 0) & (d["break_step"] <= step))
            write(
                draw,
                (40, 610),
                f"{phase}     仿真时间 {1000 * step * d['dt']:.1f} ms     刀刃已切断 {n} 条相邻粒子连接",
                23,
            )
            write(
                draw,
                (40, 662),
                {
                    "apple": "红色为苹果皮，米黄色为果肉",
                    "avocado": "深绿色为牛油果皮，黄绿色为果肉",
                    "cucumber": "绿色为黄瓜皮，浅黄色为果肉",
                }[fruit]
                + (
                    "。灰蓝色为刀。截面取自刀路中央。"
                    if overview is None
                    else "。整果视图显示完整刀具，刀路周围的组织参与形变。"
                ),
                20,
                (163, 180, 176),
            )
            if np.any(d["min_j"][:step] <= 0):
                write(
                    draw,
                    (830, 716),
                    "局部体积翻转 · 诊断回放",
                    21,
                    (255, 174, 120),
                    True,
                )
            elif np.any(d["crossings"][:step]) or np.any(d["inside"][:step]):
                write(
                    draw,
                    (830, 716),
                    "检测到粒子穿入刀面 · 诊断回放",
                    21,
                    (255, 174, 120),
                    True,
                )
            if i >= len(d["frames"]) - 2:
                if len(r["components"]) == 1:
                    line = "没有材料脱离"
                elif r["strip_length_mm"] < 10:
                    line = f"仅有碎块脱离，最大块沿刀路长 {r['strip_length_mm']:.1f} mm"
                else:
                    line = f"主皮条长 {r['strip_length_mm']:.1f} mm，其中果肉占 {r['pulp_volume_pct']:.1f}%（按体积）"
                write(draw, (40, 712), line, 26, (228, 211, 151), True)
            copies = 26 if i == 0 else (42 if i == len(d["frames"]) - 1 else 1)
            for _ in range(copies):
                ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    movie(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
