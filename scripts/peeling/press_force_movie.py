"""Render the matched cucumber force trials using archived material points and blade poses."""

from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from section import bevel_section


ROOT = Path(__file__).resolve().parents[2]
TRIALS = ROOT / "outputs/peeling/vertical-load-check"
OUT = ROOT / "records/peeling-env/cucumber-coarse-strip/vertical-force"
W, H, FPS = 1280, 720, 24
BG, PAPER, INK, MUTED = "#F4F2EC", "#FFFDF8", "#18332F", "#46635A"
BORDER, GRID = "#D5DCD2", "#E4E9DF"
SKIN, FLESH, SEED = "#477B41", "#CFDAAC", "#A6BA89"
STEEL, EDGE, TRAIL, TIP = "#ABC2CA", "#385662", "#803A84", "#C64A30"
WARM, COOL, GOLD = "#A63D28", "#17685D", "#D08125"
FONTDIR = Path("/usr/share/fonts/opentype/noto")


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONTDIR / f"NotoSansCJK-{weight}.ttc"), size, index=2)


def label(d, xy, s, size=20, color=INK, bold=False, anchor="lm"):
    d.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)


def dashed(d, path, ink, width=3, dash=8, gap=5):
    used = 0.0
    for a, b in zip(path[:-1], path[1:]):
        a, b = np.array(a), np.array(b)
        distance = np.linalg.norm(b - a)
        pos = 0.0
        while pos < distance - 1e-6:
            on = used < dash
            step = min((dash if on else dash + gap) - used, distance - pos)
            if on and step > 0:
                d.line(
                    [
                        tuple(a + (b - a) * pos / distance),
                        tuple(a + (b - a) * (pos + step) / distance),
                    ],
                    fill=ink,
                    width=width,
                )
            pos += step
            used = (used + step) % (dash + gap)


class Trial:
    def __init__(self, name):
        with np.load(TRIALS / name / "trajectory.npz") as a:
            self.xyz = a["rest"] * 1000
            self.skin = a["skin"]
            self.pos = a["positions"] * 1000
            self.orig = a["origins"] * 1000
            self.pose_t = a["pose_s"]
            self.rot = a["rot"]
            self.times = a["sample_s"]
            self.bins = a["window_end_s"]
            self.fy = a["window_wrench"][:, 1]
            parts = a["window_press_N"]
        mask = (self.bins > 0.150 + 1e-8) & (self.bins <= 0.280 + 1e-8)
        assert np.isclose(np.diff(np.r_[0, self.bins])[mask].sum(), 0.130)
        self.mean = self.fy[mask].mean()
        self.rear = parts[mask, 1].mean()
        self.tip_force = parts[mask, 0].mean()
        np.testing.assert_allclose(parts[:, :6].sum(axis=1), self.fy, atol=0.003)
        x, y, z = self.xyz.T
        self.deep = (abs(x) <= 3.01) & (abs(z) <= 3.01) & (y >= -9) & (y <= -6)
        self.sag = np.median((self.xyz - self.pos[-1])[self.deep, 1])

    def points(self, t):
        i = np.clip(self.times.searchsorted(t, side="right"), 1, len(self.times) - 1)
        f = np.clip((t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]), 0, 1)
        return (1 - f) * self.pos[i - 1] + f * self.pos[i]

    def blade(self, i, hull):
        return Rotation.from_quat(self.rot[i]).apply(hull) * 1000 + self.orig[i]


def viewport(xmid, ymid, scale, w=584, h=270):
    def xy(x, y):
        return ((x - xmid) * scale + w / 2, (ymid - y) * scale + h / 2)

    return xy


def dot(d, xy, r, color, outline=None):
    x, y = xy
    d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=outline, width=1)


def lower_y(poly, z):
    hits = [
        a[1] + (b[1] - a[1]) * (z - a[2]) / (b[2] - a[2])
        for a, b in zip(poly, np.roll(poly, -1, axis=0))
        if (a[2] < z) != (b[2] < z)
    ]
    return min(hits)


def slice_image(trial, index, hull, phase, side=False):
    t = trial.pose_t[index]
    transverse = phase == "fixture"
    zoom = phase == "geometry"
    xy = (
        viewport(0, -8, 12.8)
        if transverse
        else (viewport(7.5, -3.3, 28) if zoom else viewport(7, -4.0, 15.8))
    )
    scale = 12.8 if transverse else (28 if zoom else 15.8)
    im = Image.new("RGB", (584, 270), "#F7F9F2")
    d = ImageDraw.Draw(im)
    for y in range(-20, 16, 5):
        v = xy(0, y)[1]
        d.line((0, v, im.width, v), fill=GRID)
    p = trial.points(t)
    q = trial.xyz
    horizontal, normal = (0, 2) if transverse else (2, 0)
    indices = np.where(abs(q[:, normal]) < 0.1)[0]
    if transverse:
        for x0, x1 in ([(-20, -12), (12, 21)] if side else [(-20, 21)]):
            a, b = xy(x0, -12.3), xy(x1, -12.3)
            d.line([a, b], fill=EDGE, width=5)
            for x in np.arange(x0 + 0.65, x1, 1.1):
                d.line([xy(x, -12.4), xy(x - 0.55, -13.0)], fill=EDGE, width=2)
    for j in indices:
        x, y = xy(p[j, horizontal], p[j, 1])
        if -15 < x < 600 and -15 < y < 285:
            color = (
                GOLD
                if transverse and trial.deep[j]
                else (SKIN if trial.skin[j] else FLESH)
            )
            dot(d, (x, y), scale * 0.46, color, SEED if color == FLESH else None)
    gap_mm = None
    if transverse:
        # Cross bars mark the initial and current median height of the central marked material.
        initial = np.median(q[trial.deep, 1])
        now = np.median(p[trial.deep, 1])
        dashed(d, [xy(-5, initial), xy(5, initial)], TRAIL, width=2, dash=6, gap=5)
        d.line([xy(-2.8, now), xy(2.8, now)], fill="#88450C", width=3)
    else:
        poly = trial.blade(index, hull)
        edge = [xy(v[2], v[1]) for v in poly]
        d.polygon(edge, fill=STEEL)
        d.line(edge + [edge[0]], fill=EDGE, width=3, joint="curve")
        trail = [xy(v[2], v[1]) for v in trial.orig[: index + 1]]
        if len(trail) > 1:
            dashed(d, trail, "#FFFFFF", 5)
            dashed(d, trail, TRAIL, 3)
        dot(d, trail[-1], 5, TIP, "white")
        if not zoom:
            label(d, (16, 24), "← 向左走刀", 18, MUTED, True)
        if zoom:
            z_label = 7.4 if side else 14.5
            label(
                d,
                xy(z_label, (lower_y(poly, z_label) + (0.85 if side else 1.5))),
                "刀身",
                19,
                EDGE,
                True,
                "mm",
            )
            z = 10.0
            old = np.interp(
                z, trial.orig[: index + 1, 2][::-1], trial.orig[: index + 1, 1][::-1]
            )
            low = lower_y(poly, z)
            gap_mm = low - old
            a, b = xy(z, old), xy(z, low)
            d.line([a, b], fill=TIP, width=4)
            for x, y in (a, b):
                d.line((x - 8, y, x + 8, y), fill=TIP, width=3)
            dot(d, a, 4, TRAIL, "white")
    # Equal horizontal and vertical scales within each view.
    sx, sy = 16, 251
    d.rectangle((7, 226, 110, 266), fill="#F7F9F2")
    d.line((sx, sy, sx + 2 * scale, sy), fill=MUTED, width=3)
    label(d, (sx + 2 * scale + 6, sy - 1), "2 mm", 15, MUTED)
    return im, gap_mm


def page(title, subtitle):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    label(d, (34, 42), title, 38, INK, True)
    label(d, (36, 89), subtitle, 22, MUTED)
    return im, d


def caption(d, first, second):
    d.rounded_rectangle((30, 562, 1250, 694), radius=18, fill=INK)
    label(d, (55, 605), first, 29, "#FFFCED", True)
    label(d, (55, 657), second, 22, "#D2E2D6")


def trace(d, x, y, fy, i, color):
    x0, x1 = x + 3, x + 273

    def pt(j, n):
        return (x0 + (x1 - x0) * j / len(fy), y + 23 - 0.14 * n)

    d.line([pt(0, 0), pt(len(fy), 0)], fill=BORDER, width=2)
    if i > 0:
        line = [pt(1, fy[0])]
        for j, n in enumerate(fy[1:i], 2):
            line.extend([pt(j, fy[j - 2]), pt(j, n)])
        if len(line) > 1:
            d.line(line, fill=color, width=2)
        dot(d, line[-1], 4, color)


def comparison(trials, hull, i, phase):
    knife = phase != "fixture"
    a, b, s = trials
    t = a.pose_t[i]
    if phase == "motion":
        im, d = page(
            "同一条刀路，为什么刀上受力差这么多？",
            "从黄瓜侧面看，刀向左走。两组刃尖在同一时刻、同一位置，只有刀背抬起的角度不同。",
        )
    elif phase == "geometry":
        im, d = page(
            "停在同一时刻，看刃尖后方 10 毫米处",
            "紫色虚线是刃尖先前走过的路线。红色短线量的是同一位置上，刀底与这条路线的高度差。",
        )
    else:
        im, d = page(
            "保持同样的 7°，只换黄瓜底部的固定方式",
            "这次正对着走刀方向看。斜线表示固定区域，橙色标出中部同一批果肉，紫虚线是它们的起始高度。",
        )
    for pane, trial in enumerate([a, b if knife else s]):
        x = 30 + pane * 617
        color = WARM if pane == 0 else COOL
        d.rounded_rectangle(
            (x, 123, x + 602, 538), radius=17, fill=PAPER, outline=BORDER, width=2
        )
        head = (
            ["7°　刀背较低", "24°　刀背抬高"]
            if knife
            else ["7°　整个底面固定", "7°　仅固定两侧"]
        )[pane]
        label(d, (x + 17, 155), head, 27, color, True)
        mode = f"{t*1000:.0f} ms" if phase != "geometry" else "280 ms · 放大"
        label(d, (x + 583, 156), mode, 19, MUTED, anchor="rm")
        view, gap = slice_image(trial, i, hull, phase, side=pane == 1)
        im.paste(view, (x + 9, 184))
        if phase == "motion":
            value = "—" if i == 0 else f"{trial.fy[i-1]:+.0f} N"
            label(d, (x + 17, 481), value, 31, color, True)
            label(d, (x + 17, 517), "竖直反力 · 每 5 ms 平均", 17, MUTED)
            trace(d, x + 305, 489, trial.fy, i, color)
        elif phase == "geometry":
            relation = "低" if gap < 0 else "高"
            label(
                d,
                (x + 17, 483),
                f"刀底比旧路线{relation} {abs(gap):.2f} mm",
                24,
                color,
                True,
            )
            label(
                d,
                (x + 17, 518),
                f"这段平削中，黄瓜向上顶刀的平均力为 {trial.mean:.0f} N",
                18,
                MUTED,
            )
        else:
            now = trial.points(t)
            sag = np.median((trial.xyz - now)[trial.deep, 1])
            label(
                d,
                (x + 17, 483),
                (
                    f"中部果肉下沉 {sag:.2f} mm"
                    if sag >= 0
                    else f"中部果肉上移 {-sag:.2f} mm"
                ),
                23,
                color,
                True,
            )
            label(
                d,
                (x + 17, 518),
                f"150–280 ms 平均竖直反力   {trial.mean:.0f} N",
                18,
                MUTED,
            )
    if phase == "motion":
        if t < 0.15:
            caption(
                d,
                "先盯住红点。两边的刀刃都先斜着进入黄瓜，再向左平削。",
                "深绿色是瓜皮，浅绿色是果肉，蓝灰色是刀身。反力为正，表示黄瓜在向上顶刀。",
            )
        else:
            caption(
                d,
                "刃尖已经进入平削段。看左边，跟上来的刀身也在往下压。",
                "两边走刀速度都是 50 mm/s，中点刀深都是 3.8 mm。下方曲线和读数使用相同的力刻度。",
            )
    elif phase == "geometry":
        caption(
            d,
            f"左边的刀身又把瓜肉往下压。约 {a.mean:.0f} N 里，约 {a.rear:.0f} N 来自刃尖后方的刀面。",
            f"刃尖附近约 {a.tip_force:.0f} N。右边抬高刀背，同一段的平均竖直反力降到 {b.mean:.0f} N。",
        )
    else:
        caption(
            d,
            "只固定两侧，中间的果肉能往下让，顶回刀上的力也就小了。",
            "观察橙色果肉相对紫虚线的位置。下沉量取中部标记区域的中位数。",
        )
    return im


def end_card(trials):
    a, b, s = trials
    im, d = page(
        "同一深度的刀，瓜肉受到的挤压可以很不同",
        "黄瓜仿真回放   /   走刀速度 50 mm/s   /   以下均为 150–280 ms 内黄瓜对刀的平均竖直反力",
    )
    for j, (name, mean, explain, color) in enumerate(
        [
            ("刀背较低，底面固定", a.mean, "后方刀面把果肉继续往下压。", WARM),
            ("抬高刀背，底面固定", b.mean, "刀身对先前进刀区域的挤压减轻。", COOL),
            (
                "刀背较低，只固定两侧",
                s.mean,
                "果肉有了下沉空间，实际削到的材料也随之改变。",
                COOL,
            ),
        ]
    ):
        y = 133 + j * 123
        d.rounded_rectangle(
            (30, y, 1250, y + 108), radius=16, fill=PAPER, outline=BORDER, width=2
        )
        label(d, (56, y + 52), f"{mean:.0f} N", 38, color, True)
        label(d, (243, y + 36), name, 26, INK, True)
        label(d, (243, y + 78), explain, 21, MUTED)
    caption(
        d,
        "原 7° 整趟走刀平均为 152 N，包含进刀、平削和出刀三个阶段。",
        "本片比较挤压力。24° 组在后续出刀时出现局部体积翻转，未得到完整削片。",
    )
    return im


def main():
    trials = [Trial(n) for n in ("baseline", "raised-spine", "side-support")]
    a = trials[0]
    for trial in trials:
        np.testing.assert_allclose(a.pose_t, trial.pose_t, atol=1e-10)
        np.testing.assert_allclose(a.orig, trial.orig, atol=1e-7)
        np.testing.assert_allclose(a.xyz, trial.xyz, atol=1e-7)
        np.testing.assert_allclose(a.pose_t[1:], trial.bins, atol=1e-9)
    np.testing.assert_allclose(a.rot, trials[2].rot, atol=1e-10)
    with np.load(ROOT / "outputs/peeling/feed-50/cucumber/motion.npz") as m:
        hull, _ = bevel_section(m["verts"], m["faces"], visible_length=0.025)
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "explained.mp4"
    temp = output.with_suffix(".tmp.mp4")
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
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:

        def hold(frame, count):
            data = frame.tobytes()
            for _ in range(count):
                encoder.stdin.write(data)

        for i in range(len(a.pose_t)):
            hold(comparison(trials, hull, i, "motion"), (24 if i == 0 else 5))
        hold(comparison(trials, hull, len(a.pose_t) - 1, "geometry"), 8 * FPS)
        for i in range(len(a.pose_t)):
            hold(
                comparison(trials, hull, i, "fixture"),
                (24 if i == 0 else (70 if i == len(a.pose_t) - 1 else 3)),
            )
        hold(end_card(trials), 7 * FPS)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg encoding failed")
    temp.replace(output)


if __name__ == "__main__":
    main()
