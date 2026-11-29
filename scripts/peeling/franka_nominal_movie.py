"""Encode a full nominal episode with Isaac views and a material cross-section."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from franka_trial import WORLD, ORIGIN


def movie(folder):
    meta = json.loads((folder / "result.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    with (folder / "stroke.csv").open() as src:
        rows = list(csv.DictReader(src))
    source = np.load(folder / "trajectory.npz")
    times = source["sample_s"]
    signals = source["signals"]
    waypoints = source["geometric_target_m"] if "geometric_target_m" in source else None
    if waypoints is not None:
        action_times = source["action_time_s"]
        phases = source["action_phase"]
    xyz = source["particles"]
    poses = source["links"][:, list(source["body_names"]).index("Knife")]
    skin, tris, vertices = source["skin"], source["faces"], source["verts"]
    times = np.asarray(times)
    if len(times) != len(rows) or len(list((folder / "frames").glob("*.jpg"))) != len(
        times
    ):
        raise ValueError("Camera and material timelines differ")
    fonts = Path("/usr/share/fonts/opentype/noto")

    def font(n, b=False):
        return ImageFont.truetype(
            str(fonts / ("NotoSansCJK-Bold.ttc" if b else "NotoSansCJK-Regular.ttc")),
            n,
            index=2,
        )

    heading, body, small = font(28, True), font(21), font(17)
    result = (
        f"切下主片  {audit['main_strip_rest_length_mm']:.1f} mm，含 {audit['main_strip_flesh_points']} 个果肉点"
        if audit["main_strip_skin_points"] > 1 and audit["main_strip_flesh_points"] > 0
        else "未得到独立的带肉皮条"
    )
    phase_names = {
        "entry": "进刀",
        "peel": "平削",
        "exit": "出刀",
        "withdraw": "抬刀与停留",
    }
    dest = folder / "nominal.mp4"
    tmp = dest.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "19",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:

        def encode(i, slow):
            rec = rows[i]
            t = times[i]
            p = poses[i]
            frame = Image.new("RGB", (1280, 800), "#faf9f2")
            d = ImageDraw.Draw(frame)
            d.rectangle((0, 0, 1280, 58), fill="#183b32")
            d.text(
                (20, 28),
                "Franka  ·  黄瓜标称平削",
                font=heading,
                fill="white",
                anchor="lm",
            )
            d.text(
                (1256, 28),
                f"{'四倍慢放' if slow else '实速'}     {t:.2f} s     {phase_names[rec['phase']]}",
                font=body,
                fill="white",
                anchor="rm",
            )
            with Image.open(folder / "frames" / f"{i:04d}.jpg") as cameras:
                frame.paste(cameras, (0, 58))
            for x, label in [(0, "机械臂"), (640, "黄瓜与刀具")]:
                d.rectangle((x + 9, 68, x + 159, 99), fill="#213a34")
                d.text((x + 18, 83), label, font=small, fill="white", anchor="lm")
            d.text((16, 496), "刀口纵剖面", font=body, fill="#203c34", anchor="lm")
            d.text(
                (160, 496),
                "红点为实际刀刃，蓝十字为当前控制指令。"
                + ("紫圈为本次要到达的路点。" if waypoints is not None else ""),
                font=small,
                fill="#41564a",
                anchor="lm",
            )
            # Crop to the central 1 mm of the moving material. Pixel size is isotropic.
            left, top, w, h = 16, 520, 750, 256
            cross = Image.new("RGB", (w, h), "#f4f2e8")
            pen = ImageDraw.Draw(cross)
            scale = 13

            def project(v):
                return (w * 0.5 - 1000 * v[2] * scale, 99 - 1000 * v[1] * scale)

            mask = abs(xyz[i, :, 0]) <= 0.0006
            for point, is_skin in zip(xyz[i, mask], skin[mask]):
                px, py = project(point)
                if -7 < px < w + 7 and -7 < py < h + 7:
                    pen.ellipse(
                        (px - 5, py - 5, px + 5, py + 5),
                        fill="#5b923d" if is_skin else "#ded59a",
                    )
            origin = WORLD.inv().apply(p[:3] - ORIGIN)
            rot = WORLD.inv() * Rotation.from_quat(np.roll(p[3:], -1))
            geometry = rot.apply(vertices) + origin
            for tri in geometry[tris]:
                if tri[:, 0].min() > 0 or tri[:, 0].max() < 0:
                    continue
                hits = []
                for a, b in zip(tri, tri[[1, 2, 0]]):
                    if (a[0] <= 0) != (b[0] <= 0):
                        hits.append(project(a + a[0] / (a[0] - b[0]) * (b - a)))
                if len(hits) == 2:
                    pen.line(hits, fill="#414755", width=3)
            # Mark the measured center of the sharp edge. Its projection onto
            # this central section can differ from the actual local cross-section.
            ex, ey = project(origin)
            pen.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill="#ae3c26")
            command_pos = (
                signals[max(0, round(t / meta["coupling_step_s"]) - 1), 1:4]
                if i
                else origin
            )
            gx, gy = project(command_pos)
            if waypoints is not None:
                # A boundary frame shows the command that ended at its timestamp.
                j = max(0, np.searchsorted(action_times, t - 1e-9) - 1)
                wx, wy = project(waypoints[j])
                pen.ellipse(
                    (wx - 9, wy - 9, wx + 9, wy + 9), outline="#793590", width=3
                )
            pen.line([(gx - 7, gy), (gx + 7, gy)], fill="#21659b", width=2)
            pen.line([(gx, gy - 7), (gx, gy + 7)], fill="#21659b", width=2)
            frame.paste(cross, (left, top))
            d.text((793, 529), "刀刃实际运动", font=body, fill="#213b31")
            stats = [
                f"沿瓜面轴向前进   {(float(rec['feed_coordinate_mm']) - float(rows[0]['feed_coordinate_mm'])):.1f} mm",
                f"刀具接触反力   {float(rec['force_N']):.2f} N",
                f"距皮肉分界的估计深度   {float(rec['flesh_depth_est_mm']):+.2f} mm",
                "正值在果肉侧；深度由刀前方材料点估计。",
            ]
            if waypoints is not None:
                remaining_mm = 1000 * np.linalg.norm(waypoints[j] - origin)
                stats.append(
                    f"到{phase_names[phases[j]]}目标的距离   {remaining_mm:.1f} mm"
                )
            for j, line in enumerate(stats):
                d.text((793, 573 + 32 * j), line, font=small, fill="#30493d")
            if i == len(times) - 1:
                d.text((793, 722), result, font=body, fill="#8d3c23")
            return frame.tobytes()

        for slow in (False, True):
            order = np.minimum(
                np.rint(
                    np.arange(0, times[-1] + 0.0001, 1 / (100 if slow else 25)) / 0.02
                ).astype(int),
                len(times) - 1,
            )
            for i in order:
                writer.stdin.write(encode(i, slow))
            raw = encode(len(times) - 1, slow)
            for _ in range(33):
                writer.stdin.write(raw)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg failed")
    tmp.replace(dest)
    source.close()
    print(f"Saved {dest}, {meta['ticks']} physics coupling steps")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    movie(p.parse_args().folder)
