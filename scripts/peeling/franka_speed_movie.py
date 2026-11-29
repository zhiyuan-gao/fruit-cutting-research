"""Synchronized central material section from the four measured optimization runs."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def movie(study):
    names = [
        ("reference", "原设置复跑"),
        ("window", "移动区域"),
        ("grouped", "GPU 汇总写入"),
        ("combined", "两者组合"),
    ]
    runs = []
    for key, title in names:
        folder = study / key
        with np.load(folder / "stroke.npz") as d:
            sel = np.flatnonzero(abs(d["rest"][:, 0]) < 0.0006)
            skin = d["skin"]
            labels = d["sample_pieces"]
            detached = []
            for group in labels:
                body = np.bincount(group).argmax()
                peel_count = np.bincount(group, weights=skin, minlength=group.max() + 1)
                pulp_count = np.bincount(
                    group, weights=~skin, minlength=len(peel_count)
                )
                valid = (peel_count > 0) & (pulp_count > 0)
                valid[body] = False
                detached.append(valid[group[sel]])
            t = d["trace"][d["frame_index"]]
            runs.append(
                (
                    title,
                    t,
                    d["particles"][:, sel, 1:] * 1000,
                    skin[sel],
                    detached,
                    json.loads((folder / "result.json").read_text()),
                    json.loads((folder / "strip-length.json").read_text())["longest"][
                        "length_mm"
                    ],
                )
            )

    def font(sz):
        return ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", sz, index=2
        )

    titlefont, bodyfont, small = font(24), font(20), font(16)
    width, height = 1120, 700
    tmp = study / "comparison.tmp.mp4"
    total = max(r[1][-1, 0] for r in runs)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in range(int(np.ceil(total * 100)) + 32):
            now = min(total, frame / 100)
            image = Image.new("RGB", (width, height), "#faf9f4")
            draw = ImageDraw.Draw(image)
            draw.text(
                (20, 7),
                f"同一条 60 mm 刀路：四组三维 MPM 实测剖面     {now:.2f} s",
                font=titlefont,
                fill="#163d34",
            )
            draw.text(
                (20, 45),
                "绿为皮，浅黄为肉，红点为刀刃中心，橙色标出已独立的带肉片。画面固定在瓜身附近，慢放 4 倍。",
                font=small,
                fill="#375147",
            )
            for j, (name, t, yz, skin, detached, report, strip) in enumerate(runs):
                k = np.searchsorted(t[:, 0], now + 1e-9, side="right") - 1
                k = max(0, min(k, len(t) - 1))
                panel = Image.new("RGB", (548, 300), "#f0eee5")
                pen = ImageDraw.Draw(panel)
                pen.text((8, 2), name, font=titlefont, fill="#163d34")
                distance = (t[0, 3] - t[k, 3]) * 1000
                pen.text(
                    (525, 8),
                    f"{distance:.1f} / 60 mm",
                    font=bodyfont,
                    fill="#334b41",
                    anchor="ra",
                )
                y, z = yz[k].T
                u = (38 - z) * 5.8 + 8
                v = 196 - y * 5.8
                for px, py, is_skin, freed in zip(u, v, skin, detached[k], strict=True):
                    if 4 < px < 544 and 39 < py < 272:
                        color = (
                            "#c66b21" if freed else "#588747" if is_skin else "#d6be77"
                        )
                        pen.ellipse(
                            (px - 1.9, py - 1.9, px + 1.9, py + 1.9), fill=color
                        )
                px = (38 - t[k, 3] * 1000) * 5.8 + 8
                py = 196 - t[k, 2] * 5800
                pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#aa3529")
                if k == len(t) - 1:
                    status = (
                        "到达终点"
                        if report["reached_endpoint"]
                        else "在此停止，保留最后有效帧"
                    )
                    pen.text(
                        (8, 272),
                        f"{status}，独立带肉皮条 {strip:.0f} mm",
                        font=small,
                        fill="#813d29",
                    )
                image.paste(panel, (8 + j % 2 * 556, 78 + j // 2 * 308))
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    tmp.replace(study / "comparison.mp4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    movie(p.parse_args().study)
