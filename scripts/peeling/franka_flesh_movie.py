"""Show the entry decision on the measured MPM section beside the Franka replay."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


def movie(folder):
    report = json.loads((folder / "result.json").read_text())
    preplanned = not report.get("feedback_entry", True)
    with np.load(folder / "stroke.npz") as d:
        contacts = (
            d["contacting_pulp_points"] if "contacting_pulp_points" in d else None
        )
        trace, idx, xyz, skin, verts, faces, phases = [
            d[k]
            for k in (
                "trace",
                "frame_index",
                "particles",
                "skin",
                "verts",
                "faces",
                "phase",
            )
        ]
    long_stroke = report.get("start_mm", 14.0) - report.get("end_mm", -14.0) > 28.01
    if long_stroke:
        from franka_strip_length import measure

        lengths = measure(folder)
        strip, partial = lengths["longest"], lengths["partial_cut_surface"]
        with np.load(folder / "stroke.npz") as d:
            rest = d["rest"]
            labels = d["component_ids"]
            final_piece = labels == strip["component_id"]
            intact = d["edges"][d["break_tick"] == 0]
        final_lengths = np.linalg.norm(
            xyz[-1, intact[:, 1]] - xyz[-1, intact[:, 0]], axis=1
        )
        original_lengths = np.linalg.norm(
            rest[intact[:, 1]] - rest[intact[:, 0]], axis=1
        )
        stretched = intact[
            (labels[intact[:, 0]] == np.bincount(labels).argmax())
            & (final_lengths > 10 * original_lengths)
        ]
        center_slice = abs(rest[:, 0]) < 0.0007
        # Isolated one-point crumbs must not zoom the entire view out.
        frame_slice = center_slice & (np.bincount(labels)[labels] >= 8)
    event = report["entry"]
    gate = (
        None if event is None else int(np.argmin(abs(trace[idx, 0] - event["time_s"])))
    )
    if gate is not None and not np.isclose(trace[idx[gate], 0], event["time_s"]):
        raise ValueError("Missing admission frame")
    if len(list((folder / "frames").glob("*.jpg"))) != len(idx):
        raise ValueError("Camera and material frames differ")

    def font(size, bold=False):
        return ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-"
            + ("Bold" if bold else "Regular")
            + ".ttc",
            size,
            index=2,
        )

    title, subtitle, body, small = font(26, True), font(23, True), font(20), font(17)
    names = {
        "score": "在出刀端切横口",
        "lift_score": "从横口抬刀",
        "return": "移至剥皮起点",
        "entry": "斜向入刀",
        "peel": "按预定刀路平削" if preplanned else "在果肉中平削",
        "exit": "出刀",
        "withdraw": "抬刀",
    }

    def frame(i):
        k = idx[i]
        t = trace[k, 0]
        tip = trace[k, 1:4]
        rot = Rotation.from_quat(trace[k, 4:8])
        frame = Image.new("RGB", (1280, 830), "#faf9f4")
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 1280, 53), fill="#193f36")
        draw.text(
            (18, 24),
            "Franka  ·  运动学刀路与 MPM 黄瓜",
            font=title,
            anchor="lm",
            fill="white",
        )
        draw.text(
            (1256, 25),
            f"{t:.3f} s    "
            + (
                ("测得刀刃已进肉" if preplanned else "确认进肉，开始平削")
                if i == gate
                else names[phases[k]]
            ),
            font=body,
            anchor="rm",
            fill="white",
        )
        with Image.open(folder / "frames" / f"{i:04d}.jpg") as camera:
            frame.paste(camera, (0, 53))
        draw.text(
            (18, 486),
            "沿走刀方向的材料剖面" if long_stroke else "沿走刀方向的剖面",
            font=subtitle,
            fill="#1b3a31",
        )
        draw.text(
            (285, 495),
            "绿色是皮，浅黄是肉，红点是刀刃中心。",
            font=small,
            fill="#314838",
        )
        if preplanned:
            distance = 1000 * (trace[0, 3] - tip[2])
            draw.text(
                (1256, 497),
                f"刀路  {distance:.1f} / {report['planned_axial_mm']:.1f} mm",
                font=subtitle,
                anchor="rm",
                fill="#1b3a31",
            )
        left, top, w, h = 18, 532, 755, 275
        panel = Image.new("RGB", (w, h), "#f1efe5")
        brush = ImageDraw.Draw(panel)

        pts = xyz[i]
        scale, center_z, origin_y = 15500.0, 0.0, 98.0
        if long_stroke:
            yz = pts[frame_slice, 1:]
            z_min = min(rest[:, 2].min(), yz[:, 1].min(), tip[2])
            z_max = max(rest[:, 2].max(), yz[:, 1].max(), tip[2])
            y_min = min(-0.015, yz[:, 0].min(), tip[1])
            y_max = max(0.017, yz[:, 0].max(), tip[1])
            scale = min((w - 32) / (z_max - z_min), (h - 30) / (y_max - y_min))
            center_z = (z_min + z_max) / 2
            origin_y = (h + (y_min + y_max) * scale) / 2

        def project(y, z):
            return w * 0.5 - (z - center_z) * scale, origin_y - y * scale

        sel = np.flatnonzero(center_slice if long_stroke else abs(pts[:, 0]) < 0.0007)
        detached_now = (
            long_stroke
            and strip["length_mm"] > 0
            and t >= strip["final_piece_isolated_s"]
        )
        for j in sel:
            x, y = project(pts[j, 1], pts[j, 2])
            radius = max(2, round(0.00032 * scale))
            color = "#608b40" if skin[j] else "#dbce91"
            if detached_now and final_piece[j]:
                color = "#146d65" if skin[j] else "#c99340"
            brush.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color,
            )
        tv = rot.apply(verts) + tip
        for tri in tv[faces]:
            if tri[:, 0].min() > 0 or tri[:, 0].max() < 0:
                continue
            hits = []
            for a, b in zip(tri, tri[[1, 2, 0]]):
                if (a[0] <= 0) != (b[0] <= 0):
                    cross = a + a[0] / (a[0] - b[0]) * (b - a)
                    hits.append(project(cross[1], cross[2]))
            if len(hits) == 2:
                brush.line(hits, fill="#434952", width=3)
        plane = trace[k, 10:13]
        if np.isfinite(plane).all():
            line = [
                project(tip[1] + plane[2] + plane[1] * dz, tip[2] + dz)
                for dz in (0, -0.0035)
            ]
            brush.line(line, fill="#74509b", width=4)
        cx, cy = project(tip[1], tip[2])
        brush.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill="#b33d30")
        if detached_now:
            brush.text((9, 7), "蓝绿色标出已切下的瓜皮", font=small, fill="#146d65")
        show_bridges = (
            long_stroke
            and strip["length_mm"] == 0
            and 0 < len(stretched) <= 24
            and i == len(idx) - 1
        )
        if show_bridges:
            for a, b in stretched:
                brush.line(
                    [project(*pts[a, 1:]), project(*pts[b, 1:])],
                    fill="#bc442e",
                    width=2,
                )
        frame.paste(panel, (left, top))
        draw.text((796, 527), "刀刃是否已切入果肉", font=subtitle, fill="#173c32")
        depth = trace[k, 8] * 1000
        value = f"{depth:+.2f} mm" if np.isfinite(depth) else "缺少局部界面"
        for j, s in enumerate(
            [
                f"越过皮肉分界的深度     {value}",
                f"刃心附近近期切断的果肉连接     {int(trace[k, 9])} 条",
                "紫线根据刀刃前方尚完整的皮肉分界估计。",
                (
                    f"当前采样有 {contacts[k]} 个果肉点受到刀的接触力。"
                    if preplanned and contacts is not None
                    else "正值表示刀刃进入果肉。"
                ),
            ]
        ):
            draw.text(
                (796, 573 + 34 * j), s, font=body if j < 2 else small, fill="#3d4f46"
            )
        if long_stroke and i == len(idx) - 1 and strip["length_mm"] > 0:
            # Top view in the undeformed material coordinates, so curling cannot inflate length.
            draw.rectangle((790, 525, 1275, 824), fill="#faf9f4")
            draw.text(
                (796, 528),
                ("已到终点，" if report.get("reached_endpoint") else "")
                + f"独立带肉皮条    {strip['length_mm']:.0f} mm",
                font=subtitle,
                fill="#173c32",
            )
            draw.text(
                (796, 567),
                "下图按切下前的位置展开，横向为走刀方向。",
                font=small,
                fill="#3d4f46",
            )
            points = rest[final_piece]
            scale_map = min(
                405 / (np.ptp(points[:, 2]) + 0.001),
                163 / (np.ptp(points[:, 0]) + 0.001),
            )
            z_max, x_min = points[:, 2].max(), points[:, 0].min()
            for pt, is_skin in zip(points, skin[final_piece]):
                x = 815 + (z_max - pt[2]) * scale_map
                y = 612 + (pt[0] - x_min) * scale_map
                radius = max(1, scale_map * 0.0004)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    fill="#64833a" if is_skin else "#c0a755",
                )
            draw.text(
                (796, 790),
                f"果皮 {strip['total_skin_points']} 个点，果肉 {strip['flesh_points']} 个点",
                font=small,
                fill="#314838",
            )
            return frame
        if i == gate:
            msg = (
                "已测得进肉，刀继续按预定路线前进。"
                if preplanned
                else "已满足进肉条件，下一步转为平削。"
            )
        elif i == len(idx) - 1:
            detached = any(
                c["flesh_points"] and c["skin_points"] for c in report["detached"]
            )
            msg = "已切下带肉的皮。" if detached else "未形成独立的带肉皮条。"
            if (
                long_stroke
                and not detached
                and partial
                and partial["surviving_edges_across_candidate_surface"]
            ):
                msg = (
                    f"切口上方连续瓜皮约 {partial['skin_span_mm']:.0f} mm，仍连着瓜身。"
                )
            if report["stop"] == "wall_time_budget":
                msg += "已到本次计算时间上限。"
            elif report["stop"] != "finished":
                msg += "本次提前停止。"
            elif preplanned:
                msg = "已到终点。" + msg
        else:
            msg = (
                "按预定路线继续前进。"
                if preplanned
                and phases[k] == "peel"
                and (not np.isfinite(depth) or depth <= 0)
                else ""
            )
        lines = [""]
        for char in msg:
            if draw.textlength(lines[-1] + char, font=body) > 460:
                lines.append("")
            lines[-1] += char
        draw.multiline_text(
            (796, 731), "\n".join(lines), font=body, spacing=2, fill="#914222"
        )
        if show_bridges:
            draw.text(
                (796, 780),
                f"红线为拉长超过 10 倍仍相连的 {len(stretched)} 对点（侧投影）。",
                font=small,
                fill="#914222",
            )
        return frame

    dest = folder / "nominal.mp4"
    tmp = dest.with_suffix(".tmp.mp4")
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
        "1280x830",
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
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(len(idx)):
            im = frame(i)
            if long_stroke and i == len(idx) - 1:
                im.save(folder / "strip-result.jpg", quality=94)
            if i == gate:
                im.save(folder / "flesh-entry.jpg", quality=94)
            repeat = 35 if i == gate or i == len(idx) - 1 else 1
            raw = im.tobytes()
            for _ in range(repeat):
                proc.stdin.write(raw)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    movie(parser.parse_args().folder)
