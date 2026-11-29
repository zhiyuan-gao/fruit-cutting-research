"""Compare the free-arm and MPM trajectories, including the applied wrench delay."""

import argparse
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt, font_manager

from franka_trial import WORLD, ORIGIN, HAND_TO_BLADE_P, HAND_TO_BLADE_R
from scipy.spatial.transform import Rotation


def report(base, out):
    out.mkdir(exist_ok=True, parents=True)
    names = ["air", "press", "air-peel", "peel", "ik-air", "ik-peel"]
    traces = {}
    metrics = {}
    for name in names:
        d = base / name
        with np.load(d / "trajectory.npz") as a:
            s = a["signals"]
            traces[name] = s
            assert np.isfinite(s).all()
            np.testing.assert_allclose(np.diff(s[:, 0]), 0.002, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                s[1:, 27:30], WORLD.apply(s[:-1, 7:10]), atol=1e-7
            )
            result = json.loads((d / "result.json").read_text())
            metrics[name] = dict(
                peak_force_N=result["force_peak_N"],
                min_J=result["min_J"],
                min_board_clearance_mm=result["min_board_clearance_mm"],
                simulated_s=s[-1, 0],
                solver_scene_wall_s=result["wall_s"],
                cut_bonds=result["cut_bonds"],
                components=result["component_sizes"],
            )
            names_in_scene = a["body_names"].tolist()
            hand = a["links"][:, names_in_scene.index("panda_hand")]
            knife = a["links"][:, names_in_scene.index("Knife")]
            r_hand = Rotation.from_quat(np.roll(hand[:, 3:], -1, axis=1))
            r_knife = Rotation.from_quat(np.roll(knife[:, 3:], -1, axis=1))
            predicted = hand[:, :3] + r_hand.apply(HAND_TO_BLADE_P)
            metrics[name]["max_mount_error_mm"] = float(
                np.linalg.norm(predicted - knife[:, :3], axis=1).max() * 1000
            )
            metrics[name]["max_mount_error_deg"] = float(
                np.rad2deg(
                    ((r_hand * HAND_TO_BLADE_R) * r_knife.inv()).magnitude().max()
                )
            )
            assert (
                metrics[name]["max_mount_error_mm"] < 0.05
                and metrics[name]["max_mount_error_deg"] < 0.05
            )
            if "wall_time_s" in result:
                metrics[name]["episode_wall_s"] = result["wall_time_s"]
            if name in ("air-peel", "peel", "ik-air", "ik-peel"):
                idx = np.flatnonzero(np.isclose(s[:, 0], 0.56))[0]
                at_start = a["links"][0, list(a["body_names"]).index("Knife"), :3]
                end = s[idx, 4:7]
                # World +X is the forward feed.

                actual_feed = ((ORIGIN + WORLD.apply(end))[0] - at_start[0]) * 1000
                metrics[name].update(
                    command_feed_mm=28.0,
                    actual_feed_at_560ms_mm=actual_feed,
                    min_blade_origin_height_mm=1000 * s[:, 5].min(),
                    average_actual_feed_mm_s=actual_feed / 0.56,
                )
                if len(result["component_sizes"]) > 1:
                    sizes = np.bincount(a["component_ids"])
                    free = a["component_ids"] != sizes.argmax()
                    metrics[name].update(
                        detached_skin_particles=int((free & a["skin"]).sum()),
                        detached_pulp_particles=int((free & ~a["skin"]).sum()),
                    )
    for name in ("air-peel", "ik-air", "ik-peel"):
        np.testing.assert_array_equal(traces[name][:, :4], traces["peel"][:, :4])
    air, press = traces["air"], traces["press"]
    np.testing.assert_array_equal(air[:, :4], press[:, :4])
    hold = (press[:, 0] > 0.4) & (press[:, 0] <= 0.6)
    end = press[:, 0] >= 1.1
    metrics["press"].update(
        hold_mean_upward_N=press[hold, 8].mean(),
        hold_height_difference_to_air_mm=(press[hold, 5] - air[hold, 5]).mean() * 1000,
        released_peak_N=np.linalg.norm(press[end, 7:10], axis=1).max(),
        press_600ms_y_mm=press[299, 5] * 1000,
        air_600ms_y_mm=air[299, 5] * 1000,
    )
    assert (
        abs(air[:, 7:13]).max() == 0
        and metrics["press"]["hold_height_difference_to_air_mm"] > 0.05
    )
    assert (
        metrics["press"]["hold_mean_upward_N"] > 0.05
        and metrics["press"]["released_peak_N"] < 0.05
    )
    p = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_manager.fontManager.addfont(str(p))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
    fig, (ax, bx, cx) = plt.subplots(3, 1, figsize=(9.5, 7.5), layout="constrained")
    t = press[:, 0]
    for y, label, col, ls in [
        (press[:, 2], "要求的高度", "#586a6a", "--"),
        (air[:, 5], "空载刀刃", "#6475ad", "-"),
        (press[:, 5], "有黄瓜时的刀刃", "#16734f", "-"),
    ]:
        ax.plot(t, 1000 * y, c=col, ls=ls, label=label)
    ax.set(ylabel="刀刃高度 (mm)", title="轻压、停留、抬刀 · 相同目标下的 Isaac Franka")
    ax.legend(ncol=3)
    bx.plot(t, press[:, 8], color="#16734f")
    bx.set(ylabel="向上反力 (N)", xlabel="轻压回合时间 (s)")
    for axis in (ax, bx):
        axis.axvspan(0.4, 0.6, color="#b5cbaa", alpha=0.23)
        axis.grid(alpha=0.19)
    peel = traces["peel"]
    for j, label, col, ls in [
        (3, "要求的前进距离", "#586a6a", "--"),
        (6, "阻抗 · 黄瓜", "#80599f", "-"),
    ]:
        cx.plot(peel[:, 0], 1000 * (peel[0, j] - peel[:, j]), ls=ls, c=col, label=label)
    free = traces["air-peel"]
    cx.plot(
        free[:, 0],
        1000 * (free[0, 6] - free[:, 6]),
        color="#6475ad",
        ls=":",
        label="阻抗 · 空载",
    )
    ik = traces["ik-peel"]
    cx.plot(
        ik[:, 0], 1000 * (ik[0, 6] - ik[:, 6]), color="#157366", label="逆运动学 · 黄瓜"
    )
    ik_air = traces["ik-air"]
    cx.plot(
        ik_air[:, 0],
        1000 * (ik_air[0, 6] - ik_air[:, 6]),
        color="#39a681",
        ls=":",
        label="逆运动学 · 空载",
    )
    cx.axvline(0.56, ls=":", color="#777")
    cx.grid(alpha=0.19)
    cx.legend(ncol=3, fontsize=8)
    cx.set(
        ylabel="前进距离 (mm)",
        xlabel="平削回合时间 (s)",
        title="平削 · 名义进给 50 mm/s",
    )
    fig.savefig(out / "tracking.png", dpi=150)
    plt.close(fig)
    (out / "measurements.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(metrics, indent=2))


def movie(base, out):
    from PIL import Image, ImageDraw, ImageFont
    import subprocess

    metrics = json.loads((out / "measurements.json").read_text())
    fontdir = Path("/usr/share/fonts/opentype/noto")
    title = ImageFont.truetype(str(fontdir / "NotoSansCJK-Bold.ttc"), 30, index=2)
    body = ImageFont.truetype(str(fontdir / "NotoSansCJK-Regular.ttc"), 24, index=2)
    small = ImageFont.truetype(str(fontdir / "NotoSansCJK-Regular.ttc"), 20, index=2)
    temp = out / "demo.tmp.mp4"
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
        "1280x640",
        "-r",
        "25",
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
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for case, heading in [
            ("press", "轻压、停留、抬刀"),
            ("peel", "平削 · 默认阻抗控制"),
            ("ik-peel", "平削 · 逆运动学与关节位置控制"),
        ]:
            folder = base / case
            with np.load(folder / "trajectory.npz") as a:
                times = a["sample_s"]
                s = a["signals"]
                origin_z = (
                    WORLD.inv().apply(
                        a["links"][0, list(a["body_names"]).index("Knife"), :3] - ORIGIN
                    )
                )[2]
                for k, t in enumerate(times):
                    i = max(0, round(t / 0.002) - 1)
                    row = s[i]
                    fz = row[8] if k else 0.0
                    im = Image.new("RGB", (1280, 640), "#182D2B")
                    d = ImageDraw.Draw(im)
                    d.text(
                        (24, 29),
                        f"Franka 单臂  /  {heading}",
                        font=title,
                        fill="#FFF8E7",
                        anchor="lm",
                    )
                    d.text(
                        (1254, 29),
                        f"仿真时间 {t:.2f} s     八倍慢放",
                        font=small,
                        fill="#CFDAD0",
                        anchor="rm",
                    )
                    with Image.open(folder / "frames" / f"{k:04d}.jpg") as src:
                        im.paste(src, (0, 60))
                    if case == "press":
                        actual_y = (
                            row[5]
                            if k
                            else (
                                WORLD.inv().apply(
                                    a["links"][
                                        0, list(a["body_names"]).index("Knife"), :3
                                    ]
                                    - ORIGIN
                                )
                            )[1]
                        )
                        line = f"目标刀高  {1000*row[2]:+.1f} mm       实际刀高  {1000*actual_y:+.2f} mm       黄瓜向上顶刀  {fz:+.2f} N"
                        msg = (
                            "按向黄瓜后保持目标高度，再抬刀。刀高相对于局部试块参考面。"
                        )
                        verdict = "抬刀后接触力回到零。相同指令空载时，刀刃在 0.60 s 处多下行了 {:.2f} mm。".format(
                            metrics["press"]["press_600ms_y_mm"]
                            - metrics["press"]["air_600ms_y_mm"]
                        )
                    else:
                        moved = (origin_z - row[6]) * 1000 if k else 0.0
                        line = f"名义进给  50 mm/s       实际已前进  {moved:.2f} mm       黄瓜向上顶刀  {fz:+.2f} N"
                        msg = "前 0.56 s 给出 28 mm 平削指令，随后退刀。右侧显示整根黄瓜，刀口附近的表面跟随局部 MPM 粒子。"
                        r = metrics[case]
                        verdict = f"指令平削结束时，刀刃实际前进 {r['actual_feed_at_560ms_mm']:.2f} mm。"
                        verdict += (
                            "本次未形成独立削片。"
                            if len(r["components"]) == 1
                            else f"材料形成 {len(r['components'])} 个连通块。"
                        )
                    d.text((24, 507), line, font=body, fill="#FAF7E5", anchor="lm")
                    d.text((24, 557), msg, font=small, fill="#DFE8DA", anchor="lm")
                    if k == len(times) - 1:
                        d.text(
                            (24, 605), verdict, font=small, fill="#F8CA84", anchor="lm"
                        )
                    raw = im.tobytes()
                    for _ in range(66 if k == len(times) - 1 else 4):
                        writer.stdin.write(raw)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Video encoding failed")
    temp.replace(out / "demo.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    report(args.base, args.out)
    if args.video:
        movie(args.base, args.out)
