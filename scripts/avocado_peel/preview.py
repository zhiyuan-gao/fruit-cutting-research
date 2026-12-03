"""Verify one on-disk capture and encode a synchronized three-view preview."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 20
BACKGROUND = (21, 25, 28)
WHITE = (244, 246, 245)


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def load_episode(folder):
    with np.load(folder / "control.npz") as controls, np.load(folder / "peel.npz") as peel:
        ticks = peel["observation_control_index"]
        clock = controls["time_s"]
        np.testing.assert_array_equal(controls["action_time_s"], clock[:-1])
        np.testing.assert_array_equal(ticks[[0, -1]], [0, len(clock) - 1])
        assert (np.diff(ticks) > 0).all() and (np.diff(clock) > 0).all()
        for key in ("joint_position_rad", "joint_velocity_rad_s", "action_target_joint_rad"):
            values = controls[key]
            assert values.shape == (len(clock) - int(key.startswith("action")), 7)
            assert np.isfinite(values).all()
        first = peel["first_control_index"]
        area = peel["area_m2"]
        cm2 = np.array([area[(first >= 0) & (first <= i)].sum() * 1e4 for i in ticks])
        assert cm2[0] == 0 and cm2[-1] > 0 and (np.diff(cm2) >= 0).all()
    with np.load(folder / "rgbd.npz") as data:
        time_s = data["time_s"]
        np.testing.assert_allclose(time_s, clock[ticks], rtol=0, atol=1e-10)
        images = {}
        for name in ("fixed", "wrist", "overview"):
            rgb, depth = data[name + "_rgb"], data[name + "_depth_m"]
            assert rgb.shape[:-1] == depth.shape and rgb.shape == (len(time_s), *depth.shape[1:], 3)
            assert np.isfinite(depth).all() and (depth >= 0).all() and (depth > 0).any(axis=(1, 2)).all()
            assert rgb.dtype == np.uint8 and np.any(rgb[0] != rgb[-1])
            poses = data[name + "_world_from_optical"]
            assert poses.shape == (len(time_s), 4, 4) and np.isfinite(poses).all()
            if name == "wrist":
                assert np.ptp(poses[:, 0, 3]) > 0.01
            else:
                np.testing.assert_allclose(np.diff(poses, axis=0), 0, atol=1e-8)
            images[name] = rgb
    return images, time_s, cm2


def create(folder):
    images, times, area = load_episode(folder)
    title, small = font(22), font(18)
    canvas_size = (1440, 680)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", "1440x680", "-framerate", str(FPS), "-i", "-", "-an", "-c:v",
           "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           str(folder / "one-stroke.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        for i, t in enumerate(times):
            panel = Image.new("RGB", canvas_size, BACKGROUND)
            draw = ImageDraw.Draw(panel)
            draw.text((16, 11), "Fixed camera  /  first stroke", font=title, fill=WHITE)
            draw.text((600, 13), f"{t:.2f} s     Exposed surface  {area[i]:.1f} cm²", font=small, fill=WHITE)
            panel.paste(Image.fromarray(images["fixed"][i]).resize((960, 624), Image.Resampling.LANCZOS), (0, 48))
            for name, label, top, size in (("overview", "Franka workcell", 0, (472, 307)),
                                          ("wrist", "Wrist D435", 350, (472, 266))):
                draw.text((978, top + 11), label, font=small, fill=WHITE)
                panel.paste(Image.fromarray(images[name][i]).resize(size, Image.Resampling.LANCZOS), (968, top + 40))
            writer.stdin.write(panel.tobytes())
        # Keep the end state visible for inspection.
        for _ in range(FPS):
            writer.stdin.write(panel.tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the preview")

    # Show the geometric midpoint and both endpoints at the original camera resolution.
    indices = [0, int(np.argmin(abs(area - area[-1] / 2))), len(times) - 1]
    still = Image.new("RGB", (1920, 460), BACKGROUND)
    draw = ImageDraw.Draw(still)
    for col, (i, label) in enumerate(zip(indices, ("Start", "Mid-stroke", "End"))):
        draw.text((col * 640 + 16, 10), f"{label}    {times[i]:.2f} s    {area[i]:.1f} cm²", font=small, fill=WHITE)
        still.paste(Image.fromarray(images["fixed"][i]), (col * 640, 44))
    still.save(folder / "one-stroke.jpg", quality=94)
    count = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", folder / "one-stroke.mp4"], text=True
    )
    assert int(count) == len(times) + FPS
    summary = json.loads((folder / "summary.json").read_text())
    np.testing.assert_allclose(summary["exposed_area_cm2"], area[-1])
    assert summary["rgbd_frames_per_camera"] == len(times)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    create(parser.parse_args().episode)
