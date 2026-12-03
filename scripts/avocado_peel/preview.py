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


def load_episode(folder, *, episode=None, bounds=None):
    control_dir = folder if episode is None else episode
    with np.load(control_dir / "control.npz") as controls, np.load(folder / "peel.npz") as peel:
        ticks = peel["observation_control_index"]
        clock = controls["time_s"]
        np.testing.assert_array_equal(controls["action_time_s"], clock[:-1])
        np.testing.assert_array_equal(ticks[[0, -1]], [0, len(clock) - 1] if bounds is None else bounds)
        assert (np.diff(ticks) > 0).all() and (np.diff(clock) > 0).all()
        for key in ("joint_position_rad", "joint_velocity_rad_s", "action_target_joint_rad"):
            values = controls[key]
            assert values.shape == (len(clock) - int(key.startswith("action")), 7)
            assert np.isfinite(values).all()
        first = peel["first_control_index"]
        area = peel["area_m2"]
        cm2 = np.array([area[(first >= 0) & (first <= i)].sum() * 1e4 for i in ticks])
        assert cm2[-1] > cm2[0] and (np.diff(cm2) >= 0).all()
        if ticks[0] == 0:
            assert cm2[0] == 0
    with np.load(folder / "rgbd.npz") as data:
        time_s = data["time_s"]
        np.testing.assert_allclose(time_s, clock[ticks], rtol=0, atol=1e-10)
        images = {}
        for name in ("fixed", "wrist", "overview"):
            rgb, depth = data[name + "_rgb"], data[name + "_depth_m"]
            assert rgb.shape[:-1] == depth.shape and rgb.shape == (len(time_s), *depth.shape[1:], 3)
            assert np.isfinite(depth).all() and (depth >= 0).all() and (depth > 0).any(axis=(1, 2)).all()
            assert rgb.dtype == np.uint8 and np.any(rgb[0] != rgb[-1])
            calibration = data[name + "_K"]
            assert calibration.shape == (3, 3) and np.isfinite(calibration).all()
            assert calibration[0, 0] > 0 and calibration[1, 1] > 0
            assert str(data[name + "_prim_path"]).startswith("/World/")
            poses = data[name + "_world_from_optical"]
            assert poses.shape == (len(time_s), 4, 4) and np.isfinite(poses).all()
            if name == "wrist":
                assert np.ptp(poses[:, 0, 3]) > 0.01
            else:
                np.testing.assert_allclose(np.diff(poses, axis=0), 0, atol=1e-8)
            images[name] = rgb
    return images, time_s, cm2


def video_panel(images, i, t, area, title_text, title, small):
    panel = Image.new("RGB", (1440, 680), BACKGROUND)
    draw = ImageDraw.Draw(panel)
    draw.text((16, 11), title_text, font=title, fill=WHITE)
    draw.text((590, 13), f"{t:.2f} s     Exposed surface  {area:.1f} cm²", font=small, fill=WHITE)
    panel.paste(Image.fromarray(images["fixed"][i]).resize((960, 624), Image.Resampling.LANCZOS), (0, 48))
    for name, label, top, size in (("overview", "Franka workcell", 0, (472, 307)),
                                  ("wrist", "Wrist D435", 350, (472, 266))):
        draw.text((978, top + 11), label, font=small, fill=WHITE)
        panel.paste(Image.fromarray(images[name][i]).resize(size, Image.Resampling.LANCZOS), (968, top + 40))
    return panel


def encoder(path):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", "1440x680", "-framerate", str(FPS), "-i", "-", "-an", "-c:v",
           "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def create(folder):
    images, times, area = load_episode(folder)
    title, small = font(22), font(18)
    with encoder(folder / "one-stroke.mp4") as writer:
        for i, t in enumerate(times):
            panel = video_panel(images, i, t, area[i], "Fixed camera  /  first stroke", title, small)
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


def sequence_preview(folder, output=None):
    output = folder if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    with np.load(folder / "sequence.npz") as state, np.load(folder / "control.npz") as control:
        chapters = state["chapter_indices"]
        assert chapters.shape == (8, 3)
        clock = control["time_s"]
        np.testing.assert_array_equal(chapters[1:, 0], chapters[:-1, 2])
        np.testing.assert_array_equal(chapters[[0, -1], [0, 2]], [0, len(clock)-1])
    title, small = font(22), font(18)
    still = Image.new("RGB", (1440, 8 * 350), BACKGROUND)
    draw = ImageDraw.Draw(still)
    rows, recorded_ticks, video_ticks = [], [], []
    previous_area = 0.0
    previous_first = None
    video = output / "eight-strokes.mp4"
    with encoder(video) as writer:
        for n, (start, cut_start, end) in enumerate(chapters, 1):
            segment = folder / f"stroke-{n:02d}"
            images, times, area = load_episode(segment, episode=folder, bounds=[start, end])
            with np.load(segment / "peel.npz") as peel:
                ticks = peel["observation_control_index"]
                first = peel["first_control_index"]
                if previous_first is not None:
                    kept = previous_first >= 0
                    np.testing.assert_array_equal(first[kept], previous_first[kept])
                    assert np.all((first[~kept] == -1) | (first[~kept] > start))
                previous_first = first.copy()
            stats = json.loads((segment / "summary.json").read_text())
            np.testing.assert_allclose([area[0], area[-1], area[-1] - area[0]],
                                       [previous_area, stats["exposed_area_cm2"], stats["new_area_cm2"]])
            assert stats["rgbd_frames_per_camera"] == len(times)
            rows.append(stats)
            previous_area = area[-1]
            recorded_ticks.extend(ticks.tolist())
            for i, tick in enumerate(ticks):
                # The video shows the shared 20 Hz clock and the terminal pose.
                if (tick % 25 and tick != len(clock)-1) or (video_ticks and tick <= video_ticks[-1]):
                    continue
                label = f"Stroke {n} / 8" if tick >= cut_start else f"Reposition for stroke {n} / 8"
                panel = video_panel(images, i, times[i], area[i], label, title, small)
                writer.stdin.write(panel.tobytes())
                video_ticks.append(int(tick))
            midpoint = np.abs(area - (area[0] + area[-1]) / 2).argmin()
            indices = [np.abs(ticks - cut_start).argmin(), midpoint, len(ticks)-1]
            for col, (i, label) in enumerate(zip(indices, ("Entry", "Mid-stroke", "Retracted"))):
                x, y = col * 480, (n-1) * 350
                draw.text((x+10, y+7), f"{n}  {label}   {times[i]:.2f} s   {area[i]:.1f} cm²",
                          font=small, fill=WHITE)
                still.paste(Image.fromarray(images["fixed"][i]).resize((480, 312), Image.Resampling.LANCZOS),
                            (x, y+38))
            del images
        for _ in range(FPS):
            writer.stdin.write(panel.tobytes())
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the sequence")
    expected = np.unique(np.r_[np.arange(0, len(clock), 25), len(clock)-1])
    np.testing.assert_array_equal(video_ticks, expected)
    frames = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video], text=True))
    assert frames == len(video_ticks) + FPS
    still.save(output / "eight-strokes.jpg", quality=94)
    report = dict(episodes=1, strokes=len(rows), simulation_s=float(clock[-1]), control_intervals=len(clock)-1,
                  unique_rgbd_frames_per_camera=len(set(recorded_ticks)), video_frames=frames,
                  exposed_area_cm2=previous_area, outer_surface_area_cm2=rows[-1]["outer_surface_area_cm2"],
                  coverage_fraction=previous_area/rows[-1]["outer_surface_area_cm2"], chapters=rows)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Verified", len(rows), "strokes,", report["unique_rgbd_frames_per_camera"],
          "unique RGB-D timestamps,", round(previous_area, 2), "cm²", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--eight", action="store_true")
    parser.add_argument("--preview-dir", type=Path, help="Write eight-stroke previews to a separate directory")
    args = parser.parse_args()
    if args.eight:
        sequence_preview(args.episode, args.preview_dir)
    elif args.preview_dir:
        parser.error("--preview-dir requires --eight")
    else:
        create(args.episode)
