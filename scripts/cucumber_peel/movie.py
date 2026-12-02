"""Write time-aligned physics replays with explicit endpoint and stop labels."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
big = ImageFont.truetype(FONT, 26)
small = ImageFont.truetype(FONT, 20)
phase_names = {"entry": "斜向入刀", "peel": "沿瓜面削皮", "exit": "出刀"}
W = 1280
H = 416
BAND = 52


class Clip:
    def __init__(self, folder):
        self.folder = folder
        cfg = json.loads((folder / "config.json").read_text())
        self.name = f"第 {cfg['stroke_id']} 刀 · {cfg['spacing_mm']:.1f} 毫米   ·   {cfg['particles']:,} 个粒子"
        self.result = json.loads((folder / "result.json").read_text())
        with np.load(folder / "trajectory.npz") as s:
            self.stamps = s["sample_s"]
        with np.load(folder / "controls.npz") as s:
            self.clock = s["executed_trace"][:, 0]
            self.phase = s["phase"]
            self.offset = s["vertical_correction_m"] * 1000
            self.short_exit = None
            if cfg.get("early_withdrawal"):
                from geometry import blade_contact_span_mm

                span = blade_contact_span_mm(s)
                reason = cfg["early_withdrawal"].get("reason", "mechanical_stall")
                label = "受阻后出刀" if reason == "mechanical_stall" else "调整出刀位置"
                self.short_exit = f"{label}    刀口接触跨度 {span / 10:.1f} 厘米" if span is not None else label
        self.files = sorted((folder / "frames").glob("*.jpg"))
        assert len(self.stamps) == len(self.files) > 1 and self.stamps[-1] == self.clock[-1]
        assert [f.stem for f in self.files] == [f"{i:04d}" for i in range(len(self.files))]
        np.testing.assert_allclose(
            self.stamps[:-1], np.arange(len(self.stamps) - 1) * 0.02, atol=1e-9, rtol=0
        )

    def frame(self, t):
        k = np.searchsorted(self.stamps, t + 1e-8, side="right") - 1
        sample = self.stamps[k]
        j = np.searchsorted(self.clock, sample - 1e-9)
        top = Image.new("RGB", (W, H + BAND), (25, 41, 42))
        draw = ImageDraw.Draw(top)
        draw.text((16, 6), self.name, font=big, fill="#f0f4ef")
        desc = (
            f"{sample:.3f} 秒    {phase_names[self.phase[j]]}    接触纠正 {self.offset[j]:.2f} 毫米"
        )
        if sample == self.stamps[-1]:
            desc = f"{sample:.3f} 秒    " + (
                "到达终点" if self.result["status"] == "complete" else "提前停止，保留最后实测帧"
            )
        if self.short_exit and self.phase[j] == "exit":
            desc = f"{sample:.3f} 秒    {self.short_exit}"
        draw.text((470, 10), desc, font=small, fill="#f0f4ef")
        with Image.open(self.files[k]) as rgb:
            assert rgb.size == (1280, 416)
            top.paste(rgb, (0, BAND))
        return top


def encode(clips, path, stamps):
    height = (H + BAND) * len(clips)
    last = round(stamps[-1] * 1000)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{height}",
        "-framerate",
        "50",
        "-i",
        "pipe:0",
        "-vf",
        f"settb=1/1000,setpts=min(N*20\\,{last})",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1:1000",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "4",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in stamps:
            frame = Image.new("RGB", (W, height))
            for i, clip in enumerate(clips):
                frame.paste(clip.frame(t), (0, i * (H + BAND)))
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(path)
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ]
    )
    pts = [float(f["best_effort_timestamp_time"]) for f in json.loads(out)["frames"]]
    np.testing.assert_allclose(pts, stamps, atol=1e-6, rtol=0)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "1:1000",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return {
        "file": path.name,
        "frames": len(pts),
        "last_sim_s": pts[-1],
        "bytes": path.stat().st_size,
    }


if __name__ == "__main__":
    case = Path(sys.argv[1])
    clip = Clip(case)
    partial = "--partial" in sys.argv
    if partial:
        clip.name += " · 未采纳轨迹"
    result = encode([clip], case / ("partial.mp4" if partial else "demo.mp4"), clip.stamps)
    start = json.loads((case / "render-start.json").read_text())["monotonic_s"]
    result["render_pipeline_s"] = time.monotonic() - start
    report = "partial-video.json" if partial else "video-check.json"
    (case / report).write_text(json.dumps(result, indent=2) + "\n")
