"""Build an offline HTML player with the actual per-episode H.264 recordings embedded."""

import argparse
import base64
import json
from pathlib import Path
import subprocess


TITLES = [
    ("参考刀路", "中央起刀"),
    ("偏高 · 保持", "保持初始偏移"),
    ("偏高 · 纠偏", "逐步回到参考高度和刀角"),
    ("偏低 · 保持", "保持初始偏移"),
    ("偏低 · 纠偏", "逐步回到参考高度和刀角"),
]


def build(folder, output, partial=False):
    runs, videos = [], []
    for fruit in ("cucumber", "apple", "avocado"):
        for n, (title, note) in enumerate(TITLES, 1):
            path = folder / fruit / str(n)
            video = path / "episode.mp4"
            if partial and not video.is_file():
                continue
            result = json.loads((path / "result.json").read_text())
            if not video.is_file() or result["reset"]["fruit"] != fruit:
                raise ValueError(f"Incomplete or mismatched run {path}")
            key = f"{fruit}-{n}"
            jpg = subprocess.check_output(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    "2.3",
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=960:-2",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-threads",
                    "1",
                    "pipe:1",
                ]
            )
            if (
                not jpg
            ):  # A truncated short episode still gets its first real frame as a poster.
                jpg = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(video),
                        "-frames:v",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "mjpeg",
                        "-threads",
                        "1",
                        "pipe:1",
                    ]
                )
            runs.append(
                dict(
                    fruit=fruit,
                    n=n,
                    key=key,
                    title=title,
                    note=note,
                    r=result,
                    poster="data:image/jpeg;base64," + base64.b64encode(jpg).decode(),
                )
            )
            videos.append(
                f'<script type="application/octet-stream" id="media-{key}">'
                + base64.b64encode(video.read_bytes()).decode()
                + "</script>"
            )
    if not runs:
        raise ValueError("No videos collected")
    template = Path(__file__).with_suffix(".html").read_text()
    page = template.replace(
        "__MANIFEST__", json.dumps(runs, ensure_ascii=False, allow_nan=False)
    ).replace("__VIDEOS__", "".join(videos))
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".writing.html")
    tmp.write_text(page)
    tmp.replace(output)
    print(f"{output}: {len(runs)} episodes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    build(a.folder, a.output, a.partial)
