"""Publish local RGB-D and videos from transferred, physics-accepted whole-fruit directories."""

import argparse
import os
from pathlib import Path
import sys
from .common import ROOT, read, sha
from .collect import lock


def publish(folder):
    sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "src")]
    from prepare import install_scene_assets
    from collection_report import update
    from run import render

    records = read(folder / "physics-collection.json")["strokes"]
    if not records:
        raise ValueError(f"No physics-accepted strokes at {folder}")
    with lock(folder / "scheduler.lock", wait=False):
        (ROOT / ".cache").mkdir(exist_ok=True)
        with lock(ROOT / ".cache/peel-scene-prepare.lock", wait=True):
            install_scene_assets()
        for i, row in enumerate(records, 1):
            case = folder / f"stroke-{i:03d}" / "data"
            if i != row["stroke"] or not read(case / "physics-audit.json")["accepted"]:
                raise ValueError(f"Unverified or out-of-order stroke at {case}")
            if i == 1:
                if not (case / "clock-restart-check.json").is_file():
                    raise ValueError(
                        "Transfer the first-stroke physics restart check from the server"
                    )
                if (
                    sha(folder / "asset/fruit.usdz")
                    != read(case / "config.json")["fruit_usdz_sha256"]
                ):
                    raise ValueError(f"Transferred asset checksum differs at {folder}")
            ready = all(
                (case / f).is_file()
                for f in (
                    "demo.mp4",
                    "rgbd.npz",
                    "training.npz",
                    "training.json",
                    "validation.json",
                    "recording-audit.json",
                    "joint-torques.npz",
                    "video-check.json",
                )
            )
            if not (
                ready
                and read(case / "recording-audit.json")["accepted"]
                and read(case / "training.json")["status"] == "ready"
                and (folder / "dataset.json").is_file()
                and any(
                    r["stroke"] == i for r in read(folder / "dataset.json")["strokes"]
                )
            ):
                render(case)
            index = folder / "collection.json"
            if not index.exists() or len(read(index)["strokes"]) <= i:
                update(folder, i)
            print(folder.name, i, "published", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    errors = []
    os.environ.pop("PEEL_DEFER_RENDER", None)
    for folder in args.folders:
        try:
            publish(folder.resolve())
        except Exception as exc:
            errors.append(f"{folder}: {exc}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
