"""Prepare the pinned single-arm cutting scene for the repository's offline Isaac container."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/franka"
BENCH = CACHE / "EmbodiedSWE"
REV = "67f44e8a2ca51c3e133867e5e669377778e8f97d"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lab", type=Path, default=ROOT.parent / "third_party/IsaacLab"
    )
    lab = parser.parse_args().lab
    CACHE.mkdir(exist_ok=True, parents=True)
    if not BENCH.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/EmbodiedSWE/EmbodiedSWE.git",
                str(BENCH),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(BENCH), "sparse-checkout", "set", "robobench"], check=True
        )
        subprocess.run(
            ["git", "-C", str(BENCH), "checkout", "--detach", REV], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(BENCH), "rev-parse", "HEAD"], text=True
        ).strip()
        != REV
    ):
        raise ValueError(f"Expected EmbodiedSWE {REV} in {BENCH}")
    if (lab / "VERSION").read_text().strip() != "2.3.2":
        raise ValueError("Pass a local Isaac Lab v2.3.2 checkout with --lab")
    shutil.copytree(lab / "apps", CACHE / "IsaacLab/apps", dirs_exist_ok=True)
    for name in ("isaaclab", "isaaclab_assets", "isaaclab_contrib"):
        shutil.copytree(
            lab / "source" / name,
            CACHE / "IsaacLab" / "source" / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("test", "__pycache__", "*.egg-info"),
        )
    manifest = json.loads((BENCH / "robobench/assets_manifest.json").read_text())
    prefix = "robobench/suites/cutting/assets/"
    files = [
        p
        for p in manifest["files"]
        if p.startswith("robobench/robots/assets/franka/")
        or p
        in (
            prefix + "chopping_board.usd",
            prefix + "kitchen_island.usd",
            prefix + "knife22r/piece_0.usd",
        )
        or p.startswith(prefix + "chopping_board_textures/")
    ]

    def fetch(p):
        target = BENCH / p
        digest = manifest["files"][p]["sha256"]
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == digest
        ):
            return
        url = f"https://huggingface.co/datasets/EmbodiedSWE/robobench-assets/resolve/{manifest['revision']}/{p}"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected asset digest for {p}")
        tmp.replace(target)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, files))
    deps = [
        "prettytable==3.3.0",
        "wcwidth==0.2.13",
        "flatdict==4.0.1",
        "h5py==3.12.1",
        "gitpython==3.1.45",
        "gitdb==4.0.12",
        "smmap==5.0.2",
        "einops==0.8.1",
    ]
    marker = CACHE / "deps" / "pinned-dependencies.txt"
    if not marker.exists() or marker.read_text() != "\n".join(deps):
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--group-add",
                "1234",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "HOME=/tmp",
                "-v",
                f"{CACHE}:/setup",
                "--entrypoint",
                "/bin/bash",
                os.environ.get("MPM_IMAGE", "fruit-cutting-research:local"),
                "/isaac-sim/python.sh",
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--target",
                "/setup/deps",
                "--no-build-isolation",
                "--no-deps",
                *deps,
            ],
            check=True,
        )
        marker.write_text("\n".join(deps))
    print(f"Prepared {len(files)} verified assets in {CACHE}")


if __name__ == "__main__":
    main()
