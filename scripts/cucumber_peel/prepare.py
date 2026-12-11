"""Verify the frozen first-stroke input and build its external assets."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pxr import Sdf, UsdUtils
from pathlib import Path
import subprocess
import tempfile



ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "configs/cucumber-peel"
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path, url, expected):
    if path.is_file() and sha(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        checked = Path(staging) / path.name
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--show-error",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "--output",
                str(checked),
                url,
            ],
            check=True,
        )
        if sha(checked) != expected:
            raise ValueError(f"Checksum mismatch for {url}")
        checked.replace(path)


def localize_island():
    bench = ROOT / ".cache/franka/EmbodiedSWE/robobench"
    source = bench / "suites/cutting/assets/kitchen_island.usd"
    target = source.with_name("kitchen_island_local.usdc")
    textures = bench / "assets/rooms/kitchen/Kitchen_InsularShelf/texture"
    layer = Sdf.Layer.OpenAsAnonymous(str(source))

    def relative_texture(value):
        if not Path(value).is_absolute():
            return value
        texture = textures / Path(value).name
        if not texture.is_file():
            raise FileNotFoundError(texture)
        return os.path.relpath(texture, target.parent)

    UsdUtils.ModifyAssetPaths(layer, relative_texture)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / target.name
        if not layer.Export(str(pending)):
            raise RuntimeError(f"Could not localize {source}")
        pending.replace(target)


def install_scene_assets():
    locked = json.loads((SEED / "assets.lock.json").read_text())

    def install(item):
        name, asset = item
        fetch(ROOT / ".cache/franka/EmbodiedSWE" / name, asset["url"], asset["sha256"])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(install, locked.items()))
    localize_island()


def fruit_asset(case, cfg):
    for parent in case.parents:
        packaged = parent / "asset/fruit.usdz"
        if packaged.is_file():
            return packaged
    return ROOT / cfg["fruit_sample"] / "fruit.usdz"


def verify_prepared(case):
    derived = case.parent / "derived-inputs.json"
    if derived.exists():
        manifest = json.loads(derived.read_text())
        if "model" in manifest:
            config = json.loads((case / "config.json").read_text())
            if (manifest["model"] != "cucumber/" + config["cucumber_id"] or
                    sha(fruit_asset(case, config)) != config["fruit_usdz_sha256"]):
                raise ValueError("Prepared geometry differs from the original cucumber")
        else:
            raise ValueError("Expected a manifest for this cucumber model")
        if "tool_asset_sha256" in manifest:
            config = json.loads((case / "config.json").read_text())
            if sha(ROOT / config["tool_asset"]) != manifest["tool_asset_sha256"]:
                raise ValueError("The sleeve asset no longer matches this collection")
        for name, expected in manifest["sha256"].items():
            if sha(case / name) != expected:
                raise ValueError(f"Changed derived input {name}")
        return
    raise ValueError(f"Missing packaged input manifest at {case.parent}")
