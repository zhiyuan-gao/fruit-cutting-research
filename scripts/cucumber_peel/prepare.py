"""Verify the frozen first-stroke input and build its external assets."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pxr import Sdf, UsdUtils
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from shape_model import build

ROOT = Path(__file__).resolve().parents[2]
SEED = ROOT / "configs/cucumber-peel"
CACHE = ROOT / ".cache/cucumber-peel"
ARCHIVE_URL = "https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.1.0/fruit-models-usdz-v0.1.0.zip"
ARCHIVE_SHA = "0f3e6cb5ee38246a81e1e0f22d84d693245d2b39c484cada2868a307de413f10"
MEMBER_SHA = "c1f00e75e6715813e3b4142092d4b274e044570a900894d60daf9e975415c4b8"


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


def prepare(case, archive=None):
    for name, digest in json.loads((SEED / "inputs.sha256.json").read_text()).items():
        if sha(SEED / name) != digest:
            raise ValueError(f"Invalid bundled input {name}")
    locked = json.loads((SEED / "assets.lock.json").read_text())

    def install(item):
        name, asset = item
        fetch(ROOT / ".cache/franka/EmbodiedSWE" / name, asset["url"], asset["sha256"])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(install, locked.items()))
    localize_island()
    if archive is None:
        archive = CACHE / "fruit-models-v0.1.0.zip"
        fetch(archive, ARCHIVE_URL, ARCHIVE_SHA)
    elif sha(archive) != ARCHIVE_SHA:
        raise ValueError("Reference archive checksum mismatch")
    model = CACHE / "model/fruit.usdz"
    model.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        with zipfile.ZipFile(archive) as source:
            reference = Path(source.extract("cucumber.usdz", folder))
        if sha(reference) != MEMBER_SHA:
            raise ValueError("Invalid reference cucumber")
        build(reference, SEED / "shape-calibration.npz", model)
    case.parent.parent.mkdir(parents=True, exist_ok=True)
    # Only initialize a missing stroke. A prepared or partially run case is immutable.
    if not case.exists():
        with tempfile.TemporaryDirectory(dir=case.parent.parent) as temporary:
            stroke = Path(temporary) / "stroke"
            data = stroke / "data"
            data.mkdir(parents=True)
            for name in ("initial.npz", "stroke.npz", "plan.npz", "lineage.npz", "config.json"):
                shutil.copyfile(SEED / name, data / name)
            shutil.copyfile(SEED / "reference.npz", stroke / "reference.npz")
            from first_shoulder import build as plan_shoulder

            plan_shoulder(data)
            from sleeve_first import install

            install(data)
            stroke.rename(case.parent)
    derived = case.parent / "derived-inputs.json"
    if derived.exists():
        manifest = json.loads(derived.read_text())
        if manifest["seed"] != sha(SEED / "inputs.sha256.json"):
            raise ValueError("Derived stroke belongs to another seed")
        if "tool_asset_sha256" in manifest:
            config = json.loads((case / "config.json").read_text())
            if sha(ROOT / config["tool_asset"]) != manifest["tool_asset_sha256"]:
                raise ValueError("The sleeve asset no longer matches this collection")
        for name, expected in manifest["sha256"].items():
            if sha(case / name) != expected:
                raise ValueError(f"Changed derived input {name}")
        return model
    for name in (
        "initial.npz",
        "stroke.npz",
        "plan.npz",
        "lineage.npz",
        "config.json",
        "../reference.npz",
    ):
        if sha(case / name) != sha(SEED / Path(name).name):
            raise ValueError(f"Case differs from first-stroke seed: {case / name}")
    return model
