"""Reference patches on the three fruit assets, in USD world coordinates (metres)."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# Each row of the basis is a solver axis in the asset's Z-up frame.
PATCHES = {
    "cucumber": ([-0.029, -0.017, 0.0988], [[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
    "apple": ([-0.102, -0.003, 0.085], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
    "avocado": ([-0.055, 0.035, 0.11935], [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
}
NAMES = {"apple": "苹果", "avocado": "牛油果", "cucumber": "黄瓜"}
DEFAULT_PROFILE = "literature-v2"
DEFAULT_FEED_M_S = 0.050
DEFAULT_CONTROL_HZ = 10.0  # High-level pose commands in "How to Peel with a Knife".
MATERIAL_PROFILES = (DEFAULT_PROFILE, "literature-v1", "asset-v1")


def sample_dir(fruit):
    return ROOT / "examples" / fruit / "2026_0000"


def tissue_profile(fruit):
    return json.loads((ROOT / "assets/tissues" / (fruit + ".json")).read_text())


def peeling_material(fruit, profile):
    if profile in (DEFAULT_PROFILE, "literature-v1"):
        material = json.loads((ROOT / "configs/peeling-materials-v1.json").read_text())[
            fruit
        ]
        if profile == DEFAULT_PROFILE:
            tests = ROOT / "configs/peeling-tests-v2.json"
            material["mechanical_tests"] = json.loads(tests.read_text())[fruit]
        return material
    if profile != "asset-v1":
        raise ValueError(f"Unknown peeling material profile {profile!r}")
    tissues = json.loads((sample_dir(fruit) / "sample.json").read_text())["materials"]
    return {
        "outer_layer_mm": 1000 * tissue_profile(fruit)["geometry"]["peel_thickness_m"],
        "Peel": tissues["Peel"],
        "Pulp": tissues["Pulp"],
        "basis": "Archived generated sample 2026_0000 and original asset layer thickness.",
    }


def local_points(world, fruit):
    center, axes = PATCHES[fruit]
    return (world - center) @ np.asarray(axes).T


# Turn the cucumber end for end and place its naturally tapering end in the work area.
# Both frames use +Y up. The translation is in the source cucumber's local frame.
TIP_SECTION_ORIGIN = np.array([0.0, 0.004, 0.105])


def cucumber_tip_points(points):
    return (points - TIP_SECTION_ORIGIN) * [-1.0, 1.0, -1.0]


def stroke_depth(fruit, case):
    if fruit == "cucumber":
        return {"air": -0.003, "shallow": 0.0015, "deep": 0.0038}[case]
    if case == "air":
        return -0.003
    if case == "middle":
        return {"apple": 2.6, "avocado": 3.0}[fruit] * 0.001
    # Keep the same blade commands when comparing physical material profiles.
    depths_mm = {
        "apple": {"shallow": 1.6, "deep": 3.2},
        "avocado": {"shallow": 2.0, "deep": 4.0},
    }
    return depths_mm[fruit][case] * 0.001


def tissue_colors(fruit):
    layers = {m["name"]: m for m in tissue_profile(fruit)["materials"]}
    return np.array([layers["Peel"]["srgb"], layers["Pulp"]["srgb"]], dtype="uint8")


def recorded_cases(folder):
    middle = ("middle",) if (folder / "middle.npz").is_file() else ()
    return ("air", "shallow", *middle, "deep")
