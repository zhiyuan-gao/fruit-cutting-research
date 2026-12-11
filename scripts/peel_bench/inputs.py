"""Build portable inputs for the paired historical replay and the current collection benchmark."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from scripts.peel_pipeline.common import read, save, sha


def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def replay_inputs(root, out):
    # The archived Warp and Taichi implementations travel together as one fixture.
    for package, names in {
        "peeling_env": "franka_contact fruit metrics physics material_response",
        "mpm_cutting": "reference_cut reference_sweep reference_friction blade_geometry direct_neighbors grouped_transfer pieces surface_contact peel_connectivity",
    }.items():
        for name in names.split():
            file = Path("src") / package / (name + ".py")
            copy(root / file, out / file)
        (out / "src" / package / "__init__.py").touch()
    for file in (
        "third_party/EEF-Cutting-Simulation/assets/knife.obj",
        ".cache/tools/knife.npz",
        "configs/peeling-materials-v1.json",
        "configs/peeling-tests-v2.json",
        "examples/cucumber/2026_0000/fruit.usdz",
    ):
        copy(root / file, out / file)
    old = root / "outputs/benchmark/full-backends"
    for file in ("initial.npz", "taichi_solver.py", "ti_geometry.py"):
        copy(old / file, out / file)
    case = root / "outputs/peeling/long-contact/s92-e68"
    copy(case / "plan-config.json", out / "plan-config.json")
    with np.load(case / "stroke.npz") as data:
        keys = ("trace", "phase", "rest", "edges", "skin", "verts", "faces")
        np.savez_compressed(out / "stroke.npz", **{k: data[k] for k in keys})
    return {"kind": "paired-direct-replay", "case": "s92-e68"}


SHARED = (
    "initial.npz",
    "stroke.npz",
    "plan.npz",
    "lineage.npz",
    "kitchen-heights.npz",
    "config.json",
)


def load_inputs(source, step, out):
    cfg = read(source / "config.json")
    if cfg["stroke_id"] != 1 or cfg.get("native_factor", 1) != 1:
        raise ValueError(
            "Select an accepted first stroke at its nominal material timestep"
        )
    parent = out / "stroke-001/data"
    for name in (
        *SHARED,
        "../reference.npz",
        "controls.npz",
        "joint-torques.npz",
        "result.json",
        f"state-{step}.npz",
    ):
        copy(source / name, parent / name)
    # The continuation needs regular frames through the checkpoint, including the checkpoint itself.
    with np.load(source / "rollout.npz") as rollout:
        mask = rollout["idx"] <= step
        if not mask.any() or rollout["idx"][mask][-1] != step:
            raise ValueError("Checkpoint does not coincide with a saved material frame")
        np.savez_compressed(
            parent / "rollout.npz",
            **{
                k: rollout[k][mask]
                if k in ("idx", "particles", "sample_pieces")
                else rollout[k]
                for k in rollout.files
            },
        )
    with np.load(source / "controls.npz") as controls:
        force = float(np.linalg.norm(controls["wrenches"][step - 1, :3]))
        if controls["phase"][step] != "peel" or not np.isfinite(force) or force <= 0:
            raise ValueError("Select a checkpoint with the blade engaged in peeling")
    return {
        "kind": "coupled-load",
        "fruit": cfg["fruit"],
        "step": step,
        "force_at_checkpoint_N": force,
    }


def build(dest, generate, *args):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "fixture"
        staged.mkdir()
        meta = generate(*args, staged)
        meta["files"] = {
            str(f.relative_to(staged)): sha(f)
            for f in sorted(staged.rglob("*"))
            if f.is_file()
        }
        save(staged / "manifest.json", meta)
        staged.rename(dest)


def verify(folder, kind):
    manifest = read(folder / "manifest.json")
    if manifest["kind"] != kind:
        raise ValueError(f"Expected {kind} input at {folder}")
    for name, digest in manifest["files"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Benchmark input changed: {name}")
    return manifest


def link_case(parent, case):
    case.mkdir(parents=True)
    for name in (*SHARED, "../reference.npz"):
        dest = case / name
        dest.symlink_to(os.path.relpath(parent / name, dest.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("research_checkout", type=Path)
    load = commands.add_parser("load")
    load.add_argument("accepted_data", type=Path)
    load.add_argument("--step", type=int, default=2000)
    for cmd in (replay, load):
        cmd.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        build(args.output, replay_inputs, args.research_checkout)
    else:
        build(args.output, load_inputs, args.accepted_data, args.step)
