"""Build intact geometry, material and robot inputs for a selected cucumber. No rollout."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from .collect import export_bundle
from .common import ROOT, name, read, save, sha


def build(asset, model_id, seed, destination):
    import sys

    from pxr import Usd

    sys.path.insert(0, str(ROOT / "scripts/avocado_peel"))
    from prepare_first import outer, prepare_material, shell_particles, surface_owners
    from peeling_env.fruit import DEFAULT_PROFILE, local_points, peeling_material
    from geometry import planned_cut_span_mm
    from material import BASE
    from next_stroke import make_reference
    from posture import collision_checker
    from panda import Panda, WORLD
    from support import bake
    from withdraw import extended

    name(model_id)
    cfg = read(seed / "data/config.json")
    if (cfg["fruit"], cfg["stroke_id"], cfg["tool_layout"], cfg["spacing_mm"]) != (
        "cucumber",
        1,
        "horizontal_sleeve",
        2.0,
    ):
        raise ValueError(
            "Supply the prepared reference cucumber with the mounted knife"
        )
    if model_id == "cucumber-001" or destination.exists():
        raise ValueError("Use a distinct variant ID and a new bundle destination")
    mesh = outer(Usd.Stage.Open(str(asset.resolve())), "Peel")
    mesh.vertices = local_points(mesh.vertices, "cucumber")
    rest, depths, fixed_core = shell_particles(mesh, 0.002)
    skin = depths <= cfg["rind_mm"] / 1000
    if not skin.any() or skin.all():
        raise ValueError("Variant must contain both skin and supporting flesh")
    surface = surface_owners(mesh, rest, skin)
    material = peeling_material("cucumber", DEFAULT_PROFILE)
    properties = np.array(
        [
            [
                material[m]["density_kg_m3"],
                material[m]["E_MPa"] * 1e6,
                material[m]["nu"],
            ]
            for m in ("Pulp", "Peel")
        ]
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage = root / "stroke-001"
        case = stage / "data"
        case.mkdir(parents=True)
        rig = root / "rig"
        rig.mkdir()
        (rig / "data").symlink_to((seed / "data").resolve())
        sample = root / "asset"
        sample.mkdir()
        (sample / "fruit.usdz").symlink_to(asset.resolve())
        with (
            np.load(seed / "reference.npz") as reference,
            np.load(BASE / "surface.npz") as original,
        ):
            ref = dict(reference)
            # Map the midpoint and bottom of the new fruit onto the same board.
            bounds = np.stack([original["v"].min(0), original["v"].max(0)])
            delta = bounds.mean(0) - mesh.bounds.mean(0)
            delta[1] = bounds[0, 1] - mesh.bounds[0, 1]
            ref["origin"] = ref["origin"] + WORLD.apply(delta)
        np.savez_compressed(rig / "reference.npz", **ref)
        trace, phases, ratio = make_reference(
            surface,
            np.ones(len(rest), bool),
            rest,
            rest,
            0.0,
            np.zeros(3),
            case,
            inset_caps=True,
            assembly_reference=rig / "reference.npz",
            shape_depths=depths,
        )
        prepare_material(
            case,
            "cucumber",
            2.0,
            cfg["dt_s"] * 1e6,
            trace,
            phases,
            None,
            None,
            cfg["working_depth_mm"],
            cfg["path"],
            geometry_sample=sample,
            prepared_particles=(rest, skin, depths, properties[skin.astype(int)], None),
            fixture=lambda nodes: fixed_core(nodes) >= 0.5,
            support_mm=12.0 - cfg["rind_mm"],
        )
        with np.load(case / "stroke.npz") as stroke:
            edge_count = len(stroke["edges"])
        for filename, keys in (
            ("initial.npz", ("blade", "xmin", "pitch", "wrist")),
            (
                "stroke.npz",
                (
                    "verts",
                    "faces",
                    "edge",
                    "blade_face_count",
                    "tool_mass_kg",
                    "tool_com_m",
                    "tool_inertia_kg_m2",
                ),
            ),
        ):
            with (
                np.load(case / filename) as new,
                np.load(seed / "data" / filename) as old,
            ):
                values = dict(new)
                values.update({k: old[k] for k in keys})
            np.savez_compressed(case / filename, **values)
        with np.load(case / "initial.npz") as grid:
            if not np.any(grid["anchor"]):
                raise ValueError("No fixed core supports this cucumber shell")
        np.savez_compressed(
            case / "lineage.npz",
            pids=np.arange(len(rest), dtype="i4"),
            eids=np.arange(edge_count, dtype="i4"),
            angle=0.0,
            translation=np.zeros(3),
        )
        np.savez_compressed(case / "surface.npz", **surface)
        digest = sha(asset)
        cfg.update(read(case / "config.json"))
        cfg.update(
            fruit_id=model_id,
            cucumber_id=model_id,
            reference_asset_sha256=digest,
            shape_specific_route=True,
            fruit_sample=os.path.relpath(sample, ROOT),
            particle_region="circumferential_shell",
            shell_depth_mm=12.0,
            route_variant="inset_shoulder",
            nominal_speed_ratio=ratio,
            axial_mm=planned_cut_span_mm(case),
        )
        cfg.pop("nominal_exit_s", None)
        save(case / "config.json", cfg)
        extended(case)
        bake(
            ROOT / "demo/cucumber-peel/sleeve/workcell/support-scene.usda",
            stage / "reference.npz",
            case / "kitchen-heights.npz",
        )
        with np.load(stage / "reference.npz") as reference:
            clearance = collision_checker(
                Panda(stage / "reference.npz"), case, reference
            )
            poses = reference["q"]
            gap = clearance(np.vstack((poses[::10], poses[-1])), stop_below=0.001)
            if gap < 0.001:
                raise ValueError(f"Nominal arm clearance only {gap * 1000:.2f} mm")
        save(
            stage / "shell-check.json",
            dict(
                model_sha256=digest,
                particles=len(rest),
                rind=int(skin.sum()),
                spacing_mm=2.0,
                shell_depth_mm=12.0,
                arm_clearance_mm=gap * 1000,
            ),
        )
        save(
            stage / "derived-inputs.json",
            dict(tool_asset_sha256=sha(ROOT / cfg["tool_asset"])),
        )
        export_bundle(root, destination, "cucumber")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("model_id")
    p.add_argument("reference_stroke", type=Path)
    p.add_argument("bundle", type=Path)
    args = p.parse_args()
    build(args.asset, args.model_id, args.reference_stroke, args.bundle)
