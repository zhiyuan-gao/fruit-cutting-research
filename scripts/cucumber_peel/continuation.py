"""Material boundary states; rotations and cleanup occur outside the recorded stroke."""

import os
import numpy as np


def start_material(case, sim):
    previous = case / "material-start.npz"
    if previous.exists():
        with np.load(previous) as state:
            for field in ("x", "v", "F", "side", "blade_cut_endpoint", "work"):
                if field != "side" or not sim.cut_stencil:
                    getattr(sim, field).from_numpy(state[field])
            # Broken edges from older passes are already omitted from the new rest graph.
            for key in ("pcount", "partner", "pair_n", "pair_u"):
                if key in state:
                    getattr(sim, key).from_numpy(state[key])
            sim.edges_old[:] = False
            sim.topology()


def end_material(case, sim, steps):
    data = {
        field: getattr(sim, field).to_numpy()
        for field in (
            "x",
            "v",
            "F",
            "side",
            "blade_cut_endpoint",
            "broken",
            "opened_bonds",
            "work",
            "pcount",
            "partner",
            "pair_n",
            "pair_u",
        )
    }
    data.update(steps=steps, tick=sim.tick, labels=sim.labels, native_dt_s=sim.dt)
    tmp = case / "material-end.pending.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, case / "material-end.npz")

def verify_handoff(previous, case):
    """Check that the next starting material is the rotated survivor of the preceding stroke."""
    import json
    from scipy.spatial.transform import Rotation
    from material import dump

    with (
        np.load(previous / "lineage.npz") as parent_ids,
        np.load(previous / "cleanup.npz") as cleanup,
        np.load(previous / "stroke.npz") as parent_stroke,
        np.load(previous / json.loads((case / "config.json").read_text())["parent_material"]) as end,
        np.load(case / "lineage.npz") as lineage,
        np.load(case / "stroke.npz") as child_stroke,
        np.load(case / "material-start.npz") as start,
    ):
        keep = cleanup["keep"]
        previous_particles = parent_ids["pids"]
        retained = lineage["pids"]
        np.testing.assert_array_equal(retained, previous_particles[keep])
        removed = np.r_[cleanup["free_particle_ids"], cleanup["magic_particle_ids"]]
        np.testing.assert_array_equal(
            np.sort(removed), np.sort(previous_particles[~keep])
        )

        edges = parent_stroke["edges"]
        surviving_edges = (end["broken"] == 0) & keep[edges].all(axis=1)
        np.testing.assert_array_equal(
            lineage["eids"], parent_ids["eids"][surviving_edges]
        )
        np.testing.assert_array_equal(
            retained[child_stroke["edges"]], previous_particles[edges[surviving_edges]]
        )

        old = Rotation.from_euler("z", float(parent_ids["angle"]))
        new = Rotation.from_euler("z", float(lineage["angle"]))
        turn = new * old.inv()
        x = (
            new.apply(old.inv().apply(end["x"][keep] - parent_ids["translation"]))
            + lineage["translation"]
        )
        np.testing.assert_allclose(start["x"], x, rtol=2e-6, atol=2e-8)
        np.testing.assert_allclose(
            start["v"], turn.apply(end["v"][keep]), rtol=2e-6, atol=2e-8
        )
        q = turn.as_matrix()
        np.testing.assert_allclose(
            start["F"], q @ end["F"][keep] @ q.T, rtol=2e-6, atol=2e-8
        )
        for key in ("work", "blade_cut_endpoint"):
            np.testing.assert_array_equal(start[key], end[key][keep])
        report = dict(
            parent=previous.parent.name,
            particles_retained=len(retained),
            particles_removed=len(removed),
            intact_bonds_retained=int(surviving_edges.sum()),
            previous_broken_bonds_reintroduced=0,
            max_start_position_error_mm=1000
            * float(np.linalg.norm(start["x"] - x, axis=1).max()),
        )
    parent_config = json.loads((previous / "config.json").read_text())
    config = json.loads((case / "config.json").read_text())
    if parent_config.get("tool_layout") == "horizontal_sleeve":
        from prepare import sha
        from panda import ROOT
        for key in ("tool_layout", "tool_asset", "payload_mass_kg", "stand_bounds_world_m"):
            if config[key] != parent_config[key]:
                raise ValueError(f"Assembly changed between strokes: {key}")
        for name, keys in (
            ("stroke.npz", ("verts", "faces", "edge", "blade_face_count", "tool_mass_kg", "tool_com_m", "tool_inertia_kg_m2")),
            ("initial.npz", ("blade", "xmin", "wrist")),
            ("../reference.npz", ("origin", "names", "base_and_mount_poses", "stand_bounds_world_m")),
        ):
            with np.load(previous / name) as old, np.load(case / name) as new:
                for key in keys:
                    np.testing.assert_array_equal(new[key], old[key], err_msg=key)
        if sha(previous / "kitchen-heights.npz") != sha(case / "kitchen-heights.npz"):
            raise ValueError("Support map changed between strokes")
        first = previous.parent.parent / "stroke-001/derived-inputs.json"
        digest = sha(ROOT / config["tool_asset"])
        if digest != json.loads(first.read_text())["tool_asset_sha256"]:
            raise ValueError("Sleeve USD changed since the first stroke was prepared")
        report.update(tool_asset_sha256=digest, assembly_verified=True)
    dump(case / "handoff-check.json", report)
