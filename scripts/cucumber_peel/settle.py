"""Evolve an unloaded, still attached flap before removing it between recordings."""

import hashlib
import json
from pathlib import Path
import tempfile
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from continuation import end_material
from material import dump
from support import for_case


def settled_material(case, intervals=12):
    """Use the accepted end state and a clear blade for a short unrecorded wait."""
    result = json.loads((case / "result.json").read_text())
    if result["status"] != "complete" or not result["blade_clearance_confirmed"]:
        raise ValueError("A completed stroke with the blade clear is required")
    archive = (case / "result.json").resolve().parent
    checkpoint = archive / f"state-{result['completed_intervals']}.npz"
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    dest = case / "transition"
    if dest.exists():
        audit = json.loads((dest / "audit.json").read_text())
        if audit["source_sha256"] != digest or audit["intervals"] != intervals:
            raise ValueError(
                "The inter-stroke state belongs to another checkpoint or wait duration"
            )
        return dest / "material-end.npz"

    from mpm_cutting.backend import solver

    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=case) as tmp:
        stage = Path(tmp) / "transition"
        stage.mkdir()
        sim = solver(result.get("mpm_backend", "taichi"))(
            case,
            case,
            intervals,
            trace_inversions=True,
            cut_stencil=True,
            support_map=for_case(case),
            compensated_advection=True,
        )
        with np.load(checkpoint) as saved:
            for field in (
                "x",
                "v",
                "F",
                "side",
                "piece",
                "index",
                "anchor",
                "engaged",
                "broken",
                "blade_cut_endpoint",
                "opened_bonds",
                "work",
                "pcount",
                "partner",
                "pair_n",
                "pair_u",
                "position_remainder",
            ):
                getattr(sim, field).from_numpy(np.ascontiguousarray(saved[field]))
            sim.labels = saved["labels"]
            sim.edges_old = saved["edges_old"]
            sim.stencil.slots = saved["index"]
            sim.stencil.anchor = saved["anchor"]
            sim.stencil.near = np.any(sim.stencil.slots != sim.raw_index, axis=1).astype("i4")
            sim.stencil.next_slot = max(sim.original_nodes, int(sim.stencil.slots.max()) + 1)
            sim.split_near.from_numpy(sim.stencil.near)
            sim.support_primary[None] = int(np.bincount(sim.labels).argmax())
            before = saved["broken"]
        knife = np.array([0.0, 5.0, 0.0])
        orientation = Rotation.identity()
        minimum_j = float("inf")
        for _ in range(intervals):
            wrench, j = sim.advance(knife, orientation, knife, orientation, False)
            if np.any(wrench):
                raise ValueError("Unexpected blade contact during the inter-stroke wait")
            minimum_j = min(minimum_j, j)
        np.testing.assert_array_equal(sim.cuts(), before)
        end_material(stage, sim, intervals)
        dump(
            stage / "audit.json",
            dict(
                source_sha256=digest,
                source_checkpoint=str(checkpoint.relative_to(case)),
                intervals=intervals,
                duration_s=intervals * 0.002,
                substeps=sim.tick,
                dt_s=sim.dt,
                min_J=minimum_j,
                new_broken_bonds=0,
                robot_frames=0,
                wall_s=time.monotonic() - start,
            ),
        )
        stage.rename(dest)
    return dest / "material-end.npz"


if __name__ == "__main__":
    settled_material(Path(sys.argv[1]).resolve())
