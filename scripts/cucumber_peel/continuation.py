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
