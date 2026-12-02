"""Compare the two contact branches on the same saved particle state and pairs."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import taichi as ti
from mpm_cutting.taichi_solver import TaichiPeel, zero


@ti.data_oriented
class Probe(TaichiPeel):
    @ti.kernel
    def buckets(self):
        for b in range(self.bins):
            self.head[b] = 0
        self.max_v[None] = 0.0
        for i in range(self.count):
            key = self.hash(ti.cast(ti.floor(self.x[i] / (2.1 * self.radius)), ti.i32))
            slot = ti.atomic_add(self.head[key], 1)
            if slot < 128:
                self.members[key, slot] = i
            ti.atomic_max(self.max_v[None], self.v[i].norm())

    @ti.kernel
    def contacts(self):
        for i in range(self.count):
            self.jpair[i] = zero()
        for i in range(self.count):
            self.material_contact(i)


def trial(case, state, optimized):
    sim = Probe(case, case, 1, cut_stencil=True, filter_contact_first=optimized)
    for field in ("x", "v", "piece", "index", "pcount", "partner", "pair_n", "pair_u", "counter"):
        value = state[field]
        if field == "counter":
            sim.counter[None] = int(value) % 2
        else:
            getattr(sim, field).from_numpy(value)
    sim.split_near.from_numpy(np.any(state["index"] != sim.raw_index, axis=1).astype("i4"))
    # Only the parity of the tick matters to the two contact buffers.
    sim.buckets()
    sim.contacts()
    ti.sync()
    timings = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(100):
            sim.contacts()
        ti.sync()
        timings.append((time.perf_counter() - start) * 10)
    dest = 1 - int(state["counter"]) % 2
    counts = sim.pcount.to_numpy()[dest]
    owners, slots = np.nonzero(np.arange(32)[None, :] < counts[:, None])
    pairs = np.sort(owners.astype("i8") * sim.count + sim.partner.to_numpy()[dest, owners, slots])
    return np.median(timings), pairs, sim.jpair.to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("report", type=Path)
    opt = parser.parse_args()
    rows = []
    for n in (500, 3500):
        with np.load(opt.case / f"state-{n}.npz") as ck:
            state = dict(ck)
        first, pairs, impulse = trial(opt.case, state, False)
        second, new, new_impulse = trial(opt.case, state, True)
        np.testing.assert_array_equal(new, pairs)
        np.testing.assert_allclose(new_impulse, impulse, atol=2e-9, rtol=3e-5)
        rows.append(
            dict(
                time_s=n * 0.002,
                old_ms=float(first),
                optimized_ms=float(second),
                pairs=len(new),
                max_impulse_difference_Ns=float(np.abs(impulse - new_impulse).max()),
            )
        )
        print(rows[-1], flush=True)
    opt.report.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
