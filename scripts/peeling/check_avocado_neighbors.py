"""Check cached pair impulses for persistent contact, an entering pair and row overflow."""

import argparse
from pathlib import Path

import numpy as np
import warp as wp

from avocado_benchmark import load_variant


def main(folder, device):
    load_variant("cached", folder)
    from reference_friction import (
        PairCache,
        rebuild_candidates,
        cache_speed_bound,
        ContactHistory,
        material_pairs,
        cached_pairs,
    )

    radius = 0.00031
    dt = 2e-6
    initial = np.array(
        [[0, 0, 0], [0.00054, 0, 0], [0, 0.00057, 0], [0.0020, 0, 0]], dtype=np.float32
    )
    rest = wp.array(initial, dtype=wp.vec3, device=device)
    n = len(initial)
    side = wp.array([1, 2, 2, 2], dtype=int, device=device)
    vel = wp.array(
        [[0.01, 0.002, 0], [-0.03, 0, 0], [0, -0.01, 0.02], [-0.005, 0, 0]],
        dtype=wp.vec3,
        device=device,
    )
    for case, capacity in [("persistent", 64), ("new_pair", 64), ("overflow", 1)]:
        answers = []
        for cached in (False, True):
            hist = ContactHistory(
                n, 2, 0.001054, 0.03, device, 0.25, 0.25, 0.03, 0.20
            ).h
            cache = PairCache()

            def zeros(shape, dtype=float):
                return wp.zeros(shape, dtype=dtype, device=device)

            cache.centers = zeros(n, wp.vec3)
            cache.count = zeros(n, int)
            cache.filled = zeros(n, int)
            cache.ids = zeros((n, capacity), int)
            cache.drift = zeros(1)
            cache.used_steps = zeros(1, int)
            cache.largest_row = zeros(1, int)
            step = zeros(1, int)
            rec = zeros(2)
            grid = wp.HashGrid(16, 16, 16, device=device)
            current = wp.array(initial, dtype=wp.vec3, device=device)
            grid.build(current, 2.1 * radius)
            if cached:
                wp.launch(
                    rebuild_candidates,
                    n,
                    [cache, step, current, grid.id, radius],
                    device=device,
                )
            impulses = []
            counts = []
            for tick in range(2):
                if case == "new_pair" and tick == 1:
                    moved = initial.copy()
                    moved[-1] = [-0.0005, 0, 0]
                    current.assign(moved)
                    grid.build(current, 2.1 * radius)
                step.assign(np.array([tick], np.int32))
                cache.drift.zero_()
                hist.max_speed.zero_()
                hist.pair_j.zero_()
                wp.launch(
                    cache_speed_bound,
                    n,
                    [vel, hist.max_speed, current, dt, cache],
                    device=device,
                )
                args = [
                    hist,
                    step,
                    current,
                    rest,
                    vel,
                    side,
                    grid.id,
                    radius,
                    1e-6,
                    dt,
                    0.25,
                    rec,
                    cache,
                ]
                for kernel in (material_pairs, cached_pairs):
                    wp.launch(kernel, n, args, device=device)
                impulses.append(hist.pair_j.numpy())
                counts.append(int(hist.pair_count.numpy()[(tick + 1) % 2].sum()))
            answers.append(impulses)
            if cached:
                expected = {"persistent": 2, "new_pair": 1, "overflow": 0}[case]
                assert int(cache.used_steps.numpy()[0]) == expected
                assert min(counts) > 0
                if case == "new_pair":
                    assert counts[1] > counts[0]
        np.testing.assert_allclose(answers[0], answers[1], rtol=2e-6, atol=1e-12)
        print(case, counts, "matched reference", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    main(a.folder, a.device)
