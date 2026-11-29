"""Compare two-cut compatible transfers to an independent momentum exchange."""

from pathlib import Path
import sys

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/mpm_cutting"))
from reference_cut import Grid, Protocol, Trace, update_grid  # noqa: E402


def check():
    wp.init()
    dev = "cuda:0"
    rng = np.random.default_rng(45)
    mass = rng.uniform(0.1, 4, 9).astype("f4")
    g = Grid()
    g.fields = 9
    g.mass = wp.array(mass, device=dev)
    g.anchor = wp.zeros(1, dtype=int, device=dev)
    for name in ("impulse", "momentum", "vel", "delta"):
        setattr(g, name, wp.zeros(9, dtype=wp.vec3, device=dev))
    r = Protocol()
    r.step = wp.zeros(1, dtype=int, device=dev)
    r.action = wp.zeros(1, dtype=wp.vec4, device=dev)
    for source in range(9):
        kick = np.zeros((9, 3), "f4")
        kick[source, 0] = 1.0
        g.impulse.assign(kick)
        wp.launch(update_grid, 1, [g, r, Trace()], device=dev)
        got = (g.vel.numpy() * mass[:, None])[:, 0]
        expected = np.zeros(9)
        for other in range(9):
            if other == source:
                continue
            conflict = any(
                {a, b} == {1, 2} for a, b in zip(divmod(source, 3), divmod(other, 3))
            )
            if not conflict:
                expected[other] = mass[other] / mass.sum()
        expected[source] = 1 - expected.sum()
        np.testing.assert_allclose(got, expected, atol=2e-7)
        np.testing.assert_allclose(got.sum(), 1, atol=3e-7)
    print(
        "All nine impulse sources retained both conflicts and conserved total momentum."
    )


if __name__ == "__main__":
    check()
