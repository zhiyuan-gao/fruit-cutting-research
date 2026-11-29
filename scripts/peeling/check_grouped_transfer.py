"""Check both reference-cell reductions with mixed cut sides and private grid nodes."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/mpm_cutting"))
from grouped_transfer import GroupedTransfer  # noqa: E402
from reference_cut import (  # noqa: E402
    Grid,
    Particles,
    Protocol,
    Tool,
    Trace,
    scatter,
    musl_scatter,
    stencil,
)


def check(device):
    rng = np.random.default_rng(283)
    xyz = 0.001 * np.indices((6, 5, 8)).reshape(3, -1).T
    n = len(xyz)
    raw, weights, gradients, coords = stencil(xyz, 0.002108)
    actual = raw.copy()
    actual[::3] += len(coords)
    nodes = len(coords) * 6

    def arr(data, dtype):
        return wp.array(np.ascontiguousarray(data), dtype=dtype, device=device)

    p = Particles()
    p.index, p.weight, p.gradient = (
        arr(actual, int),
        arr(weights, float),
        arr(gradients, wp.vec3),
    )
    p.x = arr(xyz, wp.vec3)
    v = rng.normal(0, 0.4, size=(n, 3))
    p.v = arr(v, wp.vec3)
    p.F = arr(np.eye(3)[None, :, :] + rng.normal(0, 0.025, (n, 3, 3)), wp.mat33)
    p.side = arr(np.arange(n) % 3, int)
    p.loaded = arr(np.zeros(n), int)
    p.active = arr((np.arange(n) % 7 != 0).astype("i4"), int)
    p.layered = 1
    masses = rng.uniform(0.8e-6, 1.3e-6, n)
    p.properties = arr(np.c_[masses, np.full(n, 1e6), np.full(n, 2e6)], wp.vec3)
    p.volume = 1e-9
    p.history.enabled = 1
    p.history.pair_j = arr(rng.normal(0, 2e-8, (n, 3)), wp.vec3)
    r = Protocol()
    r.step = arr([0], int)
    r.action = arr([[0, 0, 0, 0]], wp.vec4)
    r.dt = 4e-6
    r.pic = 0.01
    r.gravity = wp.vec3(0, -9.81, 0)
    g = Grid()
    g.fields = 3
    g.mass = wp.zeros(nodes, dtype=float, device=device)
    for key in ("momentum", "impulse"):
        setattr(g, key, wp.zeros(nodes, dtype=wp.vec3, device=device))
    g.vel = arr(rng.normal(0, 0.1, (nodes, 3)), wp.vec3)
    g.delta = arr(rng.normal(0, 0.1, (nodes, 3)), wp.vec3)
    m = SimpleNamespace(
        device=device,
        p=p,
        g=g,
        run=r,
        tool=Tool(),
        log=Trace(),
        neighbors=SimpleNamespace(id=wp.uint64(0)),
    )
    grouped = GroupedTransfer(m, raw)
    wp.launch(scatter, n, [p, g, m.tool, r, m.log, m.neighbors.id], device=device)
    data = [buf.numpy().copy() for buf in (g.mass, g.momentum, g.impulse)]
    for buf in (g.mass, g.momentum, g.impulse):
        buf.zero_()
    grouped.scatter(m)
    for buf, wanted in zip((g.mass, g.momentum, g.impulse), data, strict=True):
        np.testing.assert_allclose(buf.numpy(), wanted, rtol=3e-6, atol=1e-12)
    np.testing.assert_allclose(
        g.mass.numpy().sum(), masses[np.arange(n) % 7 != 0].sum(), rtol=1e-6
    )
    g.momentum.zero_()
    wp.launch(musl_scatter, n, [p, g, r], device=device)
    momentum, vel = g.momentum.numpy().copy(), p.v.numpy().copy()
    p.v.assign(v.astype("f4"))
    g.momentum.zero_()
    grouped.remap(m)
    np.testing.assert_allclose(g.momentum.numpy(), momentum, rtol=3e-6, atol=1e-12)
    np.testing.assert_allclose(p.v.numpy(), vel, rtol=1e-6, atol=1e-8)
    print(
        "Passed mass, momentum, impulses and MUSL velocity with mixed cut sides, private nodes and inactive particles."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    check(parser.parse_args().device)
