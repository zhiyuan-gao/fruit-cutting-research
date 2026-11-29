"""Small numerical checks for the paper friction law, MUSL transfer, and contact restart."""

from pathlib import Path
import sys

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from reference_cut import (  # noqa: E402
    Grid,
    Protocol,
    Particles,
    ReferenceCut,
    knife_geometry,
    musl_scatter,
    musl_grid,
)
from reference_friction import ContactHistory, material_pairs, tangent_response  # noqa: E402


@wp.kernel
def analytic(out: wp.array2d(dtype=wp.vec3)):
    i = wp.tid()
    n = wp.vec3(0.0, 0.0, 1.0)
    previous = n
    u = wp.vec3(0.1, 0.0, 0.0)
    v = wp.vec3(0.02, 0.0, 0.0)
    normal_j = float(1.0)
    if i == 1:
        v = wp.vec3(2.0, 0.0, 0.0)
        normal_j = 0.2
    elif i == 2:
        n = wp.vec3(1.0, 0.0, 0.0)
        v = wp.vec3()
    j, new_u, mode = tangent_response(
        u, previous, n, v, normal_j, 1.0, 0.1, 0.8, 0.4, 0.25, 0.25
    )
    out[i, 0] = j
    out[i, 1] = new_u
    out[i, 2] = wp.vec3(float(mode), 0.0, 0.0)


def verify_deformation_update():
    # Isolate the transfers with zero elastic stress and evaluate one complete
    # unconstrained step independently using float64.
    spacing, dx, dt = 0.001, 0.002, 5e-6
    points = (np.indices((4, 4, 4)).reshape(3, -1).T - [1.5, 1.5, -0.5]) * spacing
    v = np.random.default_rng(5).normal(0, 0.8, (len(points), 3))
    s = ReferenceCut(
        knife_geometry(ROOT),
        points,
        spacing,
        dx,
        {"density_kg_m3": 1000.0, "E_MPa": 0.0, "nu": 0.3},
        np.array([[0.050, 0, 0, 0]]),
        dt,
        80.0,
        0.03,
        False,
        [0, 0, 0],
        0.001,
        blademaster=True,
        pic_rate=np.log(2) / dt,
    )
    s.p.v.assign(v.astype("f4"))
    ids = s.p.index.numpy()
    w = s.p.weight.numpy().astype(float)
    grad = s.p.gradient.numpy().astype(float)
    mass = np.bincount(ids.ravel(), weights=w.ravel(), minlength=s.nodes)

    def transfer(velocity):
        mom = np.zeros((s.nodes, 3))
        np.add.at(mom, ids, w[:, :, None] * velocity[:, None, :])
        return np.divide(
            mom, mass[:, None], out=np.zeros_like(mom), where=mass[:, None] > 0
        )

    grid = transfer(v)
    vpic = (w[:, :, None] * grid[ids]).sum(1)
    second = transfer(0.5 * v + 0.5 * vpic)
    derivative = np.einsum("pki,pkj->pij", second[ids], grad)
    initial_derivative = np.einsum("pki,pkj->pij", grid[ids], grad)
    assert (np.abs(derivative - initial_derivative) * dt).max() > 1e-4
    s.substep()
    np.testing.assert_allclose(
        s.p.F.numpy(), np.eye(3) + dt * derivative, rtol=3e-7, atol=2e-7
    )
    np.testing.assert_allclose(s.p.x.numpy(), points + dt * vpic, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(
        s.p.v.numpy(), 0.5 * v + 0.5 * vpic, rtol=2e-6, atol=3e-7
    )


def verify():
    verify_deformation_update()
    dev = "cuda:0"

    def arr(a, dtype):
        return wp.array(np.ascontiguousarray(a), dtype=dtype, device=dev)

    out = wp.zeros((3, 3), dtype=wp.vec3, device=dev)
    wp.launch(analytic, 3, [out], device=dev)
    value = out.numpy()
    expected = [
        [[-0.255, 0, 0], [0.102, 0, 0], [0, 0, 0]],
        [[-0.08, 0, 0], [-0.168, 0, 0], [1, 0, 0]],
        [[0, 0, 0.25], [0, 0, -0.1], [0, 0, 0]],
    ]
    np.testing.assert_allclose(value, expected, atol=3e-7)

    # Three side codes share one node. Compare both the re-scattered particle
    # momenta and the node velocities against a direct evaluation of (8),(17).
    sides = np.array([0, 1, 2, 2])
    vel = np.array([[1.0, -1, 0], [0, 2, 3], [-1, 0, 2], [3, 1, 0]])
    gv = np.array([[0.25, -0.5, 1], [1, 2, -0.5], [-1, 0.25, 2]])
    dv = gv * 0.3
    p = Particles()
    n = len(sides)
    p.mass = 0.5
    p.side = arr(sides, int)
    p.v = arr(vel, wp.vec3)
    p.index = arr(np.zeros((n, 27), int), int)
    w = np.zeros((n, 27))
    w[:, 0] = 1
    p.weight = arr(w, float)
    g = Grid()
    mass = 0.5 * np.bincount(sides)
    g.mass = arr(mass, float)
    g.momentum = arr(np.zeros((3, 3)), wp.vec3)
    g.vel = arr(gv, wp.vec3)
    g.delta = arr(dv, wp.vec3)
    g.impulse = arr(np.zeros((3, 3)), wp.vec3)
    g.anchor = arr([0], int)
    r = Protocol()
    r.pic = 0.3
    r.step = arr([0], int)
    r.action = arr([[0, 0, 1, 0]], wp.vec4)
    wp.launch(musl_scatter, n, [p, g, r], device=dev)
    vp = 0.3 * gv[sides] + 0.7 * (vel + dv[sides])
    weighted = np.zeros((3, 3))
    np.add.at(weighted, sides, 0.5 * vp)
    np.testing.assert_allclose(p.v.numpy(), vp, atol=3e-7)
    np.testing.assert_allclose(g.momentum.numpy(), weighted, atol=3e-7)
    expect = weighted.copy()
    for other in (1, 2):
        exchange = (mass[0] * weighted[other] - mass[other] * weighted[0]) / mass.sum()
        expect[0] += exchange
        expect[other] -= exchange
    wp.launch(musl_grid, 3, [g, r], device=dev)
    np.testing.assert_allclose(g.impulse.numpy(), expect / mass[:, None], atol=3e-7)
    np.testing.assert_allclose(
        (g.impulse.numpy() * mass[:, None]).sum(0), weighted.sum(0), atol=3e-7
    )
    g.anchor.assign(np.ones(1, dtype=np.int32))
    wp.launch(musl_grid, 3, [g, r], device=dev)
    assert not g.impulse.numpy().any()

    # One opposite-side pair. Restart from odd parity, then separate for one
    # step: snapping back into contact must start with a fresh spring.
    def new_history():
        return ContactHistory(2, 5, 0.001, 0.1, dev, 0.25, 0.25, None, 0.2)

    hist = new_history()
    side = arr([1, 2], int)
    xyz = arr([[0.0, 0, 0], [0.0009, 0, 0]], wp.vec3)
    vel = arr([[0.0, 0.005, 0], [0, 0, 0]], wp.vec3)
    rest = arr(xyz.numpy(), wp.vec3)
    grid = wp.HashGrid(8, 8, 8, device=dev)
    sums = arr(np.zeros(5), float)

    def pair(h, step):
        h.h.pair_j.zero_()
        grid.build(xyz, 0.0012)
        wp.launch(
            material_pairs,
            2,
            [
                h.h,
                arr([step], int),
                xyz,
                rest,
                vel,
                side,
                grid.id,
                0.0005,
                1.0,
                0.001,
                0.25,
                sums,
            ],
            device=dev,
        )
        j = h.h.pair_j.numpy()
        np.testing.assert_allclose(j[0], -j[1], atol=1e-8)
        return j

    first = pair(hist, 0)
    saved = hist.snapshot(1)
    assert saved["pair_counts"].sum() == 1 and np.linalg.norm(saved["pair_u"]) > 0
    restored = new_history()
    restored.restore(saved)
    second = pair(hist, 1)
    np.testing.assert_allclose(second, pair(restored, 0), atol=1e-8)
    assert abs(second[0, 1]) > abs(first[0, 1])
    xyz.assign(np.array([[0.0, 0, 0], [0.003, 0, 0]], dtype=np.float32))
    assert not pair(hist, 2).any() and not hist.snapshot(3)["pair_counts"].any()
    xyz.assign(rest.numpy())
    np.testing.assert_allclose(pair(hist, 3), first, atol=1e-8)
    print(
        "Passed stick, slip, normal transport, compatible MUSL momentum, clamps, equal-and-opposite pairs, restart and release."
    )


if __name__ == "__main__":
    verify()
