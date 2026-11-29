"""Locally sum TLMPM transfers from particles in the same reference cell."""

import numpy as np
import warp as wp

from reference_cut import (
    Grid,
    Particles,
    Protocol,
    Tool,
    Trace,
    bank_node,
    musl_velocity,
    properties,
    scatter_terms,
)


@wp.kernel
def prepare_scatter(
    p: Particles,
    tool: Tool,
    run: Protocol,
    log: Trace,
    neighbors: wp.uint64,
    net: wp.array(dtype=wp.vec3),
    stress_out: wp.array(dtype=wp.mat33),
):
    i = wp.tid()
    if p.active.shape[0] and p.active[i] == 0:
        return
    impulse, stress = scatter_terms(i, p, tool, run, log, neighbors)
    net[i] = impulse
    stress_out[i] = stress


@wp.kernel
def cell_scatter(
    p: Particles,
    g: Grid,
    run: Protocol,
    offsets: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    net: wp.array(dtype=wp.vec3),
    stress: wp.array(dtype=wp.mat33),
):
    # A warp processes all 27 stencil corners of one cell. Each lane reduces
    # contributions to its corner locally before publishing to the shared grid.
    tid = wp.tid()
    cell, b = tid // 32, tid % 32
    if b >= 27:
        return
    previous = int(-1)
    mass = float(0.0)
    mom = wp.vec3()
    impulse = wp.vec3()
    for k in range(offsets[cell], offsets[cell + 1]):
        i = ids[k]
        if p.active.shape[0] and p.active[i] == 0:
            continue
        node = bank_node(p, g, i, b)
        if node != previous and previous >= 0:
            wp.atomic_add(g.mass, previous, mass)
            wp.atomic_add(g.momentum, previous, mom)
            wp.atomic_add(g.impulse, previous, impulse)
            mass = 0.0
            mom = wp.vec3()
            impulse = wp.vec3()
        previous = node
        w = p.weight[i, b]
        wm = w * properties(p, i)[0]
        mass += wm
        mom += wm * p.v[i]
        impulse += w * net[i] - run.dt * p.volume * (stress[i] * p.gradient[i, b])
    if previous >= 0:
        wp.atomic_add(g.mass, previous, mass)
        wp.atomic_add(g.momentum, previous, mom)
        wp.atomic_add(g.impulse, previous, impulse)


@wp.kernel
def update_velocity(p: Particles, g: Grid, run: Protocol):
    i = wp.tid()
    if p.active.shape[0] and p.active[i] == 0:
        return
    musl_velocity(i, p, g, run)


@wp.kernel
def cell_momentum(
    p: Particles, g: Grid, offsets: wp.array(dtype=int), ids: wp.array(dtype=int)
):
    tid = wp.tid()
    cell, b = tid // 32, tid % 32
    if b >= 27:
        return
    previous = int(-1)
    mom = wp.vec3()
    for k in range(offsets[cell], offsets[cell + 1]):
        i = ids[k]
        if p.active.shape[0] and p.active[i] == 0:
            continue
        node = bank_node(p, g, i, b)
        if node != previous and previous >= 0:
            wp.atomic_add(g.momentum, previous, mom)
            mom = wp.vec3()
        previous = node
        mom += (properties(p, i)[0] * p.weight[i, b]) * p.v[i]
    if previous >= 0:
        wp.atomic_add(g.momentum, previous, mom)


class GroupedTransfer:
    def __init__(self, model, reference_index):
        base = reference_index[:, 0]
        ids = np.argsort(base, kind="stable")
        offsets = np.r_[0, np.flatnonzero(np.diff(base[ids])) + 1, len(ids)]
        self.cells = len(offsets) - 1
        self.ids = wp.array(ids.astype(np.int32), dtype=int, device=model.device)
        self.offsets = wp.array(
            offsets.astype(np.int32), dtype=int, device=model.device
        )
        self.net = wp.empty(len(ids), dtype=wp.vec3, device=model.device)
        self.stress = wp.empty(len(ids), dtype=wp.mat33, device=model.device)

    def scatter(self, m):
        wp.launch(
            prepare_scatter,
            len(self.ids),
            [m.p, m.tool, m.run, m.log, m.neighbors.id, self.net, self.stress],
            device=m.device,
        )
        wp.launch(
            cell_scatter,
            32 * self.cells,
            [m.p, m.g, m.run, self.offsets, self.ids, self.net, self.stress],
            device=m.device,
        )

    def remap(self, m):
        wp.launch(update_velocity, len(self.ids), [m.p, m.g, m.run], device=m.device)
        wp.launch(
            cell_momentum,
            32 * self.cells,
            [m.p, m.g, self.offsets, self.ids],
            device=m.device,
        )
