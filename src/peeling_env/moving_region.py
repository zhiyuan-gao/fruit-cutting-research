"""Fixed far field and a moving fine MPM region for a longitudinal peeling pass."""

import numpy as np
import warp as wp


class MovingRegion:
    def __init__(self, sim, depths, origin, rotation, half_width_m):
        self.sim = sim
        self.half_width = half_width_m
        self.start_z = origin[2]
        self.depths = depths
        vertices = sim.geometry[0]
        self.box = np.stack((vertices.min(axis=0), vertices.max(axis=0)))
        self.last_origin = None
        self.last_rotation = None
        self.samples = []
        self.tool_radius = np.linalg.norm(vertices, axis=1).max()
        self.fixture = sim.pieces.raw_anchor.copy()
        self.active = np.ones(len(sim.rest), dtype=bool)
        self.keep_cut = np.zeros(len(sim.rest), dtype=bool)
        sim.model.p.active = wp.ones(len(sim.rest), dtype=int, device=sim.model.device)
        self.update(origin, rotation, force=True)

    def update(self, origin, rotation, force=False):
        # The expanded blade box includes travel between mask updates.
        if not force and self.last_origin is not None:
            travel = (
                np.linalg.norm(origin - self.last_origin)
                + (rotation * self.last_rotation.inv()).magnitude() * self.tool_radius
            )
            if travel < 0.001:
                return
        sim = self.sim
        xyz = sim.model.p.x.numpy()
        vel = sim.model.p.v.numpy()
        z = sim.rest[:, 2]
        local = rotation.inv().apply(xyz - origin)
        near_tool = np.all(
            (local >= self.box[0] - 0.004) & (local <= self.box[1] + 0.004), axis=1
        )
        window = np.abs(z - origin[2]) <= self.half_width
        swept_upper_layer = (
            (z >= min(self.start_z, origin[2]))
            & (z <= self.start_z + 0.005)
            & (self.depths <= 0.0095)
        )
        piece = sim.pieces.piece
        detached = piece != np.bincount(piece).argmax()
        if not np.all(sim.intact):
            self.keep_cut[sim.pieces.graph.edges[~sim.intact].ravel()] = True
        moved = np.linalg.norm(xyz - sim.rest, axis=1) >= 0.001
        moving = np.linalg.norm(vel, axis=1) >= 0.05
        active = (
            window
            | near_tool
            | swept_upper_layer
            | detached
            | self.keep_cut
            | moved
            | moving
        )
        self.last_origin = origin.copy()
        self.last_rotation = rotation
        if not force and np.array_equal(active, self.active):
            return
        sleeping = self.active & ~active
        if sleeping.any():
            vel[sleeping] = 0
            sim.model.p.v.assign(vel)
            # Sleeping material has zero blade impulse at the next observation.
            reaction = sim.model.p.last_reaction.numpy()
            reaction[sleeping] = 0
            sim.model.p.last_reaction.assign(reaction)
        self.active = active
        sim.model.p.active.assign(active.astype(np.int32))
        # Inactive tissue supplies a fixed boundary. Respect current private-node
        # mappings; a detached strip must not be clamped to the resting fruit.
        grid = (
            sim.model.p.index.numpy()
            if sim.pieces.split_steps
            else sim.pieces.raw_index
        )
        anchor = self.fixture.copy()
        anchor[grid[~active].ravel()] = 1
        sim.model.g.anchor.assign(anchor)
        self.samples.append((int(sim.tick), int(active.sum())))

    def on_split(self, origin, rotation):
        # Called immediately after PieceGrid rebuilds anchors from the fixture.
        self.fixture = self.sim.model.g.anchor.numpy().copy()
        self.update(origin, rotation, force=True)
