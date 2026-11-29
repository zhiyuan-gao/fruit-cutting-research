"""Advance the cucumber MPM between two measured blade poses (SI, MPM frame)."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from .fruit import DEFAULT_PROFILE, peeling_material
from .material_response import time_settings
from .physics import PieceGrid, make_cut, patch, resolve_blade_friction


class CucumberContact:
    def __init__(
        self,
        robot_dt,
        intervals,
        initial_pos,
        initial_rot,
        *,
        front_extent=0.020,
        back_extent=0.020,
        blade_station_m=None,
        tip_section=False,
        instrument=None,
        window_halfwidth_m=None,
        grouped_transfer=False,
        spacing=0.001,
        requested_step=4e-6,
        material=None,
    ):
        mat = (
            peeling_material("cucumber", DEFAULT_PROFILE)
            if material is None
            else material
        )
        settings = time_settings(
            mat, spacing, requested_step, grid_spacing_m=0.002108, cfl_factor=0.6
        )
        self.numerics = settings
        self.dt = settings["dt_s"]
        self.n = round(robot_dt / self.dt)
        if not np.isclose(self.dt * self.n, robot_dt, rtol=0.0, atol=1e-12):
            raise ValueError("Robot interval must contain a whole number of MPM steps")
        self.poll = settings["topology_poll_ticks"]
        steps = intervals * self.n
        xyz, self.skin, depths, prop, grid = patch(
            spacing,
            0.0115,
            back_extent,
            fruit="cucumber",
            material=mat,
            front_extent=front_extent,
            tip_section=tip_section,
        )
        self.rest = xyz
        action = np.zeros((steps, 4))
        action[:, 2] = 1
        self.model, g, self.broken, self.geometry = make_cut(
            "cucumber",
            xyz,
            prop,
            grid,
            spacing,
            self.dt,
            action,
            np.tile(initial_pos, (steps + 1, 1)),
            np.tile(initial_rot.as_quat(), (steps + 1, 1)),
            numerics=settings,
            blade_friction=resolve_blade_friction(mat),
            bottom_gap_halfwidth_m=0.012,
            blade_station_m=blade_station_m,
        )
        self.pieces = PieceGrid(self.model, g, self.broken)
        self.intact = np.ones(len(g.edges), dtype=bool)
        m = self.model
        dim = np.maximum(
            8, np.ceil(np.ptp(xyz, axis=0) / (2.1 * m.p.radius)).astype(int) + 2
        )
        m.neighbors = wp.HashGrid(*map(int, dim), device=m.device)
        m.neighbors.build(m.p.x, 2.1 * m.p.radius)
        self.tick = 0
        self.window = None
        if window_halfwidth_m is not None:
            from .moving_region import MovingRegion

            if not np.isfinite(window_halfwidth_m) or window_halfwidth_m <= 0:
                raise ValueError("Expected a positive moving-region half-width")
            self.window = MovingRegion(
                self, depths, initial_pos, initial_rot, window_halfwidth_m
            )
        if grouped_transfer:
            from grouped_transfer import GroupedTransfer

            m.grouped_transfer = GroupedTransfer(m, self.pieces.raw_index)
        self.graphs = {}
        if instrument is not None:
            instrument(m)
        # Polling boundaries (64 ticks) and 500-tick controller windows share a four-tick lattice.
        for size in (1, 4, 16, 64):
            with wp.ScopedCapture(device=m.device) as capture:
                for _ in range(size):
                    m.substep()
            self.graphs[size] = capture.graph

    def advance(self, p0, r0, p1, r1, can_cut):
        """Return force and moment about the blade origin at the END of this interval."""
        if self.window is not None:
            self.window.update(p0, r0)
        n = self.n
        start, end = self.tick, self.tick + n
        u = np.linspace(0, 1, n + 1)
        pos = p0 + u[:, None] * (p1 - p0)
        rv = (r1 * r0.inv()).as_rotvec()
        rot = Rotation.from_rotvec(u[:, None] * rv) * r0
        v = (p1 - p0) / (n * self.dt)
        action = np.zeros((n, 4))
        action[:, 0] = pos[:-1, 2]
        if can_cut:
            action[:, 1] = np.minimum(0.0, rot[:-1].inv().apply(v)[:, 2])
        action[:, 2] = 1
        m = self.model
        r = m.run
        r.origins[start : end + 1].assign(pos)
        r.rotations[start : end + 1].assign(rot.as_quat())
        r.omega[start:end].assign(np.tile(rv / (n * self.dt), (n, 1)))
        r.action[start:end].assign(action)
        while self.tick < end:
            boundary = min(end, (self.tick // self.poll + 1) * self.poll)
            for size in (64, 16, 4, 1):
                count = (boundary - self.tick) // size
                for _ in range(count):
                    wp.capture_launch(self.graphs[size])
                self.tick += count * size
            if self.tick % self.poll == 0:
                # The same edge set has exactly the same connected components.
                intact = self.broken.numpy() == 0
                if not np.array_equal(intact, self.intact):
                    old_splits = len(self.pieces.split_steps)
                    self.pieces.refresh(self.tick, intact)
                    self.intact = intact
                    if (
                        self.window is not None
                        and len(self.pieces.split_steps) != old_splits
                    ):
                        self.window.on_split(
                            pos[self.tick - start], rot[self.tick - start]
                        )
        j = m.log.force_impulse[start:end].numpy().astype(float)
        moment = m.log.moment_impulse[start:end].numpy().astype(float)
        ref = pos[:-1] + rot[:-1].apply(np.asarray(list(m.tool.wrist)))
        w = np.r_[j.sum(axis=0), (moment + np.cross(ref - p1, j)).sum(axis=0)] / (
            n * self.dt
        )
        jac = m.log.min_j[start:end].numpy()
        if (
            not np.isfinite(w).all()
            or not np.isfinite(jac).all()
            or jac.min() <= 0
            or m.history.h.max_count.numpy()[0] > m.history.h.partner.shape[2]
        ):
            raise FloatingPointError(f"Invalid MPM interval {end}, min J = {jac.min()}")
        return w, float(jac.min())


def serve(fd):
    """Isolate Warp 1.18 kernels from Isaac Sim 5.1's Warp 1.8 runtime."""
    from multiprocessing.connection import Connection

    with Connection(fd) as channel:
        robot_dt, steps, p, q = channel.recv()
        sim = CucumberContact(robot_dt, steps, p, Rotation.from_quat(q))
        channel.send((sim.rest, sim.skin, sim.dt))
        while True:
            try:
                op, args = channel.recv()
            except EOFError:
                return
            if op == "advance":
                p0, q0, p1, q1, cut = args
                channel.send(
                    sim.advance(
                        p0, Rotation.from_quat(q0), p1, Rotation.from_quat(q1), cut
                    )
                )
            elif op == "snapshot":
                channel.send(
                    (
                        sim.model.p.x.numpy(),
                        sim.pieces.piece,
                        bool(sim.broken.numpy().any()),
                    )
                )
            elif op == "finish":
                sim.pieces.refresh(sim.tick)
                channel.send(
                    (sim.pieces.piece, int(np.count_nonzero(sim.broken.numpy())))
                )
                return
            else:
                raise ValueError(op)


if __name__ == "__main__":
    import sys

    serve(int(sys.argv[1]))
