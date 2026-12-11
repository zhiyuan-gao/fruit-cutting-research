"""Direct-registration Warp solver for the current full-shell collection cases."""

from types import SimpleNamespace

import numpy as np
import warp as wp

from . import warp_kernels as kernels
from .cut_stencil import CutStencil
from .stroke import Stroke


class CheckpointField:
    """Keep the existing NumPy checkpoint layout, including zero-dimensional counters."""

    def __init__(self, array, scalar=False):
        self.array = array
        self.scalar = scalar

    def to_numpy(self):
        data = self.array.numpy()
        return data.reshape(()) if self.scalar else data

    def from_numpy(self, data):
        self.array.assign(np.ascontiguousarray(data))

    def __getitem__(self, key):
        if key is not None or not self.scalar:
            raise IndexError("Expected a scalar checkpoint field")
        return self.array.numpy().item()

    def __setitem__(self, key, value):
        if key is not None or not self.scalar:
            raise IndexError("Expected a scalar checkpoint field")
        self.array.fill_(value)


class DeviceCounts:
    def __init__(self, sim, rest, skin, edge):
        self.sim = sim
        self.rest = wp.array(rest, dtype=wp.vec3d)
        self.skin = wp.array(skin.astype("i4"), dtype=int)
        self.edge = wp.array(edge, dtype=wp.vec3d)
        self.result = wp.zeros(3, dtype=int)

    def measure(self, tip, inverse, radius, main, check_clear):
        self.result.zero_()
        wp.launch(
            kernels.observe,
            self.sim.count,
            [
                self.sim.material,
                self.rest,
                self.skin,
                self.edge,
                wp.vec3d(tip),
                wp.mat33d(inverse),
                float(radius),
                int(main),
                int(check_clear),
                self.result,
            ],
        )
        return self.result.numpy()


class WarpPeel(Stroke):
    def __init__(
        self,
        src,
        d,
        intervals,
        *,
        trace_inversions,
        cut_stencil,
        support_map,
        compensated_advection,
    ):
        if not cut_stencil or support_map is None:
            raise ValueError(
                "The Warp collection solver requires bond-stencil cuts and a support map"
            )
        wp.set_device("cuda:0")
        self.sync = wp.synchronize_device
        self.cut_stencil = True
        self.has_support = True
        self.compensated_advection = compensated_advection
        self.material = p = kernels.Material()
        self.neighbors = h = kernels.Neighbors()
        self.grid = g = kernels.Grid()
        self.tool = t = kernels.Tool()
        self.run = r = kernels.Run()
        self.trace = log = kernels.Trace()
        self.bonds = bonds = kernels.Bonds()

        def field(
            group,
            name,
            dtype,
            shape=None,
            *,
            source=None,
            value=0,
            scalar=False,
            alias=None,
        ):
            if source is not None:
                array = wp.array(np.ascontiguousarray(source), dtype=dtype)
            else:
                array = wp.full(1 if scalar else shape, value=value, dtype=dtype)
            if group is not None:
                setattr(group, name, array)
            setattr(self, alias or name, CheckpointField(array, scalar))
            return array

        with np.load(d / "initial.npz") as init:
            for name in (
                "pic",
                "dt",
                "keff",
                "radius",
                "volume",
                "exclusion",
                "friction",
                "static_tool",
                "static_pair",
                "gamma_k",
                "gamma_c",
                "normal_scale",
            ):
                setattr(r, name, float(init[name]))
            self.dt = float(init["dt"])
            self.wrist = tuple(init["wrist"])
            t.wrist = wp.vec3(self.wrist)
            r.gravity = wp.vec3(init["gravity"])
            for name in ("pitch", "xmin", "half_band"):
                setattr(t, name, float(init[name]))
            self.original_nodes = int(init["original_nodes"])
            self.raw_index = init["index"]
            self.raw_anchor = init["anchor"]
            field(p, "reference_index", int, source=self.raw_index)
            field(p, "index", int, source=self.raw_index)
            field(p, "prop", wp.vec3, source=init["prop"])
            field(p, "weight", float, source=init["weight"])
            field(p, "grad", wp.vec3, source=init["gradient"])
            field(g, "anchor", int, source=self.raw_anchor)
            field(g, "offset", int, source=init["offsets"])
            field(g, "ids", int, source=init["index_cells"])
            field(t, "blade", wp.vec2, source=init["blade"])
            bonds.spread = int(np.ceil(2 * 0.002108 / float(init["pitch"])))
        with np.load(src / "stroke.npz") as source:
            xyz = source["rest"].astype("f4")
            self.edges_np = source["edges"].astype("i4")
            verts = source["verts"].astype("f4")
            faces = source["faces"].astype("i4")
            t.blade_faces = int(source["blade_face_count"])
            self.mesh = SimpleNamespace(
                has_housing=True,
                collision=wp.Mesh(
                    wp.array(verts, dtype=wp.vec3), wp.array(faces.ravel(), dtype=int)
                ),
            )
            t.mesh = self.mesh.collision.id
            t.bbox_lo = wp.vec3(verts.min(axis=0))
            t.bbox_hi = wp.vec3(verts.max(axis=0))
        with np.load(support_map) as surface:
            field(r, "heights", float, source=surface["height_m"])
            r.origin = wp.vec2(surface["origin_xz_m"])
            r.floor_y = float(surface["floor_y_m"])
            r.support_pitch = float(surface["pitch_m"])
        field(r, "primary", int, scalar=True, alias="support_primary")
        r.compensated = int(compensated_advection)
        self.count = n = len(xyz)
        self.nodes = len(self.raw_anchor)
        self.cells = len(g.offset) - 1
        self.substeps = round(0.002 / self.dt)
        if not np.isclose(self.substeps * self.dt, 0.002, rtol=0.0, atol=1e-9):
            raise ValueError("Expected an integer number of substeps per 2 ms command")
        r.substeps = self.substeps
        self.topology_period = max(1, round(0.000256 / self.dt))
        self.tick = 0
        field(r, "counter", int, scalar=True)
        self.labels = np.zeros(n, "i4")
        self.edges_old = np.ones(len(self.edges_np), bool)
        self.stencil = CutStencil(
            self.raw_index, self.raw_anchor, self.original_nodes, self.edges_np
        )
        self.stencil.update(self.edges_old)
        self.index.from_numpy(self.stencil.slots)
        self.anchor.from_numpy(self.stencil.anchor)
        field(p, "split_near", int, source=self.stencil.near)
        field(p, "rest", wp.vec3, source=xyz)
        field(p, "x", wp.vec3, source=xyz)
        field(
            p, "F", wp.mat33, source=np.broadcast_to(np.eye(3, dtype="f4"), (n, 3, 3))
        )
        field(p, "stress", wp.mat33, n)
        for name in (
            "v",
            "net",
            "before",
            "after",
            "tool_u",
            "tool_n",
            "position_remainder",
        ):
            field(p, name, wp.vec3, n)
        for name in ("piece", "side"):
            field(p, name, int, n)
        field(p, "work", float, n)
        field(bonds, "edges", wp.vec2i, source=self.edges_np)
        field(bonds, "engaged", int, len(t.blade))
        field(bonds, "broken", int, len(self.edges_np))
        field(bonds, "blade_cut_endpoint", int, n)
        field(None, "opened_bonds", int, len(self.edges_np))
        dims = np.maximum(
            8, np.ceil(np.ptp(xyz, axis=0) / (2.1 * r.radius)).astype(int) + 2
        )
        h.dims = wp.vec3i(dims)
        bins = int(np.prod(dims))
        field(h, "head", int, bins)
        field(h, "members", int, (bins, 128))
        for name in ("max_count", "bin_peak"):
            field(h, name, int, scalar=True)
        field(h, "max_v", float, scalar=True)
        field(h, "jpair", wp.vec3, n)
        field(h, "pcount", int, (2, n))
        field(h, "partner", int, (2, n, 32))
        for name in ("pair_u", "pair_n"):
            field(h, name, wp.vec3, (2, n, 32))
        field(g, "bankmass", float, self.nodes * 3)
        for name in ("mom", "imp", "gv", "gd"):
            field(g, name, wp.vec3, self.nodes * 3)
        field(t, "pose", wp.vec3, self.substeps + 1)
        field(t, "q", wp.quat, self.substeps + 1)
        field(t, "omega", wp.vec3, self.substeps)
        field(t, "forward", float, self.substeps)
        field(None, "probe", float, (self.substeps, 7))
        steps = intervals * self.substeps
        for name in ("force", "moment", "clamp"):
            field(log, name, wp.vec3, steps)
        field(log, "energy", wp.vec2, steps)
        field(log, "parts", wp.vec4, steps)
        field(log, "stick", int, (steps, 4))
        field(log, "fr_energy", float, (steps, 4))
        for name in ("tool_work", "friction_loss", "pair_sum"):
            field(log, name, float, steps)
        field(log, "minimum", float, steps, value=10.0)
        for name in ("center_gap", "segment_gap"):
            field(log, name, float, steps, value=0.02)
        for name in ("inside", "crossings"):
            field(log, name, int, steps)
        field(log, "housing_contacts", int, intervals)
        field(log, "housing_normal_impulse", float, intervals)
        log.trace_inversions = int(trace_inversions)
        field(log, "inversion_tick", int, n)
        field(log, "inversion_piece", int, n)
        field(log, "inversion_J", float, n)
        field(log, "inversion_x", wp.vec3, n)
        field(log, "inversion_tool_normal", wp.vec3, n)
        wp.load_module(kernels, device="cuda:0")
        with wp.ScopedCapture(device="cuda:0") as capture:
            self._substep()
        self.step_graph = capture.graph
        self.sync()

    def _substep(self):
        p, h, g, t, r, log = (
            self.material,
            self.neighbors,
            self.grid,
            self.tool,
            self.run,
            self.trace,
        )
        for a in (g.bankmass, g.mom, g.imp, h.head, h.max_v):
            a.zero_()
        wp.launch(kernels.register, self.count, [p, h, r])
        wp.launch(kernels.contacts, self.count, [p, h, r, log])
        wp.launch(kernels.prepare, self.count, [p, h, t, r, log])
        wp.launch(kernels.scatter, self.cells * 32, [p, g, r, 0])
        wp.launch(kernels.update_grid, self.nodes, [g, r, log])
        g.mom.zero_()
        wp.launch(kernels.velocity, self.count, [p, g, r])
        wp.launch(kernels.scatter, self.cells * 32, [p, g, r, 1])
        wp.launch(kernels.remap, self.nodes * 3, [g])
        wp.launch(kernels.gather, self.count, [p, g, t, r, log])
        wp.launch(kernels.cut, len(self.edges_np), [p, self.bonds, t, r])
        wp.launch(kernels.increment, 1, [r])

    def step(self):
        wp.capture_launch(self.step_graph)

    def collect(self, start):
        wp.launch(kernels.probe, self.substeps, [self.trace, start, self.probe.array])
