"""Common topology, command interpolation, and wrench integration for peeling."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class Stroke:
    def topology(self):
        if not self.cut_stencil:
            self.resolve_cut_openings(self.tick)
        intact = self.broken.to_numpy() == 0
        if np.array_equal(self.edges_old, intact):
            return
        changed = np.flatnonzero(self.edges_old != intact)
        if self.cut_stencil:
            self.stencil.update(intact, changed)
            self.index.from_numpy(self.stencil.slots)
            self.anchor.from_numpy(self.stencil.anchor)
            self.split_near.from_numpy(self.stencil.near)
        self.edges_old = intact
        edges = self.edges_np[intact]
        graph = coo_matrix(
            (np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])),
            shape=(self.count, self.count),
        )
        labels = connected_components(graph, directed=False)[1].astype("i4")
        if self.has_support:
            self.support_primary[None] = int(np.bincount(labels).argmax())
        if np.array_equal(labels, self.labels):
            return
        if self.cut_stencil:
            self.piece.from_numpy(labels)
            self.labels = labels
            return
        minor = labels != np.bincount(labels).argmax()
        grid = self.raw_index.copy()
        values, inverse = np.unique(
            labels[minor, None].astype("i8") * self.original_nodes + grid[minor],
            return_inverse=True,
        )
        private = np.arange(
            self.original_nodes, min(self.original_nodes + len(values), self.nodes)
        )
        if len(private) < len(values):
            # Detached components each need their own (component, reference node) slot.
            # Background slots untouched by the main component can serve the overflow.
            unused = np.ones(self.original_nodes, dtype=bool)
            unused[grid[~minor]] = False
            extra = np.flatnonzero(unused)[: len(values) - len(private)]
            private = np.concatenate((private, extra))
            if len(private) < len(values):
                raise ValueError(
                    f"Need {len(values)} private nodes; only {len(private)} slots available"
                )
        grid[minor] = private[inverse.reshape(grid[minor].shape)]
        anchor = self.raw_anchor.copy()
        anchor[private] = self.raw_anchor[values % self.original_nodes]
        self.index.from_numpy(grid)
        self.anchor.from_numpy(anchor)
        self.piece.from_numpy(labels)
        self.labels = labels

    def advance(self, p0, r0, p1, r1, can_cut):
        start = self.tick
        n = self.substeps
        u = np.linspace(0.0, 1.0, n + 1)
        pos = p0 + u[:, None] * (p1 - p0)
        rv = (r1 * r0.inv()).as_rotvec()
        rot = Rotation.from_rotvec(u[:, None] * rv) * r0
        vel = (p1 - p0) / (n * self.dt)
        forward = (
            np.minimum(0.0, rot[:-1].inv().apply(vel)[:, 2]) if can_cut else np.zeros(n)
        )
        self.pose.from_numpy(pos.astype("f4"))
        self.q.from_numpy(rot.as_quat().astype("f4"))
        self.omega.from_numpy(np.tile(rv / (n * self.dt), (n, 1)).astype("f4"))
        self.forward.from_numpy(forward.astype("f4"))
        for _ in range(n):
            self.step()
            self.tick += 1
            if self.tick % self.topology_period == 0:
                self.topology()
        self.collect(start)
        data = self.probe.to_numpy().astype(float)
        j = data[:, 6].min()
        if (
            not np.all(np.isfinite(data))
            or j <= 0
            or self.max_count[None] > 32
            or self.bin_peak[None] > 128
        ):
            raise FloatingPointError(
                f"invalid interval {self.tick}, min J {j}, pairs {self.max_count[None]}, bucket {self.bin_peak[None]}"
            )
        ref = pos[:-1] + rot[:-1].apply(np.asarray(self.wrist))
        w = np.r_[
            data[:, :3].sum(0), (data[:, 3:6] + np.cross(ref - p1, data[:, :3])).sum(0)
        ] / (n * self.dt)
        return w, j

    def positions(self):
        return self.x.to_numpy()

    def cuts(self):
        return self.broken.to_numpy()
