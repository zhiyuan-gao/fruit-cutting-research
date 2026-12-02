"""Measure the same three blade-contact predicates on the host or on the particle GPU."""

import numpy as np
import taichi as ti

Vec3 = ti.types.vector(3, ti.f64)
Mat3 = ti.types.matrix(3, 3, ti.f64)


def host_counts(sim, pos, rest, skin, edge, tip, rotation, radius, check_clear, *, cached):
    main = np.bincount(sim.labels).argmax()
    reactions = sim.tool_n.to_numpy()
    touch = np.any(reactions != 0, axis=1)
    body = sim.labels == main
    pulp = touch & body & ~skin
    count = int(np.count_nonzero(np.linalg.norm(pos[pulp] - tip, axis=1) <= radius))
    if not cached:
        pulp = np.any(sim.tool_n.to_numpy() != 0, axis=1) & body & ~skin
    local = rotation.inv().apply(pos[pulp] - tip) if pulp.any() else np.empty((0, 3))
    x, y, z = local.T
    edge_count = int(
        np.count_nonzero(
            (x >= edge[0, 0])
            & (x <= edge[-1, 0])
            & (
                (y - np.interp(x, edge[:, 0], edge[:, 1])) ** 2
                + (z - np.interp(x, edge[:, 0], edge[:, 2])) ** 2
                < 0.004**2
            )
        )
    )
    supported_count = 0
    if check_clear:
        if not cached:
            touch = np.any(sim.tool_n.to_numpy() != 0, axis=1)
        support = touch & body & (np.linalg.norm(pos - rest, axis=1) < 0.006)
        near = rotation.inv().apply(pos[support] - tip) if support.any() else np.empty((0, 3))
        supported_count = int(
            np.count_nonzero(
                (abs(near[:, 0]) < 0.034) & (abs(near[:, 1]) < 0.005) & (abs(near[:, 2]) < 0.006)
            )
        )
    return count, edge_count, supported_count


@ti.data_oriented
class DeviceCounts:
    def __init__(self, sim, rest, skin, edge):
        self.sim = sim
        self.skin = ti.field(ti.i32, shape=len(skin))
        self.skin.from_numpy(skin.astype("i4"))
        self.rest = ti.Vector.field(3, ti.f64, shape=len(rest))
        self.rest.from_numpy(rest.astype("f8"))
        self.edge = ti.Vector.field(3, ti.f64, shape=len(edge))
        self.edge.from_numpy(edge.astype("f8"))

    @ti.kernel
    def measure(
        self, tip: Vec3, inverse: Mat3, radius: ti.f64, main: ti.i32, check_clear: ti.i32
    ) -> ti.types.vector(3, ti.i32):
        count, edge_count, supported = 0, 0, 0
        for i in range(self.sim.count):
            if self.sim.piece[i] == main and self.sim.tool_n[i].dot(self.sim.tool_n[i]) != 0:
                x = ti.cast(self.sim.x[i], ti.f64)
                delta = x - tip
                local = inverse @ delta
                if self.skin[i] == 0:
                    if delta.norm_sqr() <= radius * radius:
                        count += 1
                    if self.edge[0][0] <= local[0] <= self.edge[self.edge.shape[0] - 1][0]:
                        low, high = 0, self.edge.shape[0] - 1
                        while high - low > 1:
                            mid = (low + high) // 2
                            if self.edge[mid][0] <= local[0]:
                                low = mid
                            else:
                                high = mid
                        a, b = self.edge[low], self.edge[high]
                        t = (local[0] - a[0]) / (b[0] - a[0])
                        e = a + t * (b - a)
                        if (local[1] - e[1]) ** 2 + (local[2] - e[2]) ** 2 < ti.f64(0.004) ** 2:
                            edge_count += 1
                if check_clear and (x - self.rest[i]).norm_sqr() < ti.f64(0.006) ** 2:
                    if abs(local[0]) < 0.034 and abs(local[1]) < 0.005 and abs(local[2]) < 0.006:
                        supported += 1
        return ti.Vector([count, edge_count, supported])
