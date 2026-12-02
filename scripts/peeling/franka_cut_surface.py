"""Reconstruct both lips of a sampled MPM cut from its timestamped lattice bonds."""

from functools import lru_cache
import heapq

import numpy as np


class CutSurface:
    def __init__(self, rest, edges, break_tick, spacing):
        self.rest = rest
        lattice = np.rint((rest - rest.min(axis=0)) / spacing).astype(int)
        sites = {tuple(x): i for i, x in enumerate(lattice)}
        self.forever = np.iinfo(np.int32).max
        lifetime = np.where(break_tick > 0, break_tick, self.forever)
        bonds = {tuple(sorted(e)): int(t) for e, t in zip(edges, lifetime, strict=True)}

        @lru_cache(maxsize=None)
        def local_lifetime(a, b):
            # Widest intact path inside the smallest lattice box joining the
            # supports. A distant uncut end cannot weld the two lips together.
            if a == b:
                return self.forever
            direction = np.sign(lattice[b] - lattice[a])
            best = 0
            for axis in np.flatnonzero(direction):
                step = lattice[a].copy()
                step[axis] += direction[axis]
                n = sites.get(tuple(step))
                if n is not None:
                    bond = bonds.get(tuple(sorted((a, n))), 0)
                    if bond:
                        best = max(best, min(bond, local_lifetime(n, b)))
                        if best == self.forever:
                            break
            return best

        self.local_lifetime = local_lifetime

        @lru_cache(maxsize=None)
        def surface_lifetime(a, b):
            direct = local_lifetime(a, b)
            if direct:
                return direct
            # At the outer surface a straight lattice path can cross an empty
            # site. Look for an actual bonded route in the adjacent material
            # cells and retain the face only while at least one route survives.
            low = np.minimum(lattice[a], lattice[b]) - 1
            high = np.maximum(lattice[a], lattice[b]) + 1
            best = {a: self.forever}
            queue = [(-self.forever, a)]
            while queue:
                neg, node = heapq.heappop(queue)
                until = -neg
                if node == b:
                    return until
                if until < best[node]:
                    continue
                for axis in range(3):
                    for direction in (-1, 1):
                        coord = lattice[node].copy()
                        coord[axis] += direction
                        if not low[axis] <= coord[axis] <= high[axis]:
                            continue
                        other = sites.get(tuple(coord))
                        if other is None:
                            continue
                        time = min(until, bonds.get(tuple(sorted((node, other))), 0))
                        if time > best.get(other, 0):
                            best[other] = time
                            heapq.heappush(queue, (-time, other))
            return 0

        self.surface_lifetime = surface_lifetime
        cut = edges[break_tick > 0]
        self.ticks = break_tick[break_tick > 0]
        if not len(cut):
            return
        delta = lattice[cut[:, 1]] - lattice[cut[:, 0]]
        if not np.all(np.abs(delta).sum(axis=1) == 1):
            raise ValueError("Cut surfaces require nearest-neighbor Cartesian bonds")
        cut = np.where((delta.sum(axis=1) > 0)[:, None], cut, cut[:, ::-1])
        axis = np.abs(delta).argmax(axis=1)
        midpoint = (rest[cut[:, 0]] + rest[cut[:, 1]]) / 2
        # Four dual cells around each bond, wound about its positive axis.
        tangent = np.eye(3, dtype=int)[(axis + 1) % 3]
        across = np.eye(3, dtype=int)[(axis + 2) % 3]
        offsets = np.stack([-tangent-across, tangent-across, tangent+across, across-tangent], axis=1)
        corners = lattice[cut].sum(axis=1)[:, None] + offsets
        unique, cell = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
        self.cell = cell.reshape(-1, 4)
        self.centers = rest.min(axis=0) + unique * spacing / 2
        self.midpoints = midpoint
        low = (unique - 1) // 2
        bits = np.array(list(np.ndindex(2, 2, 2)))
        self.support = np.array([[sites.get(tuple(x), -1) for x in row + bits] for row in low])
        self.end_slots = (lattice[cut][:, :, None] - low[self.cell][:, None]) @ [4, 2, 1]

        # Store the time at which each pair of supports loses its last path
        # inside this dual cell. Only eight nodes and twelve possible bonds.
        n = len(unique)
        self.connection = np.zeros((n, 8, 8), dtype=np.int32)
        for k in range(8):
            self.connection[:, k, k] = np.where(self.support[:, k] >= 0, self.forever, 0)
            for bit in (1, 2, 4):
                j = k ^ bit
                if j > k:
                    pairs = zip(self.support[:, k], self.support[:, j])
                    times = [bonds.get(tuple(sorted(pair)), 0) for pair in pairs]
                    self.connection[:, k, j] = self.connection[:, j, k] = times
        for k in range(8):
            through = np.minimum(self.connection[:, :, k, None], self.connection[:, None, k, :])
            np.maximum(self.connection, through, out=self.connection)

    def lifetimes(self, pairs, *, outer_surface=False):
        unique, index = np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
        lifetime = self.surface_lifetime if outer_surface else self.local_lifetime
        times = np.array([lifetime(int(a), int(b)) for a, b in unique])
        return times[index].reshape(pairs.shape[:-1])

    def geometry(self, points, tick):
        active = self.ticks <= tick
        if not active.any():
            return np.empty((0, 3)), np.empty((0, 4), dtype=np.int32)
        cell = self.cell[active]
        # Relax the voxel staircase toward incident broken-bond midpoints.
        # Both lips share the same reference surface before they move apart.
        count = np.bincount(cell.ravel(), minlength=len(self.centers))
        shifts = np.zeros_like(self.centers)
        np.add.at(shifts, cell, self.midpoints[active, None] - self.centers[cell])
        rest_surface = self.centers + 0.65 * shifts / np.maximum(count[:, None], 1)
        connected = self.connection > tick
        displacement = (points - self.rest)[self.support.clip(min=0)]
        offsets = np.einsum('cij,cjk->cik', connected, displacement)
        offsets /= np.maximum(connected.sum(axis=2, keepdims=True), 1)
        vertices = (rest_surface[:, None] + offsets).reshape(-1, 3)
        # Share a surface vertex only between faces on the same local side.
        owner = np.argmax(connected, axis=2)
        faces = cell[:, None] * 8 + owner[cell[:, None], self.end_slots[active]]
        faces[:, 1] = faces[:, 1, ::-1]
        return vertices, faces.reshape(-1, 4).astype(np.int32)
