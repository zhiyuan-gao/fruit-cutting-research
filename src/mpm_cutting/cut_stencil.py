"""Split each reference-grid node by the intact material bonds in its own support."""
import numpy as np
from numba import njit


@njit(cache=True)
def _repartition(nodes, offsets, entries, neighbors, bond_ids, intact, slots,
                 raw_anchor, anchor, near_crack, next_slot):
    local = np.full(slots.shape[0], -1, np.int32)
    for node in nodes:
        support = entries[offsets[node]:offsets[node + 1]]
        count = len(support)
        if count < 2:
            continue
        parents = np.arange(count, dtype=np.int32)
        for k, entry in enumerate(support):
            local[entry // 27] = k
        for k, entry in enumerate(support):
            particle = entry // 27
            for j in range(neighbors.shape[1]):
                other = neighbors[particle, j]
                if other < 0:
                    break
                h = local[other]
                if h < 0 or h >= k or not intact[bond_ids[particle, j]]:
                    continue
                a, b = k, h
                while parents[a] != a:
                    a = parents[a]
                while parents[b] != b:
                    b = parents[b]
                parents[a] = b
        owners = np.full(count, -1, np.int32)
        assigned = np.full(count, -1, np.int32)
        nowners = 0
        for k, entry in enumerate(support):
            root = k
            while parents[root] != root:
                root = parents[root]
            if assigned[root] < 0:
                old = slots[entry // 27, entry % 27]
                slot = old
                if old in owners[:nowners]:
                    if next_slot >= len(anchor):
                        raise ValueError("Exceeded the allocated private grid nodes")
                    slot = next_slot
                    next_slot += 1
                    anchor[slot] = raw_anchor[node]
                owners[nowners] = old
                nowners += 1
                assigned[root] = slot
            slots[entry // 27, entry % 27] = assigned[root]
        for entry in support:
            p = entry // 27
            if nowners > 1:
                near_crack[p] = 1
            local[p] = -1
    return next_slot


class CutStencil:
    def __init__(self, indices, anchors, regular_count, edges):
        self.raw = indices
        self.raw_anchor = anchors
        self.slots = indices.copy()
        self.anchor = anchors.copy()
        self.near = np.zeros(len(indices), np.int32)
        self.next_slot = regular_count
        self.edges = edges
        flat = indices.ravel()
        self.entries = np.argsort(flat, kind="stable").astype(np.int32)
        self.offsets = np.r_[0, np.cumsum(np.bincount(flat, minlength=regular_count))]
        degree = np.bincount(edges.ravel(), minlength=len(indices))
        shape = (len(indices), int(degree.max()))
        self.neighbors = np.full(shape, -1, np.int32)
        self.bonds = np.empty(shape, np.int32)
        ends = np.concatenate((edges, edges[:, ::-1]))
        order = np.argsort(ends[:, 0], kind="stable")
        particle, neighbor = ends[order].T
        col = np.arange(len(order)) - np.repeat(np.cumsum(degree) - degree, degree)
        self.neighbors[particle, col] = neighbor
        self.bonds[particle, col] = order % len(edges)

    def update(self, intact, changed=None):
        nodes = (np.flatnonzero(np.diff(self.offsets)) if changed is None else
                 np.unique(self.raw[self.edges[changed]].ravel()))
        self.next_slot = _repartition(nodes, self.offsets, self.entries, self.neighbors,
                                     self.bonds, intact, self.slots, self.raw_anchor,
                                     self.anchor, self.near, self.next_slot)
