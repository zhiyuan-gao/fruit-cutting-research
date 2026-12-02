"""Locate the intact skin–pulp interface and check for a recent cut in local pulp."""

import numpy as np


class FleshEntry:
    def __init__(self, rest, skin, rest_depth, rind, edges):
        a, b = edges.T
        # A vertical skin/pulp bond brackets the original material interface.
        spans = (skin[a] != skin[b]) & np.all(
            rest[a][:, [0, 2]] == rest[b][:, [0, 2]], axis=1
        )
        self.spans = np.flatnonzero(spans)
        self.a, self.b = edges[spans].T
        self.fraction = (
            (rind - rest_depth[self.a]) / (rest_depth[self.b] - rest_depth[self.a])
        )[:, None]
        self.pulp = np.flatnonzero(~skin[a] & ~skin[b])
        self.pulp_pairs = edges[self.pulp]

    def measure(self, tip, positions, broken_at, tick, recent_ticks, *, opened=None):
        interface = positions[self.a] + self.fraction * (
            positions[self.b] - positions[self.a]
        )
        delta = interface - tip
        # Fit the small patch of intact interface immediately ahead of the edge.
        # Extrapolating it to the edge avoids treating the raised strip as intact fruit.
        ahead = (
            (broken_at[self.spans] == 0)
            & (abs(delta[:, 0]) < 0.0025)
            & (delta[:, 2] < -0.0003)
            & (delta[:, 2] > -0.0035)
        )
        plane = np.full(3, np.nan)
        depth = np.nan
        if ahead.sum() >= 6:
            design = np.c_[delta[ahead, 0], delta[ahead, 2], np.ones(ahead.sum())]
            candidate, _, rank, _ = np.linalg.lstsq(design, delta[ahead, 1], rcond=None)
            if rank == 3:
                plane = candidate
                depth = plane[2] / np.sqrt(1 + np.dot(plane[:2], plane[:2]))
        times = broken_at[self.pulp]
        recent = (times > max(0, tick - recent_ticks)) & (times <= tick)
        if opened is not None:
            recent &= ~opened[self.pulp].astype(bool)
        centers = positions[self.pulp_pairs[recent]].mean(axis=1)
        count = np.count_nonzero(np.linalg.norm(centers - tip, axis=1) <= 0.002)
        return float(depth), int(count), plane
