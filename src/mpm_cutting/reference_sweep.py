"""Projected new cut area on the undeformed coupon for one vertical knife path."""

import numpy as np


class ReferenceSweep:
    """Keep the deepest edge in each X strip. Assign new projected XZ area once."""

    def __init__(self, rest, h, edge):
        xs, zs = np.unique(rest[:, 0]), np.unique(rest[:, 2])
        if xs[0] < edge[0, 0] or xs[-1] > edge[-1, 0]:
            raise ValueError("Knife edge does not cover the coupon")
        self.edge_z = np.interp(xs, edge[:, 0], edge[:, 2])
        edge_y = np.interp(xs, edge[:, 0], edge[:, 1])
        self.h = h
        self.bottom = zs[None, :] - h / 2
        self.top = zs[None, :] + h / 2
        self.deepest = np.full(len(xs), self.top.max())
        self.area = np.zeros(len(rest))
        # Split a patch between the two neighboring material samples across the
        # knife plane. Weights sum to one, including for a cut on a cell boundary.
        left = np.empty((len(xs), len(zs)), dtype=int)
        right = np.empty_like(left)
        for i, x in enumerate(xs):
            for k, z in enumerate(zs):
                ids = np.flatnonzero((rest[:, 0] == x) & (rest[:, 2] == z))
                ids = ids[np.argsort(rest[ids, 1])]
                j = np.searchsorted(rest[ids, 1], edge_y[i])
                if not 0 < j < len(ids):
                    raise ValueError(
                        "Expected an interior cut between material samples"
                    )
                left[i, k], right[i, k] = ids[j - 1], ids[j]
        self.left, self.right = left, right
        self.right_weight = (edge_y[:, None] - rest[left, 1]) / (
            rest[right, 1] - rest[left, 1]
        )

    def particle_strips(self):
        """Width and cell-top minus local edge height for an online reference-area budget."""
        strips = np.zeros((len(self.area), 2))
        strips[self.left, 0] = self.h * (1 - self.right_weight)
        strips[self.right, 0] = self.h * self.right_weight
        top_relative = self.top - self.edge_z[:, None]
        strips[self.left, 1] = top_relative
        strips[self.right, 1] = top_relative
        return strips

    def advance(self, height):
        tip = self.edge_z + height
        new_depth = np.minimum(self.deepest, tip)
        strip = (
            np.maximum(
                0,
                np.minimum(self.top, self.deepest[:, None])
                - np.maximum(self.bottom, new_depth[:, None]),
            )
            * self.h
        )
        np.add.at(self.area, self.left, strip * (1 - self.right_weight))
        np.add.at(self.area, self.right, strip * self.right_weight)
        self.deepest = new_depth
        return strip.sum()
