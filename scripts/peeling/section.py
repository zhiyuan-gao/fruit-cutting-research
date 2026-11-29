"""Solid longitudinal cross section of the registered blade at its central station."""

import numpy as np
from scipy.spatial import ConvexHull


def bevel_section(vertices, faces, visible_length=0.009):
    hits = []
    for triangle in vertices[faces]:
        for a, b in zip(triangle, np.roll(triangle, 1, axis=0)):
            if (a[0] < 0) != (b[0] < 0):
                hits.append((a + (b - a) * a[0] / (a[0] - b[0]))[1:])
    hits = np.unique(np.round(hits, 10), axis=0)
    # Use low edge profiles only. Find the actual intersection of the solid
    # with the end of the displayed bevel before triangulating its convex cap.
    top = []
    for tri in vertices[faces]:
        segment = []
        for a, b in zip(tri, np.roll(tri, 1, axis=0)):
            if (a[0] < 0) != (b[0] < 0):
                segment.append(a + (b - a) * a[0] / (a[0] - b[0]))
        if len(segment) == 2:
            a, b = segment
            if (a[2] < visible_length) != (b[2] < visible_length):
                top.append((a + (b - a) * (visible_length - a[2]) / (b[2] - a[2]))[1:])
    points = np.concatenate([hits[hits[:, 1] < visible_length], top])
    hull = points[ConvexHull(points).vertices]
    v = np.column_stack([np.zeros(len(hull)), hull])
    f = np.array([[0, k, k + 1] for k in range(1, len(v) - 1)])
    return v, f
