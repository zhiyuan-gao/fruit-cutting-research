"""Conservatively exclude sharp-edge intersections using the full substep traces."""

import argparse
from pathlib import Path
import json
import numpy as np


def separated(tri, segments):
    # A separating projection suffices, even for a degenerate triangle or segment.
    edges = tri[[1, 2, 0]] - tri
    normal = np.cross(edges[0], edges[1])
    axis = np.concatenate(
        [
            np.eye(3),
            normal[None, :],
            np.cross(normal, edges),
            np.cross(segments[1] - segments[0], edges),
        ]
    )
    norms = np.linalg.norm(axis, axis=1)
    axis = axis[norms > 1e-24] / norms[norms > 1e-24, None]
    u = tri @ axis.T
    v = segments @ axis.T
    return np.any((u.min(0) > v.max(0) + 1e-9) | (v.min(0) > u.max(0) + 1e-9))


def audit(folder):
    d = np.load(folder / "pair-probe.npz")
    raw = np.load(folder / "stroke.npz")
    e = d["edge"]
    feed = d["feed"]
    dt = float(d["dt"])
    before = d["before"]
    after = d["after"]
    assert len(feed) == round(raw["trace"][-1, 0] / dt)
    assert np.max(abs(e[:, 1])) < 1e-12 and np.all(np.diff(e[:, 0]) > 0)
    X = e[:, 0]
    Z = e[:, 2]
    tol = 1e-9
    # Table bounds the blade's z coordinate for any interval of registered edge segments.
    low = np.full((len(e), len(e)), np.inf)
    high = -low
    for i in range(len(e)):
        low[i, i:] = np.minimum.accumulate(Z[i:])
        high[i, i:] = np.maximum.accumulate(Z[i:])
    out = []
    for j, pair in enumerate(d["pairs"]):
        p = np.concatenate(
            [before[:, 2 * j : 2 * j + 2], after[:, 2 * j : 2 * j + 2]], axis=1
        ).astype(float)
        lower, upper = p.min(axis=1), p.max(axis=1)
        lo = np.maximum(0, np.searchsorted(X, lower[:, 0] - tol, side="left") - 1)
        hi = np.minimum(len(X) - 1, np.searchsorted(X, upper[:, 0] + tol, side="right"))
        xy = (
            (lo < hi)
            & (upper[:, 0] >= X[0] - tol)
            & (lower[:, 0] <= X[-1] + tol)
            & (upper[:, 1] >= -tol)
            & (lower[:, 1] <= tol)
        )
        zlo = low[lo, hi]
        zhi = high[lo, hi]
        possible = xy & (upper[:, 2] >= zlo - tol) & (lower[:, 2] <= zhi + tol)
        unresolved = []
        for k in np.flatnonzero(possible):
            triangles = (p[k, [0, 1, 2]], p[k, [2, 1, 3]])
            if any(
                not separated(tri, e[t : t + 2])
                for t in range(lo[k], hi[k])
                for tri in triangles
            ):
                unresolved.append(k)
        ids = raw["edges"]
        ke = np.flatnonzero(((ids == pair).all(1) | (ids == pair[::-1]).all(1))).item()
        unresolved = np.asarray(unresolved, dtype=int)
        out.append(
            dict(
                points=pair.tolist(),
                recorded_break_tick=int(raw["break_tick"][ke]),
                final_length_mm=float(np.linalg.norm(p[-1, 2] - p[-1, 3]) * 1000),
                total_steps=len(p),
                forward_steps=int((feed < 0).sum()),
                box_candidates=int(possible.sum()),
                unexcluded_forward_steps=int((feed[unresolved] < 0).sum()),
                unexcluded_other_steps=int((feed[unresolved] >= 0).sum()),
                first_unexcluded_s=float(unresolved[0] * dt)
                if len(unresolved)
                else None,
            )
        )
    result = {
        "method": "Independent separating-axis tests of the logged advected bond triangles against the actual sharp edge, in blade coordinates. A positive separating gap greater than 1 nm excludes contact. An unexcluded candidate alone does not establish a cut.",
        "pairs": out,
    }
    (folder / "pair-audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
