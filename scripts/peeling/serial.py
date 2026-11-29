"""Prescribe two shallow strokes on neighbouring lanes with clearance between them."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def join_strokes(first, second, dt, speed):
    a, qa, aa, pa, wa = first
    b, qb, ab, pb, wb = second
    # Retract is already part of the first stroke. Return above the surface, then descend.
    clear = max(a[-1, 1], b[0, 1]) + 0.004
    via = np.stack(
        [a[-1], [a[-1, 0], clear, a[-1, 2]], [b[0, 0], clear, b[0, 2]], b[0]]
    )
    spans = np.ceil(np.linalg.norm(np.diff(via, axis=0), axis=1) / (speed * dt)).astype(
        int
    )
    transfer = np.concatenate(
        [np.linspace(p, q, n + 1)[1:] for p, q, n in zip(via, via[1:], spans)]
    )
    m = len(transfer)
    turning = Slerp([0.0, 1.0], Rotation.from_quat([qa[-1], qb[0]]))(
        np.linspace(0, 1, m + 1)[1:]
    ).as_quat()
    origins = np.concatenate([a, transfer, b[1:]])
    quat = np.concatenate([qa, turning, qb[1:]])
    transit = np.zeros((m, 4))
    transit[:, 0] = origins[len(aa) : len(aa) + m, 2]
    transit[:, 2] = 1.0
    actions = np.concatenate([aa, transit, ab])
    starts = np.array([0, len(aa) + m])
    stages = np.array([pa, starts[1] + np.array(pb)])
    frames = np.unique(
        np.r_[
            *[
                np.r_[
                    np.linspace(s, t, 42, dtype=int),
                    np.linspace(t, u, 13, dtype=int),
                    np.linspace(u, v, 5, dtype=int),
                ]
                for s, (t, u, v) in zip(starts, stages)
            ],
            np.linspace(pa[-1], starts[1], 15, dtype=int),
        ]
    )
    return origins, quat, actions, stages, starts, frames, np.stack([wa, wb])
