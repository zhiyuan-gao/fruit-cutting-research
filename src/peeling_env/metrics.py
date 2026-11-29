"""Material-based episode scores, evaluated on a target band defined at reset."""

import numpy as np


def score_material(rest, skin, labels, spacing, lane=0.0):
    """Evaluate the same predeclared 28 x 6 mm band on undeformed material."""
    sizes = np.bincount(labels)
    body = sizes.argmax()
    detached = labels != body
    target = (abs(rest[:, 0] - lane) <= 0.003) & (abs(rest[:, 2]) <= 0.014)
    skin_target = target & skin
    n_target = np.count_nonzero(skin_target)
    if n_target == 0:
        raise ValueError("Target band contains no skin samples")
    removed = np.count_nonzero(skin_target & detached)
    pulp = np.count_nonzero(~skin & detached)
    column = np.rint(rest[:, (0, 2)] / spacing).astype(np.int32)
    target_columns, index = np.unique(column[skin_target], axis=0, return_inverse=True)
    n_clear = len(target_columns) - len(np.unique(index[~detached[skin_target]]))
    occupied_columns = len(np.unique(column[target], axis=0))
    strips = np.unique(labels[detached & skin_target])
    length = max(
        (np.ptp(rest[labels == tag, 2]) + spacing for tag in strips), default=0
    )
    return dict(
        target_skin_removed_fraction=float(removed / n_target),
        target_columns_cleared_fraction=float(n_clear / len(target_columns)),
        initial_target_skin_column_coverage=float(
            len(target_columns) / occupied_columns
        ),
        detached_pulp_mm3=float(pulp * (1000 * spacing) ** 3),
        detached_pulp_fraction=float(pulp / max(1, np.count_nonzero(detached))),
        target_skin_volume_mm3=float(n_target * (1000 * spacing) ** 3),
        longest_strip_mm=float(length * 1000),
    )


def terminal_reward(scores):
    """Net volume of target peel removed, normalized by initial target peel volume."""
    return (
        scores["target_skin_removed_fraction"]
        - scores["detached_pulp_mm3"] / scores["target_skin_volume_mm3"]
    )
