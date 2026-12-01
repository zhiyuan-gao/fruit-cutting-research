"""Compare the original rind area that moved during a cut to the area actually released."""

from pathlib import Path
import json
import sys

import numpy as np

from material import BASE, dump


def measure(case):
    with np.load(case / "stroke.npz") as stroke, np.load(case / "lineage.npz") as lineage:
        skin = np.flatnonzero(stroke["skin"])
        original_ids = lineage["pids"][skin]
        all_edges = stroke["edges"]
        rind_edges = np.flatnonzero(stroke["skin"][all_edges].all(axis=1))
        pairs = all_edges[rind_edges]
        pair_ids = lineage["pids"][pairs]
        rest = stroke["rest"]
        rest_lengths = np.linalg.norm(rest[pairs[:, 0]] - rest[pairs[:, 1]], axis=1)
    with np.load(BASE / "surface.npz") as surface:
        areas = np.bincount(surface["sample_owner"], weights=surface["sample_area_m2"])
        rind_area = areas[original_ids] * 1e4
    with np.load(case / "rollout.npz") as rollout:
        frames = rollout["particles"]
        indices = rollout["idx"]
        expires = rollout["break_tick"][rind_edges]
    with np.load(case / "controls.npz") as controls:
        times = controls["executed_trace"][indices, 0]
    config = json.loads((case / "config.json").read_text())
    first = frames[0, skin]
    moved = np.zeros(len(skin), dtype=bool)
    peak_ratio = 0.0
    peak = {}
    first_large = None
    for k, frame in enumerate(frames):
        delta = frame[skin] - first
        moved |= np.einsum("ij,ij->i", delta, delta) > 0.004**2
        tick = indices[k] * config["substeps_per_interval"]
        intact = (expires == 0) | (expires > tick)
        separation = np.linalg.norm(frame[pairs[:, 0]] - frame[pairs[:, 1]], axis=1)
        ratio = np.where(intact, separation / rest_lengths, 0.0)
        edge = int(np.argmax(ratio))
        if ratio[edge] > 5.0 and first_large is None:
            first_large = float(times[k])
        if ratio[edge] > peak_ratio:
            peak_ratio = float(ratio[edge])
            peak = dict(
                max_length_ratio=peak_ratio,
                time_s=float(times[k]),
                length_mm=float(separation[edge] * 1000),
                rest_mm=float(rest_lengths[edge] * 1000),
                original_particle_ids=pair_ids[edge].tolist(),
            )
    with np.load(case / "cleanup.npz") as cleanup:
        free = np.isin(original_ids, cleanup["free_particle_ids"])
        magic = np.isin(original_ids, cleanup["magic_particle_ids"])
        np.testing.assert_array_equal(free | magic, ~cleanup["keep"][skin])
    total = float(rind_area[moved].sum())
    natural = float(rind_area[moved & free].sum())
    after_cleanup = natural + float(rind_area[moved & magic].sum())
    dump(
        case / "peel-quality.json",
        dict(
            measurement="Original exterior area attributed to rind particles displaced more than 4 mm from the start in any saved material frame. Displacement includes reversible bending.",
            frame_count=len(frames),
            threshold_mm=4.0,
            moved_rind_cm2=total,
            intact_skin_neighbor_audit=dict(first_time_over_5x_spacing_s=first_large, **peak),
            moved_rind_naturally_detached_cm2=natural,
            moved_rind_removed_including_cleanup_cm2=after_cleanup,
            fraction_of_moved_rind_naturally_detached=natural / total if total else None,
            fraction_of_moved_rind_removed_including_cleanup=after_cleanup / total
            if total
            else None,
        ),
    )
    return peak


if __name__ == "__main__":
    peak = measure(Path(sys.argv[1]))
    if "--check-entry" in sys.argv and peak["max_length_ratio"] > 5.0:
        raise ValueError(f"Inspect intact rind connection before publishing this stroke: {peak}")
