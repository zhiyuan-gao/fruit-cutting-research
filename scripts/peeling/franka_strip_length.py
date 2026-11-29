"""Measure the longest continuous rind on a detached skin-and-pulp piece."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def upper_skin_span(rest, skin, intact, edges, broken, spacing):
    # Each cut vertical bond marks one column of a partial cut. Select material
    # above its lowest cut, then measure the largest still-connected rind there.
    a, b = edges.T
    vertical = (broken > 0) & (rest[a, 0] == rest[b, 0]) & (rest[a, 2] == rest[b, 2])
    if not vertical.any():
        return None
    pairs = edges[vertical]
    upper = pairs[np.arange(len(pairs)), np.argmax(rest[pairs, 1], axis=1)]
    columns, column = np.unique(rest[:, [0, 2]], axis=0, return_inverse=True)
    bottom = np.full(len(columns), np.inf)
    np.minimum.at(bottom, column[upper], rest[upper, 1])
    slab = rest[:, 1] >= bottom[column]
    ids = np.flatnonzero(skin & slab)
    if not len(ids):
        return None
    _, group = connected_components(intact[ids][:, ids], directed=False)
    largest = ids[group == np.argmax(np.bincount(group))]
    return dict(
        skin_span_mm=float(1000 * (spacing + np.ptp(rest[largest, 2]))),
        connected_skin_points=len(largest),
        surviving_edges_across_candidate_surface=int(
            np.sum((broken == 0) & (slab[a] != slab[b]))
        ),
        description="Diagnostic extent of rind above the cut columns. This estimate does not imply detachment.",
    )


def measure(folder):
    with np.load(folder / "stroke.npz") as data:
        rest, skin, labels = (data[k] for k in ("rest", "skin", "component_ids"))
        all_edges, broken = data["edges"], data["break_tick"]
        edges = all_edges[broken == 0]
        intact = coo_matrix(
            (np.ones(len(edges), dtype=bool), edges.T), shape=(len(rest), len(rest))
        ).tocsr()
        _, reconstructed = connected_components(intact, directed=False)
        np.testing.assert_array_equal(labels, reconstructed)
        body = np.bincount(labels).argmax()
        spacing = float(np.median(np.diff(np.unique(rest[:, 2]))))
        best = dict(component_id=None, length_mm=0.0)
        for label in np.unique(labels):
            if label == body:
                continue
            part = labels == label
            flesh_count = int(np.sum(part & ~skin))
            peel_ids = np.flatnonzero(part & skin)
            if not len(peel_ids) or not flesh_count:
                continue
            n, groups = connected_components(
                intact[peel_ids][:, peel_ids], directed=False
            )
            for group in range(n):
                ids = peel_ids[groups == group]
                z = rest[ids, 2]
                length = float((np.ptp(z) + spacing) * 1000)
                if length <= best["length_mm"]:
                    continue
                rest_xz = rest[:, [0, 2]]
                part_xz = rest_xz[part]
                margin = np.minimum(
                    part_xz.min(axis=0) - rest_xz.min(axis=0),
                    rest_xz.max(axis=0) - part_xz.max(axis=0),
                )
                boundary = part[all_edges[:, 0]] != part[all_edges[:, 1]]
                times = broken[boundary]
                if not times.size or not times.all():
                    raise ValueError(
                        "The piece lacks a fully cut interface with the material"
                    )
                best = dict(
                    component_id=int(label),
                    length_mm=length,
                    skin_z_min_mm=float(z.min() * 1000),
                    skin_z_max_mm=float(z.max() * 1000),
                    connected_skin_points=len(ids),
                    total_skin_points=len(peel_ids),
                    flesh_points=flesh_count,
                    transverse_crop_margin_mm=float(1000 * margin[0]),
                    axial_crop_margin_mm=float(1000 * margin[1]),
                    spacing_mm=spacing * 1000,
                    final_piece_isolated_s=float(times.max() * data["dt"]),
                    component_axial_span_mm=float(
                        (np.ptp(rest[part, 2]) + spacing) * 1000
                    ),
                )
        trace = data["trace"]
        min_j = float(np.min(trace[:, -2]))
        final_force = float(np.linalg.norm(trace[-1, 13:16]))
        peak_force = float(np.max(np.linalg.norm(trace[:, 13:16], axis=1)))
        root = skin & (labels == body)
        best["body_skin_points"] = int(root.sum())
        flap = upper_skin_span(rest, skin, intact, all_edges, broken, spacing)
        points = data["particles"][-1]
        body_edges = edges[labels[edges[:, 0]] == body]
        a, b = body_edges.T
        rest_lengths = np.linalg.norm(rest[a] - rest[b], axis=1)
        final_lengths = np.linalg.norm(points[a] - points[b], axis=1)
        stretched = final_lengths > 10 * rest_lengths
        audit = dict(
            diagnostic_stretch_ratio=10,
            count=int(stretched.sum()),
            initial_lengths_mm=(1000 * rest_lengths[stretched]).tolist(),
            final_lengths_mm=(1000 * final_lengths[stretched]).tolist(),
            point_ids=body_edges[stretched].tolist(),
        )
    meta = json.loads((folder / "result.json").read_text())
    return dict(
        longest=best,
        partial_cut_surface=flap,
        completed=meta["stop"] == "finished",
        stop=meta["stop"],
        min_J=min_j,
        last_force_N=final_force,
        peak_force_N=peak_force,
        stretched_intact_body_pairs=audit,
        measurement="Rest-frame axial span of the longest intact skin network on one detached piece containing flesh, including one particle spacing.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = measure(args.folder)
    (args.folder / "strip-length.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
