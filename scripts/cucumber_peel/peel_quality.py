"""Compare the original rind area that moved during a cut to the area actually released."""

from pathlib import Path
import json
import sys

import numpy as np

from material import canonical, dump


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
    with np.load(canonical(case) / "surface.npz") as surface:
        areas = np.bincount(surface["sample_owner"], weights=surface["sample_area_m2"], minlength=int(original_ids.max()) + 1)
        rind_area = areas[original_ids] * 1e4
    with np.load(case / "rollout.npz") as rollout:
        frames = rollout["particles"]
        pieces = rollout["sample_pieces"]
        indices = rollout["idx"]
        expires = rollout["break_tick"][rind_edges]
    with np.load(case / "controls.npz") as controls:
        times = controls["executed_trace"][indices, 0]
    config = json.loads((case / "config.json").read_text())
    floor = None
    floor_audit = dict(
        free_samples=0,
        supported_samples=0,
        work_surface_samples=0,
        floor_samples=0,
        first_support_time_s=None,
        largest_piece_touching_work_surface=0,
        maximum_penetration_mm=0.0,
        maximum_penetration_of_lifted_attached_tissue_mm=0.0,
        maximum_free_displacement_m=0.0,
        largest_component_with_particle_over_1m=0,
    )
    if config.get("detached_support"):
        from support import clearance, for_case

        with (
            np.load(for_case(case)) as grid,
            np.load(case / "initial.npz") as physics,
        ):
            floor = dict(grid)
            radius = float(physics["radius"])
        above_support = clearance(rest, floor, radius) > 0.005
    first = frames[0, skin]
    moved = np.zeros(len(skin), dtype=bool)
    peak_ratio = 0.0
    peak = {}
    first_large = None
    far_particles = np.zeros(len(rest), dtype=bool)
    final_sizes = np.bincount(pieces[-1])
    rind_counts = np.bincount(pieces[-1, skin], minlength=len(final_sizes))
    rind_counts[final_sizes.argmax()] = 0
    largest_free = pieces[-1] == rind_counts.argmax() if rind_counts.any() else np.zeros(len(rest), bool)
    centre_history = []
    for k, frame in enumerate(frames):
        if floor is not None:
            labels = pieces[k]
            sizes = np.bincount(labels)
            free = labels != sizes.argmax()
            if largest_free.any() and np.all(free[largest_free]):
                centre_history.append((times[k], frame[largest_free].mean(axis=0, dtype=np.float64)))
            lifted = ~free & above_support & (np.sum((frame - rest) ** 2, axis=1) > 0.006**2)
            if lifted.any():
                gap = clearance(frame[lifted], floor, radius)
                key = "maximum_penetration_of_lifted_attached_tissue_mm"
                floor_audit[key] = max(floor_audit[key], float(-1000 * gap.min()))
            free_points = frame[free]
            if len(free_points):
                travelled = np.linalg.norm(free_points - rest[free], axis=1)
                far = travelled > 1.0
                far_particles[free] |= far
                if far.any():
                    key = "largest_component_with_particle_over_1m"
                    floor_audit[key] = max(floor_audit[key], int(sizes[labels[free][far]].max()))
                floor_audit["maximum_free_displacement_m"] = max(
                    floor_audit["maximum_free_displacement_m"], float(travelled.max())
                )
                gap = clearance(free_points, floor, radius)
                floor_audit["free_samples"] += len(gap)
                touching = np.abs(gap) <= 0.0005
                floor_audit["supported_samples"] += int(touching.sum())
                if np.any(touching):
                    if floor_audit["first_support_time_s"] is None:
                        floor_audit["first_support_time_s"] = float(times[k])
                    raised = free_points[:, 1] - gap - radius > floor["floor_y_m"] + 0.1
                    on_top = raised & touching
                    floor_audit["work_surface_samples"] += int(on_top.sum())
                    floor_audit["floor_samples"] += int((touching & ~raised).sum())
                    if on_top.any():
                        floor_audit["largest_piece_touching_work_surface"] = max(
                            floor_audit["largest_piece_touching_work_surface"],
                            int(sizes[labels[free][on_top]].max()),
                        )
                floor_audit["maximum_penetration_mm"] = max(
                    floor_audit["maximum_penetration_mm"], float(-1000 * gap.min())
                )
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
    floor_audit["free_particles_over_1m_from_rest"] = int(far_particles.sum())
    floor_audit["largest_naturally_detached_rind_piece"] = None
    if centre_history:
        t, xyz = zip(*centre_history)
        xyz = np.asarray(xyz)
        speeds = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(t)
        floor_audit["largest_naturally_detached_rind_piece"] = dict(
            particles=int(largest_free.sum()),
            rind_particles=int(rind_counts.max()),
            first_free_frame_s=float(t[0]),
            furthest_centre_displacement_after_release_m=float(np.linalg.norm(xyz - xyz[0], axis=1).max()),
            peak_sampled_centre_speed_m_s=float(speeds.max()) if len(speeds) else None,
        )
    total = float(rind_area[moved].sum())
    natural = float(rind_area[moved & free].sum())
    after_cleanup = natural + float(rind_area[moved & magic].sum())
    dump(
        case / "peel-quality.json",
        dict(
            measurement="Original exterior area attributed to rind particles displaced more than 4 mm from the start in any saved material frame. Displacement includes reversible bending.",
            frame_count=len(frames),
            detached_support=floor_audit if floor is not None else None,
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
