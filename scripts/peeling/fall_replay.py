"""Continue the diagnosed cucumber stroke through the first surface hit on descent."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import warp as wp

from peeling_env.fruit import ROOT, stroke_depth
from peeling_env.physics import SingleStroke
from report import labels


@wp.kernel
def fixed_shell_hits(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    radius: float,
    hits: wp.array(dtype=int),
):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, points[i], radius)
    if q.result:
        wp.atomic_add(hits, 0, 1)


def run(folder, lane_mm):
    folder.mkdir(parents=True, exist_ok=True)
    # The split-timing diagnostic sent zero height and angle corrections.
    s = SingleStroke(
        "cucumber", lane_mm, stroke_depth("cucumber", "shallow"), 7.0, dwell_s=1.0
    )
    with np.load(ROOT / "outputs/peeling/held-20mm.npz") as held:
        vertices, faces = held["vertices"], held["faces"]
    plane = float(vertices[:, 1].min())
    device = s.model.device
    mesh = wp.Mesh(
        wp.array(vertices, dtype=wp.vec3, device=device),
        wp.array(faces.ravel(), dtype=int, device=device),
    )
    hit_count = wp.zeros(1, dtype=int, device=device)
    frames, positions, origins, rotations = [], [], [], []
    ids, split, weights, reference_y = None, None, None, None
    passed_peak = False
    highest = -np.inf
    below_clear = False
    early_shell_hit = False
    end_reason = None
    stride = round(0.001 / s.dt)
    tick = 0
    low_j = 1.0
    last_status = -1
    try:
        while True:
            start = s.tick
            if tick:
                s.advance(tick)
                low_j = min(low_j, float(s.model.log.min_j[start:tick].numpy().min()))
            xyz = s.model.p.x.numpy()
            if low_j <= 0 or not np.isfinite(xyz).all():
                raise RuntimeError(
                    f"Invalid material state at {tick}: minimum J={low_j}"
                )
            frames.append(tick)
            positions.append(xyz)
            origins.append(s.origins[tick])
            rotations.append(s.quats[tick])
            if ids is None and tick >= s.phases[0]:
                broken = s.broken.numpy()
                edges = s.graph.edges
                lab = labels(dict(edges=edges, break_step=broken, skin=s.skin), tick)
                order = np.argsort(-np.bincount(lab))
                if len(order) < 2:
                    raise RuntimeError("No peel strip detached")
                ids = lab == order[1]
                weights = np.where(
                    s.skin[ids],
                    s.material["Peel"]["density_kg_m3"],
                    s.material["Pulp"]["density_kg_m3"],
                )
                reference_y = np.average(s.rest[ids, 1], weights=weights)
                cut = broken[ids[edges[:, 0]] != ids[edges[:, 1]]]
                assert np.all(cut > 0)
                split = int(cut.max())
            if ids is not None:
                strip = xyz[ids]
                y = np.average(strip[:, 1].astype(float), weights=weights)
                highest = max(highest, y)
                passed_peak |= highest - y > 0.0005
                bottom = strip[:, 1].min() - 0.5 * s.spacing
                hit_count.zero_()
                wp.launch(
                    fixed_shell_hits,
                    len(strip),
                    [
                        mesh.id,
                        wp.array(strip, dtype=wp.vec3, device=device),
                        0.5 * s.spacing,
                        hit_count,
                    ],
                    device=device,
                )
                shell = bool(hit_count.numpy()[0])
                # Test the actual dynamic fruit patch separately from the held exterior.
                body_bounds = xyz[~ids]
                near = np.all(
                    strip.min(0) <= body_bounds.max(0) + s.spacing
                ) and np.all(strip.max(0) >= body_bounds.min(0) - s.spacing)
                fruit_gap = (
                    cKDTree(body_bounds).query(strip)[0].min() if near else np.inf
                )
                knife_hit = np.any(s.model.p.last_reaction.numpy()[ids] != 0)
                if not shell and fruit_gap > s.spacing and not knife_hit:
                    below_clear = True
                if below_clear and not passed_peak and shell:
                    early_shell_hit = True
                if passed_peak and below_clear:
                    if shell:
                        end_reason = "held fruit"
                    elif fruit_gap <= s.spacing:
                        end_reason = "simulated fruit"
                    elif knife_hit:
                        end_reason = "knife"
                    elif bottom <= plane:
                        end_reason = "table"
                if tick >= s.phases[1]:
                    stride = round(
                        (
                            0.00005
                            if passed_peak and (bottom - plane < 0.009 or near or shell)
                            else 0.002
                        )
                        / s.dt
                    )
            if tick // 50_000 != last_status or end_reason:
                last_status = tick // 50_000
                print(
                    f"t={tick * s.dt:.4f} s, minimum J={low_j:.4f}",
                    (
                        f"strip={ids.sum()}, relative height={(y - reference_y) * 1000:.2f} mm, max={(highest - reference_y) * 1000:.2f} mm"
                        if ids is not None
                        else ""
                    ),
                    end_reason or "",
                    flush=True,
                )
            if end_reason or tick >= s.phases[-1]:
                break
            tick = min(tick + stride, int(s.phases[-1]))
        if not end_reason or early_shell_hit:
            raise RuntimeError(
                f"Unresolved landing or earlier exterior contact: {end_reason}, {early_shell_hit}"
            )
        xyz = np.stack(positions)
        frames = np.asarray(frames)
        center = np.average(xyz[:, ids].astype(float), axis=1, weights=weights)
        h = center[:, 1] - reference_y
        peak = int(h.argmax())
        info = dict(
            fruit="cucumber",
            lane_mm=lane_mm,
            height_offset_mm=0,
            pitch_offset_deg=0,
            friction=s.blade_friction,
            damping_ratio=s.blade_damping_ratio,
            dt_s=s.dt,
            reference_y_m=reference_y,
            plane_y_m=plane,
            min_J=low_j,
            strip_points=int(ids.sum()),
            peel_points=int(s.skin[ids].sum()),
            split_ms=1000 * split * s.dt,
            peak_ms=1000 * frames[peak] * s.dt,
            peak_height_cm=100 * h[peak],
            landing_ms=1000 * frames[-1] * s.dt,
            prior_sample_ms=1000 * frames[-2] * s.dt,
            landing=end_reason,
            landing_center_m=center[-1].tolist(),
            early_shell_hit=early_shell_hit,
        )
        verts, faces, _ = s.tool_mesh
        # Keep only the patch surface for the video; all particles were integrated.
        exterior = s.skin | ids
        np.savez(
            folder / "motion.npz",
            x=xyz[:, exterior],
            skin=s.skin[exterior],
            strip=ids[exterior],
            center=center,
            height_m=h,
            frames=frames,
            dt=s.dt,
            origins=origins,
            rot=rotations,
            verts=verts,
            faces=faces,
            spacing=s.spacing,
            phases=s.phases,
            lane=s.lane,
        )
        (folder / "result.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info, indent=2), flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--lane-mm", type=float, default=0.1501145599256004)
    a = p.parse_args()
    run(a.folder, a.lane_mm)
