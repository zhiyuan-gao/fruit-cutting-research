"""Check the unsimulated, held portion of the full fruit against a serial local stroke."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from trial import ROOT, patch, trajectory, knife_geometry
from peeling_env.fruit import DEFAULT_FEED_M_S
from serial import join_strokes
from knife_station import register
from whole_path import exterior


def outside_mesh(fruit, half_x, front_z, back_z, bottom):
    planes = [
        (0, -half_x, 1),
        (0, half_x, -1),
        (2, front_z, 1),
        (2, back_z, -1),
        (1, bottom, 1),
    ]
    tri = fruit.triangles
    inside = np.stack(
        [sign * (tri[:, :, axis] - level) >= 0 for axis, level, sign in planes]
    )
    outside = np.any(np.all(~inside, axis=2), axis=0)
    interior = np.all(inside, axis=(0, 2))
    triangles = []
    for face in tri[~(outside | interior)]:
        remaining = list(face)
        for axis, level, sign in planes:
            keep = []
            discard = []
            for a, b in zip(remaining, remaining[1:] + remaining[:1]):
                d0, d1 = sign * (a[axis] - level), sign * (b[axis] - level)
                (keep if d0 >= 0 else discard).append(a)
                if (d0 >= 0) != (d1 >= 0):
                    p = a + (b - a) * d0 / (d0 - d1)
                    keep.append(p)
                    discard.append(p)
            for k in range(1, len(discard) - 1):
                triangles.append([discard[0], discard[k], discard[k + 1]])
            remaining = keep
            if not remaining:
                break
    faces = np.concatenate([tri[outside], np.asarray(triangles)])
    return trimesh.Trimesh(
        faces.reshape(-1, 3), np.arange(faces.size // 3).reshape(-1, 3), process=True
    )


def clearance_check(manager, tool, origins, quat, frames):
    clearance = []
    contact_points = []
    for frame in frames:
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_quat(quat[frame]).as_matrix()
        tf[:3, 3] = origins[frame]
        collision, contacts = manager.in_collision_single(tool, tf, return_data=True)
        clearance.append(
            0.0 if collision else float(manager.min_distance_single(tool, tf))
        )
        if collision:
            p = contacts[0].point
            contact_points.append(
                dict(step=int(frame), example_position_solver_mm=(1000 * p).tolist())
            )
    # Upper bound on vertex travel between samples from the prescribed poses,
    # using the farthest tool vertex and summing individual substep travel.
    angular = (
        Rotation.from_quat(quat[1:]) * Rotation.from_quat(quat[:-1]).inv()
    ).magnitude()
    travel = np.r_[
        0.0,
        np.cumsum(
            np.linalg.norm(np.diff(origins, axis=0), axis=1)
            + angular * np.linalg.norm(tool.vertices, axis=1).max()
        ),
    ]
    lower = np.minimum(clearance[:-1], clearance[1:]) - np.diff(travel[frames]) * 0.5
    return dict(
        sampled_poses=len(frames),
        full_tool_intersections=len(contact_points),
        min_clearance_mm=float(min(clearance) * 1000),
        continuous_lower_bound_mm=float(lower.min() * 1000),
        contact_bounds_solver_mm=(
            np.array([c["example_position_solver_mm"] for c in contact_points])
            .min(0)
            .tolist(),
            np.array([c["example_position_solver_mm"] for c in contact_points])
            .max(0)
            .tolist(),
        )
        if contact_points
        else None,
        contacts=contact_points[:6],
    )


def run(out, pitch, half_length):
    spacing = 0.00062
    dt = 0.000002
    xyz, _, _, _, grid = patch(spacing, 0.0115, half_length)
    first = trajectory(grid, 0.0015, dt, DEFAULT_FEED_M_S, pitch)
    second = trajectory(grid, 0.0015, dt, DEFAULT_FEED_M_S, pitch, lane=0.009)
    origins, quat, _, phases, starts, _, _ = join_strokes(
        first, second, dt, DEFAULT_FEED_M_S
    )
    held = outside_mesh(
        exterior(),
        grid[0][-1] + spacing * 0.5,
        grid[1][0] - spacing * 0.5,
        grid[1][-1] + spacing * 0.5,
        xyz[:, 1].min() - spacing * 0.5,
    )
    (v, f, _), _ = register(knife_geometry(ROOT), -0.060)
    tool = trimesh.Trimesh(v, f, process=False)
    manager = trimesh.collision.CollisionManager()
    manager.add_object("HeldFruit", held)
    stop = int(phases[-1, -1])
    frames = np.unique(
        np.r_[np.linspace(0, stop, 701, dtype=int), starts, phases.flatten()]
    )
    metrics = clearance_check(manager, tool, origins, quat, frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ROOT / f"outputs/peeling/held-{int(round(half_length * 1000))}mm.npz",
        vertices=held.vertices,
        faces=held.faces,
    )
    out.write_text(
        json.dumps(
            dict(
                **metrics,
                pitch_deg=pitch,
                half_length_m=half_length,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        float(sys.argv[2]) if len(sys.argv) > 2 else 7.0,
        float(sys.argv[3]) if len(sys.argv) > 3 else 0.01984,
    )
