"""Offline, surface-following knife poses for a single longitudinal cucumber stroke."""

from dataclasses import dataclass

import numpy as np


def longest_lane(grid, start_mm, end_mm, depth_m, tangent_window_m):
    """Longest continuous interval on the upper centreline in the specified bounds."""
    x, z, upper, lower = grid
    center = np.argmin(abs(x))
    top = upper[center]
    finite = np.isfinite(top) & np.isfinite(lower[center])
    # A valid tangent needs unfilled surface samples on both sides of the edge.
    dz = z[1] - z[0]
    half = max(1, int(np.ceil(tangent_window_m / (2 * dz))))
    available = (
        np.convolve(finite.astype(int), np.ones(2 * half + 1, int), mode="same")
        == 2 * half + 1
    )
    slope = np.zeros_like(z)
    ids = np.flatnonzero(available)
    slope[ids] = (top[ids + half] - top[ids - half]) / (2 * half * dz)
    # Leave enough real tissue for the entry depth and stay above the local MPM base.
    floor = np.maximum(lower[center], -0.0115)
    available &= finite & (top - floor > depth_m * np.hypot(1, slope))
    ids = np.flatnonzero(available)
    runs = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    options = []
    for run in runs:
        if not len(run):
            continue
        lo, hi = z[run[[0, -1]]] * 1000
        start = hi if start_mm is None else start_mm
        end = lo if end_mm is None else end_mm
        if lo <= end < start <= hi:
            options.append((start - end, float(start), float(end)))
    if not options:
        raise ValueError(
            "Requested stroke falls outside the continuous usable cucumber surface"
        )
    return max(options)[1:]


@dataclass
class KnifePath:
    time_s: np.ndarray
    xyz_m: np.ndarray
    quat_xyzw: np.ndarray
    phase: np.ndarray
    depth_m: np.ndarray

    def save(self, folder, section_m, rind_m):
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "plan.tmp.npz"
        np.savez_compressed(
            tmp, **vars(self), center_section_z_top_bottom_m=section_m, rind_m=rind_m
        )
        tmp.replace(folder / "plan.npz")

    @classmethod
    def load(cls, folder):
        with np.load(folder / "plan.npz") as data:
            return cls(**{k: data[k] for k in cls.__dataclass_fields__})


def plan_stroke(
    pose,
    roof,
    start,
    end,
    exit_start,
    entry_depth,
    work_depth,
    clearance,
    dt,
    speed,
    *,
    tip_section=False,
    draw_exit=False,
):
    """Generate every command up to the endpoint using only the rest geometry."""
    entry_travel = clearance + entry_depth
    entry_end = start - entry_travel
    flat_length = entry_end - exit_start
    if flat_length <= 0 or not end < exit_start:
        raise ValueError("Not enough room for the planned entry, transition and exit")

    def stations(a, b, feed):
        n = int(np.ceil((a - b) / (feed * dt) - 1e-10))
        return np.linspace(a, b, n + 1)[1:]

    enter = stations(start, entry_end, speed / np.sqrt(2))
    flat = stations(entry_end, exit_start, speed)
    leave = stations(exit_start, end, speed)
    z = np.r_[start, enter, flat, leave]
    # Round the change of direction after diagonal entry, then settle to the
    # working depth over 6 mm, using the planned entry point as the reference.
    progress = entry_end - flat
    rounded = min(0.001, flat_length / 4)
    blend = np.clip(progress / rounded, 0, 1)
    transition = entry_depth + rounded * (blend - 0.5 * blend**2)
    u = np.clip((progress - rounded) / min(0.006, flat_length - rounded), 0, 1)
    flat_depth = transition + (work_depth - transition) * u**2 * (3 - 2 * u)
    u = (exit_start - leave) / (exit_start - end)
    exit_depth = (
        work_depth - (work_depth + 0.0035) * u**2
        if draw_exit
        else work_depth - (work_depth + clearance) * u**2 * (3 - 2 * u)
    )
    depth = np.r_[-clearance, start - enter - clearance, flat_depth, exit_depth]
    phase = np.repeat(
        ["entry", "peel", "exit"], [1 + len(enter), len(flat), len(leave)]
    )
    poses = [pose(zi, di) for zi, di in zip(z, depth, strict=True)]
    xyz = np.array([p for p, _ in poses])
    quat = np.array([r.as_quat() for _, r in poses])
    if tip_section:
        exit_index = 1 + len(enter) + len(flat)
        xyz[exit_index:, 1] = xyz[exit_index - 1, 1]
        quat[exit_index:] = quat[exit_index - 1]
        depth[exit_index:] = roof(leave) - xyz[exit_index:, 1]
    return KnifePath(np.arange(len(z)) * dt, xyz, quat, phase, depth)
