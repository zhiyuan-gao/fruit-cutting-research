"""Summarize independent cut-bond components, forces and numerical checks."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from fruit_setup import recorded_cases


def labels(d, step):
    events = d["break_step"]
    i, j = d["edges"][(events == 0) | (events > step)].T
    n = len(d["skin"])
    return connected_components(
        coo_matrix((np.ones(len(i), bool), (i, j)), shape=(n, n)), directed=False
    )[1]


def analyze(d):
    frames, spacing = d["frames"], float(d["spacing"])
    lab = labels(d, frames[-1])
    sizes = np.bincount(lab)
    order = np.argsort(-sizes)
    base = lab == order[0]
    r = dict(
        material_profile=str(d.get("material_profile", "asset-v1")),
        particles=len(lab),
        spacing_mm=1000 * spacing,
        grid_mm=float(d["dx"]) * 1000,
        dt_us=float(d["dt"]) * 1e6,
        speed_m_s=float(d["speed"]),
        frames=len(frames),
        cut_bonds=int(np.count_nonzero(d["break_step"])),
        marked_particles=int(np.count_nonzero(d["side"][-1])),
        components=sorted(sizes.tolist(), reverse=True),
        min_J=float(d["min_j"].min()),
        first_inversion_ms=(
            float((np.flatnonzero(d["min_j"] <= 0)[0] + 1) * d["dt"] * 1000)
            if np.any(d["min_j"] <= 0)
            else None
        ),
        pitch_deg=float(d["pitch"]) if "pitch" in d else 12.0,
        gravity_m_s2=float(d["gravity"]) if "gravity" in d else 0.0,
        private_grid=bool(d.get("private_grid", False)),
        knife_entries=int(d["crossings"].sum()),
        inside_particle_steps=int(d["inside"].sum()),
        min_center_gap_mm=float(d["min_center_gap"].min() * 1000),
        tool_work_mJ=float(d["tool_work"].sum(dtype=float) * 1000),
        peak_force_N=float(np.linalg.norm(d["force_impulse"], axis=1).max() / d["dt"]),
    )
    if "fruit" in d:
        r["fruit"] = str(d["fruit"])
        r["command_depth_mm"] = float(d["command_depth_m"]) * 1000
    x = d["x"]
    rest = x[0]
    side = d["side"][-1]
    r["max_motion_mm"] = float(1000 * np.linalg.norm(x - rest, axis=2).max())
    if len(order) > 1:
        strip = lab == order[1]
        off = np.linalg.norm(x[-1, strip] - x[0, strip], axis=1)
        grid = np.rint(rest[:, [0, 2]] / spacing).astype(int)
        _, column = np.unique(grid, axis=0, return_inverse=True)
        footprint, layers = np.unique(column[strip], return_counts=True)
        thick = layers * spacing
        retained_skin = np.unique(column[base & d["skin"]])
        r.update(
            strip_particles=int(strip.sum()),
            original_strip_columns=int(len(footprint)),
            original_columns_with_skin_on_body=int(
                np.isin(footprint, retained_skin).sum()
            ),
            strip_length_mm=float(np.ptp(rest[strip, 2]) * 1000 + spacing * 1000),
            median_column_thickness_mm=float(np.median(thick) * 1000),
            pulp_volume_pct=float(100 * (~d["skin"][strip]).mean()),
            strip_fraction_of_removed=float(strip.sum() / (~base).sum()),
            final_closest_gap_mm=float(
                1000 * cKDTree(x[-1, base]).query(x[-1, strip])[0].min()
            ),
            strip_final_median_motion_mm=float(1000 * np.median(off)),
            strip_final_median_lift_mm=float(
                1000 * np.median((x[-1] - rest)[strip, 1])
            ),
            strip_peak_median_lift_mm=float(
                1000 * np.median((x - rest)[:, strip, 1], axis=1).max()
            ),
            touches_patch_margin=bool(
                np.any(abs(rest[strip, 2]) >= abs(rest[:, 2]).max() - spacing * 0.2)
                or np.any(rest[strip, 0] <= rest[:, 0].min() + spacing * 0.2)
                or np.any(rest[strip, 0] >= rest[:, 0].max() - spacing * 0.2)
                or np.any(rest[strip, 1] <= rest[:, 1].min() + spacing * 0.2)
            ),
            strip_bank_codes=np.unique(side[strip]).tolist(),
            other_particles_on_strip_bank=int(
                np.isin(side[base], np.unique(side[strip])).sum()
            ),
        )
    return r


WRENCH_COLUMNS = [
    "case",
    "time_s",
    "tip_solver_x_m",
    "tip_solver_y_m",
    "tip_solver_z_m",
    "Fx_N",
    "Fy_N",
    "Fz_N",
    "Mx_Nm",
    "My_Nm",
    "Mz_Nm",
    "signed_tool_work_J",
    "severed_bonds",
]


def wrench_rows(d, case):
    for i, (lo, hi) in enumerate(zip(d["frames"][:-1], d["frames"][1:])):
        sec = (hi - lo) * d["dt"]
        wrench = np.r_[
            *[
                d[k][lo:hi].sum(axis=0, dtype=float) / sec
                for k in ("force_impulse", "moment_impulse")
            ]
        ]
        yield (
            [
                case,
                hi * d["dt"],
                *d["origins"][i + 1],
                *wrench,
                d["tool_work"][:hi].sum(dtype=float),
                np.count_nonzero((d["break_step"] > 0) & (d["break_step"] <= hi)),
            ]
        )


def report(directory, out):
    result = {}
    with (out / "wrench.csv").open("w") as handle:
        w = csv.writer(handle)
        w.writerow(WRENCH_COLUMNS)
        for case in recorded_cases(directory):
            with np.load(directory / (case + ".npz")) as file:
                d = dict(file)
            result[case] = analyze(d)
            w.writerows(wrench_rows(d, case))
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]), Path(sys.argv[2]))
