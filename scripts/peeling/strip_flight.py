"""Measure the main detached strip and its geometric clearance in a peeling replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from report import labels


def measure(motion, topology=None):
    with np.load(motion) as data:
        xyz, skin, frames = data["x"], data["skin"], data["frames"]
        broken, dt, spacing = (
            data["break_step"],
            float(data["dt"]),
            float(data["spacing"]),
        )
        material = json.loads(str(data["material_json"]))
        origins, attitudes = data["origins"], Rotation.from_quat(data["rot"])
        knife = trimesh.Trimesh(data["verts"], data["faces"], process=False)
        if "edges" in data:
            edges = data["edges"]
        elif topology is not None:
            with np.load(topology) as prior:
                if not np.array_equal(prior["x"][0], xyz[0]):
                    raise ValueError(
                        "Topology reference uses a different particle layout"
                    )
                edges = prior["edges"]
        else:
            raise ValueError("Archive omits edges; supply its matching reference")
    if len(edges) != len(broken):
        raise ValueError("Edge events and reference topology differ")
    lab = labels(dict(edges=edges, skin=skin, break_step=broken), frames[-1])
    order = np.argsort(-np.bincount(lab))
    dy = (xyz[:, :, 1] - xyz[0, :, 1]) * 1000
    result = dict(
        components=len(order),
        outer_points_max_rise_from_start_mm=float(dy[:, skin].max()),
    )
    if len(order) < 2:
        return result
    strip = lab == order[1]
    mass = np.where(
        skin[strip],
        material["Peel"]["density_kg_m3"],
        material["Pulp"]["density_kg_m3"],
    )
    y = np.average(xyz[:, strip, 1].astype(float), axis=1, weights=mass)
    cross = strip[edges[:, 0]] != strip[edges[:, 1]]
    if not cross.any() or (broken[cross] <= 0).any():
        raise ValueError("Component was not detached by the recorded stroke")
    split = int(broken[cross].max())
    free = np.zeros(len(frames), dtype=bool)
    for i in np.flatnonzero(frames >= split):
        points = xyz[i, strip]
        local = attitudes[i].inv().apply(points - origins[i])
        if (-knife.nearest.signed_distance(local) > 0.5 * spacing).all():
            gap, _ = cKDTree(xyz[i, ~strip]).query(points)
            free[i] = gap.min() > spacing
    result.update(
        strip_points=int(strip.sum()),
        peel_points=int((skin & strip).sum()),
        last_bond_ms=split * dt * 1000,
        max_com_rise_mm=float((y.max() - y[0]) * 1000),
        end_com_rise_mm=float((y[-1] - y[0]) * 1000),
    )
    if free[-1]:
        start = int(np.flatnonzero(~free)[-1] + 1)
        t = frames[start:] * dt
        if len(t) >= 2:
            result.update(
                clear_tail_start_ms=t[0] * 1000,
                clear_tail_rise_mm=float((y[-1] - y[start]) * 1000),
                clear_tail_peak_rise_mm=float((y[start:].max() - y[start]) * 1000),
                first_clear_interval_vy_m_s=float(
                    (y[start + 1] - y[start]) / (t[1] - t[0])
                ),
            )
            if len(t) >= 3:
                fit = np.polyfit(t - t[0], y[start:] - y[start], 2)
                result["clear_tail_downward_accel_m_s2"] = float(-2.0 * fit[0])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("motion", type=Path)
    p.add_argument("--topology", type=Path)
    args = p.parse_args()
    print(json.dumps(measure(args.motion, args.topology), indent=2, allow_nan=False))
