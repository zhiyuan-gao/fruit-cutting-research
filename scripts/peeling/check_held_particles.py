"""Check detached particle centres against the fixed fruit outside the active patch."""

import json
from pathlib import Path
import sys

import numpy as np
from report import labels
from whole_path import exterior


def check(data, out):
    d = dict(np.load(data))
    species = str(d.get("fruit", "cucumber"))
    fruit = exterior(species)
    rest = d["x"][0]
    spacing = float(d["spacing"])
    half_x = (
        np.floor((0.021 if species == "cucumber" else 0.030) / spacing) * spacing
        + spacing * 0.5
    )
    front = -np.floor(0.020 / spacing) * spacing - spacing * 0.5
    back = (
        np.floor(float(d.get("back_extent", 0.020)) / spacing) * spacing + spacing * 0.5
    )
    bottom = rest[:, 1].min() - spacing * 0.5
    samples = inside = 0
    when = None
    for i, step in enumerate(d["frames"]):
        lab = labels(d, step)
        x = d["x"][i][lab != np.bincount(lab).argmax()]
        roi = (
            (abs(x[:, 0]) <= half_x)
            & (x[:, 2] >= front)
            & (x[:, 2] <= back)
            & (x[:, 1] >= bottom)
        )
        in_bounds = ((x > fruit.bounds[0]) & (x < fruit.bounds[1])).all(axis=1)
        x = x[~roi & in_bounds]
        if len(x):
            if species == "cucumber":
                roof = surface_samples(fruit, x, 1)
                base = surface_samples(fruit, x, -1)
                penetrated = (x[:, 1] < roof) & (x[:, 1] > base)
            else:
                # The closed exterior handles concave areas without a height-field assumption.
                penetrated = fruit.contains(x)
            n = np.count_nonzero(penetrated)
            samples += len(x)
            inside += n
            if n and when is None:
                when = float(step * d["dt"] * 1000)
    result = dict(
        recorded_frames=len(d["frames"]),
        candidate_particle_frames=samples,
        interior_detached_particle_frames=int(inside),
        first_interior_time_ms=when,
    )
    out.write_text(json.dumps(result, indent=2) + "\n")


def surface_samples(fruit, x, sign):
    o = x.copy()
    o[:, 1] = 0.12 * sign
    pos, ids, _ = fruit.ray.intersects_location(
        o, np.tile([0.0, -sign, 0.0], (len(x), 1)), multiple_hits=False
    )
    heights = np.full(len(x), np.nan)
    if len(ids):
        heights[ids] = pos[:, 1]
    return heights


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
