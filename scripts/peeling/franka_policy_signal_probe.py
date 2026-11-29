"""Compare the driven rind geometry and force history at the policy frequency."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd

from franka_cucumber import CucumberAsset, CucumberView

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--study",
    type=Path,
    default=Path("outputs/peeling/franka/resolution-material-probe"),
)
parser.add_argument(
    "--fine",
    type=Path,
    default=Path("outputs/peeling/franka/optimization-60mm/grouped"),
)
args = parser.parse_args()
folder = args.study
asset = CucumberAsset(Rotation.identity(), np.zeros(3))


def sample(path):
    with np.load(path / "stroke.npz") as d:
        stage = Usd.Stage.CreateInMemory()
        view = CucumberView(stage, asset, d["rest"], d["skin"])
        frames, trace = d["frame_index"], d["trace"]
        positions, pieces = d["particles"], d["sample_pieces"]
        observations = {}
        for i in range(50, len(trace), 50):
            k = int(np.flatnonzero(frames == i)[0])
            time = Usd.TimeCode(float(i))
            view.update(positions[k], pieces[k], trace[i, -1] > 0, time)
            mesh = asset.local.copy()
            mesh[view.ids] = np.asarray(view.mesh.GetPointsAttr().Get(time))
            # Original surface vertices on the skin in the vicinity of this planned tip.
            selected = np.linalg.norm(asset.local - trace[i, 1:4], axis=1) <= 0.015
            assert selected.any()
            observations[i] = (
                mesh[selected],
                trace[i - 49 : i + 1, 13:16].mean(axis=0),
            )
        return observations


fine = sample(args.fine)
report = {}
for label in ["full-60mm-4us", "full-60mm-5us", "full-60mm-2mm-4us"]:
    coarse = sample(folder / label)
    times = sorted(set(fine) & set(coarse))
    delta = (
        np.concatenate(
            [np.linalg.norm(fine[i][0] - coarse[i][0], axis=1) for i in times]
        )
        * 1000
    )
    f = np.stack([fine[i][1] - coarse[i][1] for i in times])
    report[label] = dict(
        times_s=[i * 0.002 for i in times],
        surface_vertex_time_samples=len(delta),
        median_surface_position_difference_mm=float(np.median(delta)),
        p95_surface_position_difference_mm=float(np.percentile(delta, 95)),
        rms_difference_of_100ms_mean_force_vectors_N=float(
            np.sqrt(np.square(f).sum(axis=1).mean())
        ),
    )
(folder / "policy-signal-comparison.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n"
)
print(report)
