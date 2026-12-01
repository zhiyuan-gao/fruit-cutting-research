"""Reconstruct prior cut surfaces in the original material frame and hide removed tissue."""

import copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from franka_cucumber import CucumberView
from franka_trial import WORLD


def view_for(case):
    base = Path(__file__).resolve().parents[2] / "configs/cucumber-peel"
    with np.load(case / "lineage.npz") as l:
        ids = l["pids"]
        edge_ids = l["eids"]
        tr = l["translation"]
        rot = Rotation.from_euler("z", float(l["angle"]))
    with np.load(base / "stroke.npz") as s:
        full = s["rest"]
        skin = s["skin"]
        edges = s["edges"]
    live = np.zeros(len(full), bool)
    live[ids] = True

    class RetainedView(CucumberView):
        def __init__(self, stage, asset, rest, local_skin, topology):
            rotated = copy.copy(asset)
            rotated.rotation = WORLD * rot
            rotated.origin = asset.origin + WORLD.apply(tr)
            rotated.world = rotated.rotation.apply(rotated.local) + rotated.origin
            assert np.allclose(rot.apply(full[ids]) + tr, rest, atol=1e-8)
            # One tick before this recording, all former cuts and cleanup boundaries already existed.
            ticks = np.where(live[edges].any(axis=1), 1, 0).astype("i4")
            kernel = np.asarray(topology["break_tick"])
            ticks[edge_ids] = np.where(kernel > 0, kernel + 1, 0)
            super().__init__(stage, rotated, full, skin, dict(edges=edges, break_tick=ticks))
            self.face_until[~live[self.neighbors[self.faces, 0]].all(axis=1)] = 0
            cut = edges[ticks > 0]
            delta = full[cut[:, 1]] - full[cut[:, 0]]
            ordered = np.where((delta.sum(axis=1) > 0)[:, None], cut, cut[:, ::-1])
            endpoint_live = live[ordered]
            geometry = self.surface.geometry

            def measured_lips(coords, tick):
                vertices, faces = geometry(coords, tick)
                keep = endpoint_live[self.surface.ticks <= tick].ravel()
                assert len(faces) == len(keep)
                return vertices, faces[keep]

            self.surface.geometry = measured_lips

        def update(self, points, pieces, cut_started, time, *, tick):
            curr = full.copy()
            curr[ids] = rot.inv().apply(points - tr)
            labels = np.full(len(full), -1, dtype="i4")
            labels[ids] = pieces
            super().update(curr, labels, True, time, tick=tick + 1)

    return RetainedView
