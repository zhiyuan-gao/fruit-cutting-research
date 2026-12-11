"""Screen the first longitudinal stroke against one intact avocado, using its own USD geometry."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from pxr import Usd

from prepare_first import ROOT, WORLD, model_asset, outer
from next import plan


def screen(out, fruit_id, *, asset=None, seed=None):
    asset, digest = model_asset(fruit_id, asset)
    review = out / "first-route"
    if review.exists():
        metadata = json.loads((review / "geometry.json").read_text())
        if metadata["fruit_id"] != fruit_id or metadata["sha256"] != digest:
            raise ValueError("This output folder contains a different fruit")
        return review

    # Reuse the board, robot base and grasp. Each model gets its own surface and path.
    seed = seed or ROOT / "configs/calibration/avocado"
    with (
        np.load(seed / "reference.npz") as reference,
        np.load(seed / "data/surface.npz") as prior,
    ):
        origin = reference["origin"]
        reference_world = WORLD.apply(prior["v"]) + origin
    center_xy = (reference_world.max(0) + reference_world.min(0))[:2] / 2
    stage = Usd.Stage.Open(str(asset))
    exterior = outer(stage, "Peel")
    lo, hi = exterior.bounds
    translation = np.r_[
        center_xy - ((lo + hi) / 2)[:2], reference_world[:, 2].min() - lo[2]
    ]
    v = WORLD.inv().apply(exterior.vertices + translation - origin)
    f = exterior.faces
    # The intact first stroke queries the USD exterior directly.
    surface = dict(
        v=v,
        f=f,
        pivot=(v.max(0) + v.min(0)) / 2,
        vertex_owner=np.arange(len(v)),
        face_owner=f[:, 0],
        asset_translation_world_m=translation,
    )
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pending = Path(tmp) / "route"
        case = pending / "data"
        case.mkdir(parents=True)
        plan(
            surface,
            np.ones(len(v), bool),
            v,
            v,
            0.0,
            np.zeros(3),
            case,
            assembly_reference=seed / "reference.npz",
            fruit_asset=asset,
        )
        from geometry import planned_cut_span_mm

        axial = planned_cut_span_mm(case)
        expected = 1000 * (v[:, 2].max() - v[:, 2].min()) - 20
        if abs(axial - expected) > 0.1:
            raise ValueError(
                f"Nominal crossing span {axial} mm differs from inset span {expected} mm"
            )
        metadata = dict(
            fruit_id=fruit_id,
            sha256=digest,
            asset_translation_world_m=translation.tolist(),
            dimensions_world_mm=((hi - lo) * 1000).tolist(),
            axial_mm=axial,
            central_end_inset_mm=10.0,
            board_z_m=float(reference_world[:, 2].min()),
        )
        (pending / "geometry.json").write_text(json.dumps(metadata, indent=2) + "\n")
        pending.rename(review)
    return review


if __name__ == "__main__":
    print(screen(Path(sys.argv[1]).resolve(), sys.argv[2]), flush=True)
