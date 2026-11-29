"""Impulse sent through the final reference grid after a measured material split."""

import json
from pathlib import Path
import sys

import numpy as np
from fruit_setup import recorded_cases
from peeling_env.fruit import peeling_material
from report import labels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from reference_cut import stencil  # noqa: E402


def transfer(d, rank=1):
    lab = labels(d, d["frames"][-1])
    order = np.argsort(-np.bincount(lab))
    if len(order) < 2:
        return None
    skin = d["skin"]
    rest = d["x"][0]
    side = d["side"][-1]
    if "material_json" in d:
        props = json.loads(str(d["material_json"]))
    else:
        props = peeling_material(
            str(d.get("fruit", "cucumber")), str(d.get("material_profile", "asset-v1"))
        )
    masses = (
        np.where(skin, props["Peel"]["density_kg_m3"], props["Pulp"]["density_kg_m3"])
        * float(d["spacing"]) ** 3
    )
    idx, w, _, coords = stencil(rest.astype(float), float(d["dx"]))
    # Reconstruct the same origin and node topology from SI particle coordinates.
    if "final_index" in d:
        idx = d["final_index"]
        clamped = d["final_anchor"].astype(bool)
    else:
        clamped = coords[:, 1] <= rest[:, 1].min() + float(d["dx"]) * 0.5
    previous = d.get("previous_bank", np.empty(0, dtype=int))
    fields = 9 if len(previous) else 3
    code = side + 3 * previous if len(previous) else side
    node = fields * idx + code[:, None]
    weighted = masses[:, None] * w
    strip = lab == order[rank]
    body = lab == order[0]

    def scatter(value):
        return np.bincount(
            node.ravel(), weights=value.ravel(), minlength=len(clamped) * fields
        ).reshape(-1, fields)

    mass = scatter(weighted)
    kick = scatter(weighted * strip[:, None]) / masses[strip].sum()  # total input 1 N s
    normalizer = mass.sum(axis=1)
    impulse = kick.copy()
    for c in range(fields):
        for b in range(fields):
            incompatible = any(
                {a, z} == {1, 2} for a, z in zip(divmod(c, 3), divmod(b, 3))
            )
            if b != c and not incompatible:
                impulse[:, c] += np.divide(
                    mass[:, c] * kick[:, b] - mass[:, b] * kick[:, c],
                    normalizer,
                    out=np.zeros(len(clamped)),
                    where=normalizer > 0,
                )
    fixture = float(impulse[clamped].sum())
    impulse[clamped] = 0
    dv = np.divide(impulse, mass, out=np.zeros_like(mass), where=mass > 0).ravel()
    received = masses * (w * dv[node]).sum(axis=1)
    np.testing.assert_allclose(received.sum() + fixture, 1.0, atol=1.0e-8)
    return dict(
        particle_count=int(strip.sum()),
        strip_retained_fraction=float(received[strip].sum()),
        bulk_received_fraction=float(received[body].sum()),
        fixture_received_fraction=fixture,
        other_fragments_received_fraction=float(received[~(strip | body)].sum()),
        description="Unit impulse deposited on selected detached piece at final frame, one reference-grid transfer with fixture, contact excluded.",
    )


if __name__ == "__main__":
    folder, out = map(Path, sys.argv[1:])
    results = {}
    if folder.is_file():
        data = dict(np.load(folder))
        n = len(np.unique(labels(data, data["frames"][-1])))
        results = [transfer(data, rank) for rank in range(1, n)]
        out.write_text(json.dumps(results, indent=2) + "\n")
        sys.exit(0)
    for case in recorded_cases(folder):
        with np.load(folder / (case + ".npz")) as data:
            results[case] = transfer(dict(data))
    (out / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")
