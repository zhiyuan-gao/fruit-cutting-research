"""Measure new disconnected material from each stroke in a shared simulation."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from report import labels, WRENCH_COLUMNS, wrench_rows


def summarize(d):
    results = []
    previous = np.ones(len(d["skin"]), bool)
    step0 = 0
    x0 = d["x"][0]
    for begin, (end_cut, _, end) in zip(d["stroke_starts"], d["stroke_phases"]):
        lab = labels(d, end)
        base = lab == np.bincount(lab).argmax()
        counts = np.bincount(lab[previous & ~base], minlength=lab.max() + 1)
        case = dict(
            new_detached_components=int(np.count_nonzero(counts)),
            new_broken_bonds=int(
                np.count_nonzero(
                    (d["break_step"] > begin) & (d["break_step"] <= end_cut)
                )
            ),
            min_J=float(d["min_j"][begin:end].min()),
            knife_entries=int(d["crossings"][begin:end].sum()),
            inside_particle_steps=int(d["inside"][begin:end].sum()),
            tool_work_mJ=float(d["tool_work"][begin:end].sum(dtype=float) * 1000),
        )
        if counts.max():
            strip = lab == counts.argmax()
            last = d["x"][np.where(d["frames"] == end)[0][0]]
            case.update(
                strip_particles=int(strip.sum()),
                pulp_volume_pct=float(100 * (~d["skin"][strip]).mean()),
                strip_length_mm=float((np.ptp(x0[strip, 2]) + d["spacing"]) * 1000),
                final_gap_mm=float(
                    1000 * cKDTree(last[base]).query(last[strip])[0].min()
                ),
                main_fraction=float(strip.sum() / counts.sum()),
            )
        case["before_stroke_transfer_contacts"] = int(d["inside"][step0:begin].sum())
        previous = base
        step0 = end
        results.append(case)
    return results


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    path = Path(sys.argv[2])
    result = summarize(d)
    path.write_text(json.dumps(result, indent=2) + "\n")
    with path.with_name(path.stem + "-wrench.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(WRENCH_COLUMNS)
        writer.writerows(wrench_rows(d, "serial"))
