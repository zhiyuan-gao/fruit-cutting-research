"""Decide whether the measured one-stroke cases support advancing to multiple strokes."""

import json
from pathlib import Path
import sys


def check(folder):
    results = json.loads((folder / "results.json").read_text())
    impulses = json.loads((folder / "transfer.json").read_text())
    air = results["air"]
    cases = [results[n] for n in ("shallow", "deep")]
    profiles = {v.get("material_profile", "asset-v1") for v in results.values()}
    if len(profiles) != 1:
        raise ValueError(
            "Air, shallow and deep comparisons require the same material profile"
        )
    gates = {
        "air_stays_intact_and_clear": air["cut_bonds"] == 0
        and air["components"] == [air["particles"]]
        and air["marked_particles"] == 0
        and air["peak_force_N"] == 0,
        "all_material_volumes_positive": all(v["min_J"] > 0 for v in results.values()),
        "no_knife_entries_or_interior_centers": all(
            v["knife_entries"] == v["inside_particle_steps"] == 0
            for v in results.values()
        ),
        "withdrawn_strip_impulse_independent": all(
            impulses[n] is not None
            and impulses[n]["strip_retained_fraction"] > 1 - 1.0e-8
            for n in ("shallow", "deep")
        ),
    }
    fruit = air.get("fruit", "cucumber")
    profile = profiles.pop()
    if profile in ("literature-v1", "literature-v2"):
        # The old cut-length and pulp-fraction targets describe the historical demo.
        # Keep the raw geometry observable until matched real strokes supply targets.
        summary = {
            "material_profile": profile,
            "numerical_checks_passed": all(gates.values()),
            "checks": gates,
            "real_peeling_validation": "awaiting matched measurements",
            "observed": {
                name: {
                    k: results[name].get(k)
                    for k in ("strip_length_mm", "pulp_volume_pct")
                }
                for name in ("shallow", "deep")
            },
        }
        (folder / "acceptance.json").write_text(json.dumps(summary, indent=2) + "\n")
        return gates
    continuous_strips = [
        v.get("strip_length_mm", 0) > 10
        and v["strip_fraction_of_removed"] >= 0.9
        and not v["touches_patch_margin"]
        and v["final_closest_gap_mm"] > v["spacing_mm"]
        for v in cases
    ]
    gates.update(
        {
            "main_strip_detached_and_clear_of_crop": all(continuous_strips),
            "shallow_predominantly_skin": continuous_strips[0]
            and cases[0].get("pulp_volume_pct", 100) < 10,
            "deeper_cut_removes_more_pulp": all(continuous_strips)
            and cases[1].get("pulp_volume_pct", 0)
            > cases[0].get("pulp_volume_pct", 100) + 5,
        }
    )
    decision = (
        "advance_to_whole_cucumber"
        if fruit == "cucumber"
        else "single_stroke_checks_passed"
    )
    (folder / "acceptance.json").write_text(
        json.dumps({decision: all(gates.values()), "checks": gates}, indent=2) + "\n"
    )
    return gates


def serial_checks(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    strokes = read("serial-24deg.json")
    transfer = read("serial-transfer.json")
    sweep = read("whole-serial-clearance.json")
    held = read("serial-held-particles.json")
    gates = dict(
        fixed_fruit_clear_of_tool=sweep["continuous_lower_bound_mm"] > 0,
        detached_centers_outside_fixed_fruit_in_recorded_frames=held[
            "interior_detached_particle_frames"
        ]
        == 0,
        new_strip_each_stroke=all(
            s.get("strip_length_mm", 0) > 10 and s["main_fraction"] >= 0.9
            for s in strokes
        ),
        both_shallow_strips_predominantly_skin=all(
            s.get("pulp_volume_pct", 100) < 10 for s in strokes
        ),
        positive_material_volumes=all(s["min_J"] > 0 for s in strokes),
        no_inside_centers_or_knife_entries=all(
            s["inside_particle_steps"]
            == s["knife_entries"]
            == s["before_stroke_transfer_contacts"]
            == 0
            for s in strokes
        ),
        detached_pieces_independent=bool(transfer)
        and all(p["strip_retained_fraction"] > 1.0 - 1e-8 for p in transfer),
    )
    (folder / "serial-acceptance.json").write_text(
        json.dumps(
            dict(advance_to_long_dynamic_strokes=all(gates.values()), checks=gates),
            indent=2,
        )
        + "\n"
    )
    return gates


if __name__ == "__main__":
    runner = serial_checks if "--serial" in sys.argv[2:] else check
    print(runner(Path(sys.argv[1])))
