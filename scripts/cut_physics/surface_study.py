"""Run fixed-trajectory face-area indentation trials from the repository image."""

import argparse
import subprocess
import sys
from pathlib import Path

from sampling_study import ROOT, SEEDS, SPACINGS

DENSE_PROBES = {
    "dense-fine-surface": (0.25, 1e13),
    "dense-stiffer": (0.5, 3e13),
    "dense-fine-stiffer": (0.25, 3e13),
}


def cases():
    # Independently vary material layouts and surface triangulation.
    for h in SPACINGS:
        for seed in [None, *SEEDS]:
            yield f"h{h:g}-m{seed or 0}", h, seed, 0.5, None, {}
        for tess_seed in (11, 23, 37, 53, 71):
            yield f"h{h:g}-m11-s{tess_seed}", h, 11, 0.5, tess_seed, {}
    for pitch in (0.25, 0.75, 1.0):
        for seed in (None, 23):
            yield f"pitch{pitch:g}-s{seed or 0}", 0.5, 11, pitch, seed, {}
    for k in (1e10, 1e11, 1e12, 3e12, 3e13):
        yield f"pressure{k:.0e}", 0.5, 11, 0.5, None, {"surface_pressure": k}
    for material_seed, surface_seed in [(23, 37), (37, 53), (53, 71), (71, 11)]:
        yield (
            f"joint-m{material_seed}-s{surface_seed}",
            0.5,
            material_seed,
            0.5,
            surface_seed,
            {},
        )
    yield "half-dt", 0.5, 11, 0.5, None, {"dt": 2.5e-6}
    yield "fine-grid", 0.5, 11, 0.5, None, {"grid_mm": 1, "dt": 2.5e-6, "anchor_mm": 6}
    yield (
        "fine-grid-s23",
        0.5,
        11,
        0.5,
        23,
        {"grid_mm": 1, "dt": 2.5e-6, "anchor_mm": 6},
    )
    for grid in (0.75, 1, 2):
        yield (
            f"grid{grid:g}-dt1.25",
            0.5,
            11,
            0.5,
            None,
            {"grid_mm": grid, "dt": 1.25e-6, "anchor_mm": 6},
        )
    # Two points per grid interval support all quadratic surface stencils
    # on the 0.5 mm grid. Keep contact pitch, fixture and timestep fixed.
    for grid in (0.5, 1):
        yield (
            f"dense-grid{grid:g}",
            0.25,
            11,
            0.5,
            None,
            {"grid_mm": grid, "dt": 1.25e-6, "anchor_mm": 6},
        )
    for name, (pitch, pressure) in DENSE_PROBES.items():
        yield (
            name,
            0.25,
            11,
            pitch,
            None,
            {
                "grid_mm": 0.5,
                "dt": 1.25e-6,
                "anchor_mm": 6,
                "surface_pressure": pressure,
            },
        )
    for pitch in (0.25, 0.5):
        yield (
            f"dense-shallow-p{pitch:g}",
            0.25,
            11,
            pitch,
            None,
            {"grid_mm": 0.5, "dt": 1.25e-6, "anchor_mm": 6, "indent_mm": 0.8},
        )
    yield "air", 0.5, 11, 0.5, None, {"case": "air", "contact_samples": True}
    yield "no-friction", 0.5, 11, 0.5, None, {"friction": 0}
    yield "offset", 0.5, 11, 0.5, None, {"lateral_mm": 0.25}
    yield "offset-s23", 0.5, 11, 0.5, 23, {"lateral_mm": 0.25}
    yield "wrist-mirror", 0.5, 11, 0.5, None, {"wrist_x_mm": -100}
    for ts in (None, 307):
        yield f"holdout-s{ts or 0}", 0.5, 101, 0.5, ts, {"lateral_mm": 0.37}
    yield "repeat", 0.5, 11, 0.5, None, {"contact_samples": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/surface-indentation")
    p.add_argument("--only", nargs="+", choices=[case[0] for case in cases()])
    args = p.parse_args()
    for name, h, seed, pitch, sseed, options in cases():
        if args.only and name not in args.only:
            continue
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        opts = dict(
            spacing=h / 1000,
            grid_mm=2,
            sample_seed=seed,
            surface_pitch_mm=pitch,
            contact_seed=sseed,
            surface_pressure=1e13,
        )
        opts.update(options)
        case = opts.pop("case", "indent")
        args_cli = [
            sys.executable,
            str(ROOT / "cut_physics_trial.py"),
            case,
            "--out",
            str(folder),
        ]
        for key, val in opts.items():
            if val is not None:
                args_cli.append("--" + key.replace("_", "-"))
                if val is not True:
                    args_cli.append(str(val))
        print(name, flush=True)
        with (folder / "run.log").open("w") as log:
            trial = subprocess.run(args_cli, stdout=log, stderr=subprocess.STDOUT)
        if (
            trial.returncode == 3
            and name in DENSE_PROBES
            and (folder / "surface-domain.json").is_file()
        ):
            print(f"{name}: surface geometry outside model domain", flush=True)
        else:
            trial.check_returncode()


if __name__ == "__main__":
    main()
