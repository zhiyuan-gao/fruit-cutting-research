"""Fixed-trajectory comparison of particle layouts. Launch with the repository Python wrapper."""

from pathlib import Path
import argparse
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [11, 23, 37, 53, 71]
SPACINGS = [1.0, 0.75, 0.5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/sampling-study")
    parser.add_argument(
        "--study", choices=["baseline", "contact", "area", "all"], default="all"
    )
    args = parser.parse_args()
    if args.study in ("baseline", "all"):
        baseline(args.out)
    if args.study in ("contact", "all"):
        contact(args.out)
    if args.study in ("area", "all"):
        for h in (1.0, 0.5):
            for seed in [None, *SEEDS]:
                layout = "regular" if seed is None else f"seed-{seed}"
                run(args.out, h, layout + "-area", seed, "full", ["--swept-work-gate"])

        run(
            args.out,
            1.0,
            "seed-11-recut-area",
            11,
            "full",
            ["--swept-work-gate", "--repeat-stroke"],
        )


def baseline(out):
    for h in SPACINGS:
        for seed in [None, *SEEDS]:
            layout = "regular" if seed is None else f"seed-{seed}"
            for mode in ["indent", "full"]:
                run(out, h, layout, seed, mode, [])
        run(out, h, "repeat-11", 11, "full", [])
        for seed in [None, SEEDS[0]]:
            layout = "regular" if seed is None else f"seed-{seed}"
            run(out, h, layout + "-uncapped", seed, "full", ["--no-work-gate"])


def contact(out):
    for h in SPACINGS:
        for seed in [None, *SEEDS]:
            layout = "regular" if seed is None else f"seed-{seed}"
            run(
                out,
                h,
                layout + "-quad",
                seed,
                "indent",
                ["--contact-spacing-mm", "0.5"],
            )
        # Perturb only the contact sampling, then change only its pitch.
        for label, extra in [
            ("reseed", ["--contact-spacing-mm", "0.5", "--contact-seed", "23"]),
            ("repitch", ["--contact-spacing-mm", "0.75"]),
            (
                "collocated",
                [
                    "--contact-spacing-mm",
                    str(h),
                    "--contact-seed",
                    "11",
                    "--contact-samples",
                ],
            ),
        ]:
            run(out, h, f"seed-11-quad-{label}", 11, "indent", extra)


def run(out, h, layout, seed, mode, extra):
    folder = out / f"h{h:g}" / layout / mode
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "cut_physics_trial.py"),
        mode,
        "--spacing",
        str(h / 1000),
        "--grid-mm",
        "2",
        "--out",
        str(folder),
        *extra,
    ]
    if seed is not None:
        cmd.extend(["--sample-seed", str(seed)])
    print(f"{h:g} mm / {layout} / {mode}", flush=True)
    with (folder / "run.log").open("w") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
