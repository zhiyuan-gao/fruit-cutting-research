"""Prepare whole-fruit jobs and manually curate published strokes, one species at a time."""

import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

from .collect import export_bundle, finished
from .common import ROOT, identity, name, read, sha

TARGETS = ROOT / "configs/peel-pipeline/collection-targets.json"


def roster(targets, category):
    target = read(targets)["categories"][category]
    models = target["models"]
    required = target["models_to_collect"]
    if len(models) != required:
        raise ValueError(
            f"{category}: {len(models)}/{required} distinct models registered"
        )
    if len(set(models.values())) != required:
        raise ValueError(f"{category}: repeated geometry digest")
    for key, digest in models.items():
        name(key)
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Missing USDZ SHA-256 for {key}")
    return models, target["strokes_to_select"]


def write_new(path, document):
    # Do not replace an edited shortlist or a previously frozen manifest.
    import json
    from tempfile import TemporaryDirectory

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "manifest.json"
        staged.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        os.link(staged, path)


def build_inputs(
    targets, category, bundles, libraries, cucumber_seed, avocado_seed, model_id=None
):
    """Prepare portable input packages without starting the robot or advancing MPM."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/cucumber_peel")]
    from prepare import install_scene_assets
    from .collect import lock

    (ROOT / ".cache").mkdir(exist_ok=True)
    with lock(ROOT / ".cache/peel-scene-prepare.lock", wait=True):
        install_scene_assets()
    models, _ = roster(targets, category)
    sources = read(targets)["categories"][category]["source_files"]
    if set(sources) != set(models) or (model_id is not None and model_id not in models):
        raise ValueError(f"Unknown or missing asset in {category} cohort")
    for key in [model_id] if model_id else models:
        library, path = sources[key].split("/", 1)
        asset = libraries[library] / path
        model = f"{category}/{key}"
        bundle = bundles / model
        if sha(asset) != models[key]:
            raise ValueError(f"Wrong source USDZ for {model}")
        if bundle.exists():
            meta = read(bundle / "bundle.json")
            if (
                meta["model"] != model
                or meta["files"]["asset/fruit.usdz"] != models[key]
                or any(
                    sha(bundle / file) != digest
                    for file, digest in meta["files"].items()
                )
            ):
                raise ValueError(f"Existing bundle differs from its manifest: {bundle}")
            continue
        if category == "cucumber":
            from .cucumber_bundle import build

            build(asset, key, cucumber_seed, bundle)
        else:
            sys.path.insert(0, str(ROOT / "scripts/avocado_peel"))
            from first_route import screen
            from prepare_first import prepare

            with tempfile.TemporaryDirectory() as tmp:
                staging = Path(tmp)
                screen(staging, key, asset=asset, seed=avocado_seed)
                prepare(staging, key, asset=asset, rig_data=cucumber_seed / "data")
                export_bundle(staging, bundle, "avocado")


def plan(targets, category, bundles, devices, dest):
    models, _ = roster(targets, category)
    jobs = []
    for key, digest in models.items():
        model = f"{category}/{key}"
        bundle = bundles / model
        meta = read(bundle / "bundle.json")
        if meta["model"] != model or meta["files"]["asset/fruit.usdz"] != digest:
            raise ValueError(
                f"Prepared bundle does not match registered geometry {model}"
            )
        jobs.append(
            dict(
                instance=f"{category}-{key}",
                model=model,
                bundle=os.path.relpath(bundle, dest.parent),
                geometry_sha256=digest,
            )
        )
    write_new(dest, dict(gpus=read(devices)["gpus"], jobs=jobs))


def candidates(targets, category, runs):
    models, _ = roster(targets, category)
    rows = []
    for key, geometry in models.items():
        instance = f"{category}-{key}"
        out = runs / instance
        model = f"{category}/{key}"
        marker = read(out / "job.json")
        if (marker["instance"], marker["model"], marker.get("geometry_sha256")) != (
            instance,
            model,
            geometry,
        ):
            raise ValueError(f"Mismatched collection {out}")
        if not finished(out, None):
            raise ValueError(f"Whole-fruit collection still incomplete: {out}")
        seen = set()
        for row in read(out / "dataset.json")["strokes"]:
            number = row["stroke"]
            case = (out / row["data"]).resolve()
            case.relative_to(out.resolve())
            cfg = read(case / "config.json")
            if (
                type(number) is not int
                or number < 1
                or number in seen
                or cfg["stroke_id"] != number
                or identity(cfg) != model
                or cfg.get("fruit_usdz_sha256") != geometry
                or read(case / "training.json")["status"] != "ready"
            ):
                raise ValueError(f"Inconsistent published stroke {case}")
            seen.add(number)
            rows.append(
                dict(
                    instance=instance,
                    model=model,
                    geometry_sha256=geometry,
                    stroke=number,
                    video=str(Path(instance) / row["video"]),
                    **{
                        k: row.get(k)
                        for k in (
                            "longest_removed_rind_mm",
                            "removed_pulp_rest_cm3",
                            "motor_saturation_fraction",
                            "early_withdrawal",
                            "residual_tethers",
                        )
                    },
                )
            )
    return rows


def review(targets, category, runs, dest):
    _, goal = roster(targets, category)
    rows = candidates(targets, category, runs)
    write_new(
        dest,
        dict(
            category=category,
            runs=os.path.relpath(runs, dest.parent),
            available=len(rows),
            strokes_to_select=goal,
            strokes=[dict(row, selected=False) for row in rows],
        ),
    )


def finalize(targets, review_path, dest):
    sheet = read(review_path)
    category = sheet["category"]
    _, goal = roster(targets, category)
    runs = (review_path.parent / sheet["runs"]).resolve()
    pool = {
        (r["instance"], r["stroke"]): r for r in candidates(targets, category, runs)
    }
    by_instance = {}
    for entry in sheet["strokes"]:
        key = (entry["instance"], entry["stroke"])
        row = pool.pop(key, None)
        selected = entry["selected"]
        if (
            row is None
            or type(selected) is not bool
            or type(entry["stroke"]) is not int
            or {k: v for k, v in entry.items() if k != "selected"} != row
        ):
            raise ValueError(f"Changed, duplicate or unknown candidate {key}")
        if selected:
            item = by_instance.setdefault(
                key[0],
                dict(
                    instance=key[0],
                    model=row["model"],
                    geometry_sha256=row["geometry_sha256"],
                    path=os.path.relpath(runs / key[0], dest.parent),
                    strokes=[],
                ),
            )
            item["strokes"].append(key[1])
    if pool:
        raise ValueError("The review sheet is missing published candidates")
    total = sum(len(item["strokes"]) for item in by_instance.values())
    if total != goal:
        raise ValueError(f"{category}: manually selected {total}, required {goal}")
    write_new(
        dest,
        dict(
            category=category,
            selected_strokes=total,
            collections=list(by_instance.values()),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=TARGETS)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser(
        "build-inputs", help="Prepare first-stroke input packages only"
    )
    build.add_argument("category", choices=("cucumber", "avocado"))
    build.add_argument("bundles", type=Path)
    build.add_argument("--model")
    build.add_argument(
        "--assets", type=Path, default=ROOT / "model-sources/peeling-assets"
    )
    build.add_argument(
        "--research-outputs",
        type=Path,
        default=ROOT / "model-sources/research-outputs",
    )
    build.add_argument(
        "--cucumber-seed",
        type=Path,
        default=ROOT / "configs/calibration/cucumber",
    )
    build.add_argument(
        "--avocado-seed",
        type=Path,
        default=ROOT / "configs/calibration/avocado",
    )
    for action, paths in (
        ("plan", ["bundles", "devices"]),
        ("review", ["runs"]),
        ("finalize", ["sheet"]),
    ):
        p = sub.add_parser(action)
        if action != "finalize":
            p.add_argument("category", choices=("cucumber", "avocado"))
        for arg in paths + ["destination"]:
            p.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.action == "build-inputs":
        build_inputs(
            args.targets,
            args.category,
            args.bundles,
            {"peeling-assets": args.assets, "research-outputs": args.research_outputs},
            args.cucumber_seed,
            args.avocado_seed,
            args.model,
        )
    elif args.action == "plan":
        plan(args.targets, args.category, args.bundles, args.devices, args.destination)
    elif args.action == "review":
        review(args.targets, args.category, args.runs, args.destination)
    else:
        finalize(args.targets, args.sheet, args.destination)


if __name__ == "__main__":
    main()
