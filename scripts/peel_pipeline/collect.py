"""Run independent whole-fruit expert collections on explicitly assigned GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import sys
import tempfile

from .common import ROOT, identity, name, read, save, sha

INPUTS = (
    "reference.npz",
    "derived-inputs.json",
    "data/config.json",
    "data/initial.npz",
    "data/stroke.npz",
    "data/plan.npz",
    "data/lineage.npz",
    "data/kitchen-heights.npz",
)
OPTIONAL = ("data/route-screen.json", "unloaded-check.json")


def export_bundle(collection, dest, fruit=None):
    src = collection / "stroke-001"
    cfg = read(src / "data/config.json")
    model = identity(cfg)
    if (
        (fruit is not None and cfg["fruit"] != fruit)
        or cfg["stroke_id"] != 1
        or (src / "data/material-start.npz").exists()
    ):
        raise ValueError("Expected an intact, model-specific first stroke")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        paths = {f: src / f for f in (*INPUTS, "shell-check.json", "data/surface.npz")}
        paths.update({f: src / f for f in OPTIONAL if (src / f).is_file()})
        packaged = collection / "asset/fruit.usdz"
        paths["asset/fruit.usdz"] = (
            packaged
            if packaged.is_file()
            else ROOT / cfg["fruit_sample"] / "fruit.usdz"
        )
        if sha(paths["asset/fruit.usdz"]) != cfg["fruit_usdz_sha256"]:
            raise ValueError("Fruit USD does not match the physics preparation")
        for f, source in paths.items():
            (bundle / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, bundle / f)
        # The source USD is now stored inside the package, independently of its build directory.
        save(bundle / "data/config.json", dict(cfg, fruit_sample="asset"))
        save(
            bundle / "bundle.json",
            dict(model=model, files={f: sha(bundle / f) for f in paths}),
        )
        bundle.rename(dest)


@contextmanager
def lock(path, *, wait):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield


def materialize(bundle, output, model):
    meta = read(bundle / "bundle.json")
    files = set(meta["files"])
    required = {*INPUTS, "data/surface.npz", "shell-check.json", "asset/fruit.usdz"}
    if (
        meta["model"] != model
        or not required <= files
        or files - required - set(OPTIONAL)
    ):
        raise ValueError("Bundle model or input inventory mismatch")
    ready = output / "stroke-001"
    # The collector can replace the first meridian on physical failure. Re-entry
    # accepts its own state only under the same queue job identity and bundle digest.
    if ready.is_dir() or (output / ".first-retry-ready").is_dir():
        return
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp) / "stroke-001"
        for f, digest in meta["files"].items():
            if sha(bundle / f) != digest:
                raise ValueError(f"Corrupt material input {f}")
            target = Path(tmp) / f if f.startswith("asset/") else staged / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle / f, target)
        cfg = read(staged / "data/config.json")
        if (
            identity(cfg) != model
            or sha(ROOT / cfg["tool_asset"])
            != read(staged / "derived-inputs.json")["tool_asset_sha256"]
        ):
            raise ValueError(
                "Fruit model or robot tool differs from the prepared input"
            )
        if not (output / "asset").exists():
            (Path(tmp) / "asset").rename(output / "asset")
        if sha(output / "asset/fruit.usdz") != cfg["fruit_usdz_sha256"]:
            raise ValueError("Installed fruit differs from the prepared particles")
        cfg["fruit_sample"] = "asset"
        save(staged / "data/config.json", cfg)
        if cfg["fruit"] == "cucumber":
            # Relocation changes only the config path; pin all installed model inputs.
            save(
                staged / "derived-inputs.json",
                dict(
                    model=model,
                    tool_asset_sha256=sha(ROOT / cfg["tool_asset"]),
                    sha256={
                        os.path.relpath(staged / f, staged / "data"): sha(staged / f)
                        for f in files
                        if f.startswith("data/") or f == "reference.npz"
                    },
                ),
            )
        staged.rename(ready)


def finished(out, limit):
    if not (out / "collection.json").exists() or not (out / "dataset.json").exists():
        return False
    report = read(out / "collection.json")
    published = read(out / "dataset.json")["strokes"]
    if not published or len(published) != len(report["strokes"]):
        return False
    if not report["reached"] and (limit is None or len(published) < limit):
        return False
    for row, audited in zip(published, report["strokes"]):
        if row["stroke"] != audited["stroke"]:
            return False
        for key in ("video", "training", "rgbd", "joint_torques", "audit"):
            if not row.get(key) or not (out / row[key]).is_file():
                return False
        if not read(out / row["audit"])["accepted"]:
            return False
    return True


def physics_finished(out, limit):
    report = out / "physics-collection.json"
    if not report.is_file():
        return False
    progress = read(report)
    rows = progress["strokes"]
    if not rows or not (
        progress["reached"] or (limit is not None and len(rows) >= limit)
    ):
        return False
    for i, row in enumerate(rows, 1):
        case = out / f"stroke-{i:03d}" / "data"
        required = (
            "physics-validation.json",
            "physics-audit.json",
            "joint-torques.npz",
            "rollout.npz",
            "material-end.npz",
            "cleanup.npz",
            "controls.npz",
        )
        if row["stroke"] != i or not all((case / key).is_file() for key in required):
            return False
        if not read(case / "physics-audit.json")["accepted"]:
            return False
    return True


def compatible_hardware(gpus, inventory, defer_render):
    for gpu in gpus:
        name = inventory.get(gpu["uuid"])
        if not name:
            raise ValueError(f"Unknown physical GPU {gpu['uuid']}")
        if not defer_render and any(
            model in name.split() for model in ("H800", "H100", "H200", "A100", "A800")
        ):
            raise ValueError(
                f"{name} has no RT cores for Isaac RTX cameras. Use --defer-render and render on RTX."
            )


def execute(job, gpu, root, configdir, prepare_only, resume, defer_render=False):
    completed = physics_finished if defer_render else finished
    out = root / job["instance"]
    bundle = (configdir / job["bundle"]).resolve() if job.get("bundle") else None
    ident = dict(
        instance=job["instance"],
        model=job["model"],
        bundle_sha256=sha(bundle / "bundle.json") if bundle else None,
    )
    if "geometry_sha256" in job:
        digest = job["geometry_sha256"]
        if (
            bundle is None
            or read(bundle / "bundle.json")["files"]["asset/fruit.usdz"] != digest
            or job.get("strokes") is not None
        ):
            raise ValueError(
                f"Whole-fruit job has a changed bundle or a stroke cap: {out}"
            )
        ident["geometry_sha256"] = digest
    out.mkdir(exist_ok=True)
    with lock(out / "scheduler.lock", wait=False):
        marker = out / "job.json"
        if marker.exists():
            if read(marker) != ident:
                raise ValueError(f"{out} belongs to another job")
        else:
            if set(p.name for p in out.iterdir()) != {"scheduler.lock"}:
                raise ValueError(f"Refusing to adopt an existing collection: {out}")
            save(marker, ident)
        limit = job.get("strokes")
        if completed(out, limit):
            return "physics_complete" if defer_render else "complete"
        if (out / "pause-request.json").exists() and not resume:
            return "paused"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=gpu["uuid"],
            PEEL_GPU_UUID=gpu["uuid"],
            PEEL_DEFER_RENDER="1" if defer_render else "0",
            PEEL_KIT_GPU=str(gpu.get("kit_index", 0)),
            PYTHONUNBUFFERED="1",
            PEEL_RENDER_CACHE=str(root / ".gpu-cache" / gpu["uuid"]),
        )
        save(
            out / "assignment.json",
            dict(gpu=gpu, instance=job["instance"], strokes=limit),
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(ROOT / "src"),
                str(ROOT / "scripts/cucumber_peel"),
                env.get("PYTHONPATH", ""),
            ]
        )
        command = [sys.executable, str(ROOT / "scripts/cucumber_peel/run.py")]
        with (out / "worker.log").open("a") as log:

            def call(argv):
                subprocess.run(
                    argv,
                    cwd=ROOT,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

            materialize(bundle, out, job["model"])
            with lock(ROOT / ".cache" / "peel-scene-prepare.lock", wait=True):
                call(
                    [
                        sys.executable,
                        "-c",
                        "from prepare import install_scene_assets; install_scene_assets()",
                    ]
                )
            if job["model"].startswith("avocado/"):
                command = [
                    sys.executable,
                    str(ROOT / "scripts/avocado_peel/collect.py"),
                    str(out),
                ]
            else:
                command += ["collect", "--output", str(out), "--use-prepared"]
            if prepare_only:
                return "prepared"
            if limit:
                command += ["--strokes", str(limit)]
            elif job["model"].startswith("cucumber/"):
                command += ["--until-coverage"]
            if resume:
                command += ["--resume"]
            call(command)
            if completed(out, limit):
                return "physics_complete" if defer_render else "complete"
            if (out / "pause-status.json").exists():
                return "paused"
            raise RuntimeError(
                f"Worker exited without accepted data or a saved pause: {out}"
            )


def dispatch(path, root, prepare_only=False, resume=False, defer_render=False):
    cfg = read(path)
    gpus, jobs = cfg["gpus"], cfg["jobs"]
    if not jobs or not gpus:
        raise ValueError("Set explicit GPU assignments and fruit jobs")
    graphics = not (defer_render or prepare_only)
    if set(cfg) != {"gpus", "jobs"}:
        raise ValueError("Unexpected scheduler fields")
    for g in gpus:
        if set(g) - {"uuid", "kit_index"} or not name(g.get("uuid")).startswith("GPU-"):
            raise ValueError("Specify a CUDA GPU UUID")
        index = g.get("kit_index")
        if (graphics or index is not None) and (type(index) is not int or index < 0):
            raise ValueError("Specify the Kit graphics index for on-machine rendering")
    if len({g["uuid"] for g in gpus}) != len(gpus) or (
        graphics and len({g["kit_index"] for g in gpus}) != len(gpus)
    ):
        raise ValueError("GPU assignments overlap")
    if len({name(j["instance"]) for j in jobs}) != len(jobs):
        raise ValueError("Duplicate collection instance")
    work = Queue()
    for j in jobs:
        if set(j) - {"instance", "model", "bundle", "strokes", "geometry_sha256"}:
            raise ValueError(
                "Unsupported job fields. Each job uses its prepared initial condition."
            )
        if j.get("strokes") is not None and (
            type(j["strokes"]) is not int or j["strokes"] < 1
        ):
            raise ValueError("Invalid stroke limit")
        fruit, model_id = j["model"].split("/", 1)
        name(model_id)
        if fruit not in ("cucumber", "avocado"):
            raise ValueError(f"Unsupported fruit {fruit}")
        if not j.get("bundle"):
            raise ValueError(f"{j['model']} requires its own prepared bundle")
        if "geometry_sha256" in j and (
            not j.get("bundle") or j.get("strokes") is not None
        ):
            raise ValueError("A cohort job requires a bundle and a whole-fruit run")
        work.put(j)
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
    ).splitlines()
    inventory = {
        uid.strip(): model.strip() for uid, model in (row.split(",", 1) for row in rows)
    }
    compatible_hardware(gpus, inventory, defer_render or prepare_only)
    (ROOT / ".cache").mkdir(exist_ok=True)
    root.mkdir(exist_ok=True, parents=True)
    locks = Path(tempfile.gettempdir()) / f"peel-gpu-locks-{os.getuid()}"
    locks.mkdir(exist_ok=True)

    statuses = root / ".status"
    statuses.mkdir(exist_ok=True)

    def worker(gpu):
        errors = []
        with lock(locks / gpu["uuid"], wait=False):
            while True:
                try:
                    job = work.get_nowait()
                except Empty:
                    break
                try:
                    status = execute(
                        job, gpu, root, path.parent, prepare_only, resume, defer_render
                    )
                    detail = dict(status=status)
                except Exception as exc:
                    errors.append(job["instance"] + ": " + str(exc))
                    status = "failed"
                    detail = dict(status=status, error=str(exc))
                save(
                    statuses / (job["instance"] + ".json"),
                    dict(detail, gpu=gpu["uuid"]),
                )
                print(job["instance"], status, flush=True)
        return errors

    with ThreadPoolExecutor(len(gpus)) as pool:
        errors = [e for batch in pool.map(worker, gpus) for e in batch]
    if errors:
        raise RuntimeError("\n".join(errors))


def export_sources(root, dest):
    sources = []
    for job_file in sorted(root.glob("*/job.json")):
        folder = job_file.parent
        if (
            not (folder / "dataset.json").exists()
            or not read(folder / "dataset.json")["strokes"]
        ):
            continue
        job = read(job_file)
        sources.append(
            dict(
                model=job["model"],
                instance=job["instance"],
                path=os.path.relpath(folder, dest.parent),
            )
        )
    if not sources:
        raise ValueError("No jobs with published strokes")
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, dict(collections=sources))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pack = sub.add_parser("pack", aliases=["pack-avocado"])
    pack.add_argument("collection", type=Path)
    pack.add_argument("bundle", type=Path)
    run = sub.add_parser("run")
    run.add_argument("manifest", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--prepare-only", action="store_true")
    run.add_argument(
        "--defer-render",
        action="store_true",
        help="Run CUDA material + CPU PhysX; publish cameras later on RTX",
    )
    run.add_argument("--resume", action="store_true")
    sources = sub.add_parser("sources")
    sources.add_argument("output", type=Path)
    sources.add_argument("manifest", type=Path)
    args = p.parse_args()
    if args.cmd in ("pack", "pack-avocado"):
        export_bundle(
            args.collection.resolve(),
            args.bundle.resolve(),
            "avocado" if args.cmd == "pack-avocado" else None,
        )
    elif args.cmd == "sources":
        export_sources(args.output.resolve(), args.manifest.resolve())
    else:
        dispatch(
            args.manifest.resolve(),
            args.output.resolve(),
            args.prepare_only,
            args.resume,
            args.defer_render,
        )
