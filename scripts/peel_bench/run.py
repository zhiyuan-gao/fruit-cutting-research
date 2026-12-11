"""Measure paired CUDA replay or concurrent coupled physics on a single allocated GPU."""

import argparse
import csv
from importlib.metadata import version
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil

from scripts.peel_pipeline.collect import lock
from scripts.peel_pipeline.common import ROOT, read, save, sha
from .inputs import verify


# Maximum process-tree VRAM in the archived RTX 5090 collections, including
# retries: 6680.74 MiB (cucumber), 7960.74 MiB (avocado), rounded up to GiB.
COLLECTION_BUDGET_MIB = {"cucumber": 7 * 1024, "avocado": 8 * 1024}


def load_memory_need(fruit, count, trials):
    gpu_per_worker = COLLECTION_BUDGET_MIB[fruit]
    ram_per_worker = 0.0
    for row in trials:
        if row.get("peak_device_used_MiB") is not None:
            gpu_growth = row["peak_device_used_MiB"] - row["baseline_gpu_MiB"]
            gpu_per_worker = max(gpu_per_worker, gpu_growth / row["count"])
        ram_per_worker = max(
            ram_per_worker, row["peak_process_tree_RSS_MiB"] / row["count"]
        )
    return count * gpu_per_worker, count * ram_per_worker


def gpu_values(gpu, fields):
    cmd = [
        "nvidia-smi",
        "-i",
        gpu,
        "--query-gpu=" + fields,
        "--format=csv,noheader,nounits",
    ]
    return next(
        csv.reader(
            [subprocess.check_output(cmd, text=True).strip()], skipinitialspace=True
        )
    )


def process_memory(proc):
    try:
        root = psutil.Process(proc.pid)
        procs = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0
    size = 0
    for p in procs:
        try:
            size += p.memory_info().rss
        except psutil.Error:
            pass
    return size / 2**20


def available_ram():
    free = psutil.virtual_memory().available
    group = Path("/sys/fs/cgroup")
    limit = group / "memory.max"
    if limit.is_file() and limit.read_text().strip().isdecimal():
        free = min(
            free, int(limit.read_text()) - int((group / "memory.current").read_text())
        )
    return free / 2**20


def stop_group(proc):
    # Include the CPU PhysX child if its client failed or the job timed out.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def measure(args, folder, backend, count, gpu):
    folder.mkdir()
    (baseline,) = gpu_values(gpu, "memory.used")
    row = dict(
        backend=backend,
        count=count,
        directory=folder.name,
        baseline_gpu_MiB=int(baseline),
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu,
        PEEL_GPU_UUID=gpu,
        PEEL_DEFER_RENDER="1",
        PEEL_SAVE_EXIT_STATE="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    for key in ("PEEL_COLLECTION", "PEEL_DEADLINE"):
        env.pop(key, None)
    children, logs, peak_rss = [], [], 0
    dirs = [folder / f"worker-{i + 1}" for i in range(count)]
    start = time.monotonic()
    released = None
    with (folder / "gpu.csv").open("w") as stats:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-gpu=timestamp,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "--loop-ms=300",
            ],
            stdout=stats,
            start_new_session=True,
        )
        try:
            for d in dirs:
                d.mkdir()
                log = (d / "worker.log").open("w")
                logs.append(log)
                cmd = [
                    sys.executable,
                    "-m",
                    "scripts.peel_bench.worker",
                    backend,
                    str(args.fixture),
                    str(d),
                    str(args.warmup),
                ]
                if args.steps is not None:
                    cmd += ["--steps", str(args.steps)]
                children.append(
                    subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                )
            while True:
                codes = [p.poll() for p in children]
                if any(c not in (0, None) for c in codes):
                    raise RuntimeError(f"Worker exit codes {codes}. Check worker.log")
                if sampler.poll() is not None:
                    row["telemetry_warning"] = "GPU sampling stopped during the trial"
                if released is None and all((d / "ready").exists() for d in dirs):
                    released = time.monotonic()
                    (folder / "go").touch()
                if all(c == 0 for c in codes):
                    break
                if args.timeout is not None and time.monotonic() - start > args.timeout:
                    raise TimeoutError("Trial timed out")
                peak_rss = max(peak_rss, sum(process_memory(p) for p in children))
                time.sleep(0.15)
            windows = [read(d / "window.json") for d in dirs]
            metrics = [read(d / "metrics.json") for d in dirs]
            elapsed = max(w["end"] for w in windows) - min(w["start"] for w in windows)
            if count > 1 and max(w["start"] for w in windows) >= min(
                w["end"] for w in windows
            ):
                raise ValueError("Measured intervals did not overlap. Increase --steps")
            work = "updates" if args.mode == "transfer" else "simulated_s"
            row.update(
                status="ok",
                steady_wall_s=elapsed,
                worker_physics_s=[w["end"] - w["start"] for w in windows],
                worker_metrics=metrics,
            )
            if args.mode == "full":
                row["status"] = metrics[0]["status"]
                if "error" in metrics[0]:
                    row["error"] = metrics[0]["error"]
            else:
                rate = (
                    "updates_per_wall_s"
                    if work == "updates"
                    else "aggregate_sim_s_per_wall_s"
                )
                row[rate] = sum(m[work] for m in metrics) / elapsed
        except Exception as exc:
            row.update(status="failed", error=str(exc))
        finally:
            for p in children:
                if p.poll() != 0:
                    stop_group(p)
            stop_group(sampler)
            for log in logs:
                log.close()
    with (folder / "gpu.csv").open() as stats:
        samples = [
            r
            for r in csv.reader(stats, skipinitialspace=True)
            if len(r) == 3 and r[1].isdigit()
        ]
    row.update(
        wall_s=time.monotonic() - start,
        gpu_utilization_samples=len(samples),
        mean_device_utilization_pct=statistics.mean(
            int(r[2]) for r in samples if r[2].isdigit()
        )
        if any(r[2].isdigit() for r in samples)
        else None,
        peak_process_tree_RSS_MiB=round(peak_rss),
        peak_device_used_MiB=max((int(r[1]) for r in samples), default=None),
    )
    if row["peak_device_used_MiB"] is None:
        row["telemetry_warning"] = "No valid GPU memory samples"
    return row


def replay_differences(a, b):
    with (
        np.load(a / "worker-1/physics.npz") as x,
        np.load(b / "worker-1/physics.npz") as y,
    ):
        pos = np.linalg.norm(x["position"] - y["position"], axis=1) * 1000
        force = x["wrench"][:, :3] - y["wrench"][:, :3]
        return dict(
            position_p95_mm=float(np.percentile(pos, 95)),
            position_max_mm=float(pos.max()),
            differing_bond_states=int(np.count_nonzero(x["broken"] != y["broken"])),
            force_vector_rms_difference_N=float(
                np.sqrt(np.mean(np.sum(force * force, axis=1)))
            ),
        )


def summarize(rows, repeats):
    summary = []
    for backend, count in sorted({(r["backend"], r["count"]) for r in rows}):
        trials = [r for r in rows if r["backend"] == backend and r["count"] == count]
        if len(trials) != repeats or any(r["status"] != "ok" for r in trials):
            continue
        rate_key = (
            "updates_per_wall_s"
            if backend.endswith("-transfer")
            else "aggregate_sim_s_per_wall_s"
        )
        summary.append(
            dict(
                backend=backend,
                count=count,
                **{
                    (
                        "median_updates_per_wall_s"
                        if backend.endswith("-transfer")
                        else "median_sim_s_per_wall_s"
                    ): statistics.median(r[rate_key] for r in trials)
                },
                peak_device_used_MiB=max(
                    (
                        r["peak_device_used_MiB"]
                        for r in trials
                        if r["peak_device_used_MiB"] is not None
                    ),
                    default=None,
                ),
                median_trial_wall_s=statistics.median(r["wall_s"] for r in trials),
            )
        )
    return summary


def run(args):
    if args.mode == "full":
        manifest = args.fixture / "bundle.json"
        model = read(manifest)["model"]
        fixture = {"fruit": model.split("/")[0], "model": model}
    else:
        manifest = args.fixture / "manifest.json"
        fixture = verify(
            args.fixture,
            "paired-direct-replay" if args.mode == "replay" else "coupled-load",
        )
    gpu, name, driver, total, capability, compute_mode = gpu_values(
        args.gpu, "uuid,name,driver_version,memory.total,compute_cap,compute_mode"
    )
    dest = args.output.resolve()
    report = dict(
        mode=args.mode,
        gpu=name,
        uuid=gpu,
        compute_capability=capability,
        compute_mode=compute_mode,
        driver=driver,
        total_gpu_MiB=int(total),
        fixture_sha256=sha(manifest),
        versions={k: version(k) for k in ("warp-lang", "taichi")},
        warmup=args.warmup,
        timed_steps=args.steps,
        repeats=args.repeats,
        levels=args.levels,
        trials=[],
    )
    if args.mode in ("compare", "full", "load"):
        report["fruit"] = fixture["fruit"]
        report["historical_worker_budget_MiB"] = COLLECTION_BUDGET_MIB[fixture["fruit"]]
        report["reserve_gpu_MiB"] = args.reserve_gpu_mib
        report["reserve_ram_MiB"] = args.reserve_ram_mib
    if args.mode == "full":
        report["model"] = model
    if args.mode == "load":
        report["selection"] = {"source": "benchmark_argument", "backend": args.backend}
    reference_trials = []
    if args.mode == "load" and args.comparison:
        evidence = read(args.comparison)
        if (
            evidence.get("mode") != "compare"
            or evidence.get("fixture_sha256") != report["fixture_sha256"]
        ):
            raise ValueError("The supplied short comparison uses a different workload")
        report["selection"]["comparison_report"] = os.path.relpath(
            args.comparison.resolve(), dest
        )
        report["selection"]["report_sha256"] = sha(args.comparison)
        for key in ("uuid", "driver", "versions"):
            if evidence.get(key) != report[key]:
                report.setdefault("warnings", []).append(
                    f"Short comparison has different {key}"
                )
        if evidence.get("uuid") == gpu:
            reference_trials = [
                r
                for r in evidence["trials"]
                if r["backend"] == args.backend + "-coupled" and r["status"] == "ok"
            ]
    status = dest / "report.json"
    previous_rows = {}
    if args.resume and status.is_file():
        previous = read(status)
        for key in (
            "mode",
            "fixture_sha256",
            "uuid",
            "warmup",
            "timed_steps",
            "repeats",
        ):
            if previous.get(key) != report.get(key):
                raise ValueError(
                    f"Different {key} in existing run. Use a new output directory"
                )
        same_levels = previous["levels"] == args.levels
        if not same_levels and not (
            args.mode == "load" and set(previous["levels"]).issubset(args.levels)
        ):
            raise ValueError(
                "Different levels in existing run. Use a new output directory"
            )
        if (
            args.mode == "load"
            and previous.get("selection", {}).get("backend") != args.backend
        ):
            raise ValueError("This output already contains a different backend")
        if same_levels and previous.get("all_trials_ok"):
            print(f"Already completed: {status}")
            return True
        previous_rows = {r["trial"]: r for r in previous["trials"] if "trial" in r}
        report["previous_trials"] = previous.get("previous_trials", [])
        if (
            "versions" in previous and previous["versions"] != report["versions"]
        ) or previous.get("driver") != report["driver"]:
            report.setdefault("warnings", []).append(
                "Software or driver changed between trials"
            )
    dest.mkdir(parents=True, exist_ok=args.resume)

    def record():
        report["summary"] = (
            [] if args.mode == "full" else summarize(report["trials"], args.repeats)
        )
        if args.mode == "load" and report["summary"]:
            best = max(report["summary"], key=lambda r: r["median_sim_s_per_wall_s"])
            report["best_measured_process_count"] = best["count"]
            report["largest_completed_count"] = max(
                r["count"] for r in report["summary"]
            )
        save(
            status, dict(report, trials=report["trials"] + list(previous_rows.values()))
        )

    locks = Path(tempfile.gettempdir()) / f"peel-gpu-locks-{os.getuid()}"
    locks.mkdir(exist_ok=True)
    with lock(dest / ".run.lock", wait=False), lock(locks / gpu, wait=False):
        shared = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        if shared:
            raise RuntimeError(f"GPU already has compute processes: {shared}")
        if args.mode in ("compare", "full", "load"):
            sys.path.insert(0, str(ROOT / "scripts/cucumber_peel"))
            from prepare import install_scene_assets

            (ROOT / ".cache").mkdir(exist_ok=True)
            with lock(ROOT / ".cache/peel-scene-prepare.lock", wait=True):
                install_scene_assets()
        if not previous_rows:
            record()
        for count in args.levels:
            if count > 1 and "exclusive" in compute_mode.lower():
                report.update(
                    stopped_before_count=count,
                    stop_reason=f"GPU compute mode: {compute_mode}",
                )
                break
            for i in range(args.repeats):
                if args.mode in ("compare", "full", "load"):
                    device_need, ram_need = load_memory_need(
                        fixture["fruit"],
                        count,
                        reference_trials
                        + [r for r in report["trials"] if r["status"] == "ok"],
                    )
                    (free,) = gpu_values(gpu, "memory.free")
                    host_free = available_ram()
                    if (
                        device_need + args.reserve_gpu_mib > int(free)
                        or ram_need + args.reserve_ram_mib > host_free
                    ):
                        report.update(
                            memory_projection_MiB=dict(
                                device_need=device_need,
                                device_free=int(free),
                                host_need=ram_need,
                                host_available=host_free,
                            ),
                            stopped_before_count=count,
                            stopped_before_repeat=i + 1,
                            stop_reason="Projected VRAM or host RAM exceeds available memory with configured reserves",
                        )
                        record()
                        print(
                            f"Skipped {count} workers, repeat {i + 1}: {report['stop_reason']}. {status}"
                        )
                        return False
                order = (
                    (["warp", "taichi"] if i % 2 == 0 else ["taichi", "warp"])
                    if args.mode != "load"
                    else [report["selection"]["backend"]]
                )
                if args.mode == "transfer":
                    order = [b + "-transfer" for b in order]
                if args.mode in ("load", "compare"):
                    order = [b + "-coupled" for b in order]
                if args.mode == "full":
                    order = [b + "-full" for b in order]
                pair = {}
                for backend in order:
                    trial = f"{count}x-{backend}-{i + 1}"
                    prior = previous_rows.get(trial)
                    if prior and prior["status"] in ("ok", "review"):
                        row = prior
                        folder = dest / row["directory"]
                    else:
                        folder = dest / trial
                        retry = 0
                        while folder.exists():
                            retry += 1
                            folder = dest / f"{trial}-retry-{retry}"
                        row = measure(args, folder, backend, count, gpu)
                        row["trial"] = trial
                        if prior:
                            report.setdefault("previous_trials", []).append(prior)
                    previous_rows.pop(trial, None)
                    report["trials"].append(row)
                    record()
                    print(
                        folder.name,
                        row["status"],
                        row.get(
                            "aggregate_sim_s_per_wall_s", row.get("updates_per_wall_s")
                        ),
                        flush=True,
                    )
                    if row["status"] != "ok" and args.mode in ("compare", "full"):
                        if (
                            args.mode == "full"
                            and "broken_bonds" in (row.get("worker_metrics") or [{}])[0]
                        ):
                            pair[backend] = folder
                        continue
                    if row["status"] != "ok":
                        report.update(
                            failed_count=count,
                            stop_reason=row["error"],
                            all_trials_ok=False,
                        )
                        record()
                        raise RuntimeError(f"Trial stopped: {folder}. {row['error']}")
                    pair[backend] = folder
                if args.mode == "transfer":
                    a, b = [
                        np.load(pair[k] / "worker-1/velocity.npy")
                        for k in ("warp-transfer", "taichi-transfer")
                    ]
                    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
                    report.setdefault("output_differences", []).append(
                        dict(max_velocity_difference_m_s=float(np.abs(a - b).max()))
                    )
                    record()
                if args.mode == "full" and len(pair) == 2:
                    from .full import differing_bonds

                    report.setdefault("output_differences", []).append(
                        {
                            "differing_bond_states": differing_bonds(
                                pair["warp-full"], pair["taichi-full"]
                            )
                        }
                    )
                if args.mode in ("replay", "compare") and len(pair) == 2:
                    suffix = "-coupled" if args.mode == "compare" else ""
                    report.setdefault("output_differences", []).append(
                        replay_differences(
                            pair["warp" + suffix], pair["taichi" + suffix]
                        )
                    )
                    record()
        report["complete"] = "stopped_before_count" not in report
        report["all_trials_ok"] = report["complete"] and all(
            r["status"] == "ok" for r in report["trials"]
        )
        record()
    print(status)
    return report["all_trials_ok"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("load", "compare", "full", "replay", "transfer"))
    p.add_argument("fixture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--gpu",
        required=True,
        help="Physical UUID or nvidia-smi index of the allocated GPU",
    )
    p.add_argument(
        "--comparison",
        type=Path,
        help="Coupled compare report for this GPU and fruit (load only)",
    )
    p.add_argument(
        "--backend",
        choices=("taichi", "warp"),
        help="Material backend for this single load benchmark",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse finished trials in this benchmark directory",
    )
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument(
        "--steps",
        type=int,
        help="Timed work after warmup. Defaults: 100 control intervals for compare (0.2 s), 500 for load (1 s), full replay, or 2000 transfer kernel launches.",
    )
    p.add_argument(
        "--levels",
        type=int,
        nargs="+",
        help="Worker counts (default: 1, 2 and 4 for load, 1 for paired tests)",
    )
    p.add_argument("--repeats", type=int)
    p.add_argument(
        "--timeout",
        type=float,
        help="Seconds per group including startup/writing (full strokes default to no cutoff)",
    )
    p.add_argument("--reserve-gpu-mib", type=int, default=1024)
    p.add_argument("--reserve-ram-mib", type=int, default=2048)
    args = p.parse_args()
    if (args.mode == "load") != (args.backend is not None):
        p.error(
            "For one load benchmark specify --backend warp or --backend taichi; use scripts.peel_bench.review load to run both"
        )
    if args.mode == "full" and args.steps is not None:
        p.error("full runs an entire first stroke from rest")
    if args.repeats is None:
        args.repeats = 1 if args.mode == "full" else 3
    if args.timeout is None and args.mode != "full":
        args.timeout = 3600
    args.fixture = args.fixture.resolve()
    args.levels = args.levels or ([1] if args.mode != "load" else [1, 2, 4])
    if args.mode == "transfer" and args.steps is None:
        args.steps = 2000
    if args.comparison is not None and args.mode != "load":
        p.error("--comparison applies only to load")
    if args.mode in ("load", "compare") and args.steps is None:
        args.steps = 500 if args.mode == "load" else 100
    if (
        args.warmup < 1
        or args.repeats < 1
        or (args.timeout is not None and args.timeout <= 0)
        or (args.steps is not None and args.steps < 1)
        or args.levels != sorted(set(args.levels))
        or args.levels[0] < 1
        or min(args.reserve_gpu_mib, args.reserve_ram_mib) < 0
        or (args.mode != "load" and args.levels != [1])
    ):
        p.error(
            "Expected positive repetitions, warmup and timed intervals, and increasing positive worker counts"
        )
    sys.exit(0 if run(args) else 1)
