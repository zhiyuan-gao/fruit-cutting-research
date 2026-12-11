"""Benchmark both MPM backends on H800 and summarize stroke quality and throughput."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import groupby
from operator import itemgetter
from pathlib import Path
import statistics
import subprocess
import sys

from scripts.peel_pipeline.common import ROOT, read, save
from .run import gpu_values

BUNDLES = {"cucumber": "german-class-i-C01", "avocado": "fruit-001"}
BACKENDS = ("warp", "taichi")
LABEL = {
    "cucumber": "黄瓜",
    "avocado": "牛油果",
    "ok": "通过",
    "review": "待复核",
    "failed": "失败",
}


def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def summarize(root):
    errors = (
        read(root / "stage-errors.json")
        if (root / "stage-errors.json").is_file()
        else {}
    )
    include_strokes = any(
        (root / f"{mode}-{fruit}").exists() or f"{mode}-{fruit}" in errors
        for mode in ("compare", "full")
        for fruit in BUNDLES
    )
    reports = {}
    notes = []
    short_rows, stroke_rows, quality_rows, load_rows = [], [], [], []
    for fruit in BUNDLES:
        for folder in [
            root / f"compare-{fruit}",
            root / f"full-{fruit}",
            *sorted(root.glob(f"load-{fruit}-*")),
        ]:
            path = folder / "report.json"
            if not path.is_file():
                if include_strokes and not folder.name.startswith("load-"):
                    notes.append(f"{folder.name} 暂无报告")
                continue
            r = read(path)
            reports[folder.name] = r
            mode = r["mode"]
            for note in [*r.get("warnings", []), r.get("stop_reason")]:
                if note:
                    notes.append(f"{folder.name} · {note}")
            for diff in r.get("output_differences", []):
                if mode == "full":
                    notes.append(
                        f"{LABEL[fruit]}整刀结束时，两种后端断开状态不同的连接有 {diff['differing_bond_states']} 条"
                    )
            for row in r["trials"]:
                backend = row["backend"].split("-")[0]
                log = f"[记录]({folder.name}/{row['directory']}/worker-1/worker.log)"
                info = (row.get("worker_metrics") or [{}])[0]
                reason = info.get("flags") or [row.get("error")]
                for note in [
                    *reason,
                    *info.get("warnings", []),
                    row.get("telemetry_warning"),
                ]:
                    if note:
                        notes.append(
                            f"{folder.name}/{row['directory']} · {note} · {log}"
                        )
                if mode == "full":
                    stroke_rows.append(
                        [
                            LABEL[fruit],
                            r["model"].split("/")[-1],
                            backend,
                            LABEL.get(row["status"], row["status"]),
                            number(row.get("wall_s"), 1),
                            number(info.get("demo_wall_s"), 1),
                            number(row.get("peak_device_used_MiB"), 0),
                            str(info.get("attempts", "—")),
                            log,
                        ]
                    )
                    quality_rows.append(
                        [
                            LABEL[fruit],
                            backend,
                            number(info.get("contact_span_mm"), 1),
                            number(info.get("natural_strip_mm"), 1),
                            number(info.get("removed_strip_mm"), 1),
                            str(info.get("broken_bonds", "—")),
                            number(info.get("force_peak_N")),
                            number(info.get("force_rms_N")),
                            number(info.get("motor_saturation_fraction"), 3),
                        ]
                    )
            if mode in ("compare", "load"):
                for backend in (
                    BACKENDS if mode == "compare" else [r["selection"]["backend"]]
                ):
                    for count in r["levels"]:
                        rows = [
                            t
                            for t in r["trials"]
                            if t["backend"] == backend + "-coupled"
                            and t["count"] == count
                        ]
                        ok = [t for t in rows if t["status"] == "ok"]
                        median = (
                            statistics.median(
                                t["aggregate_sim_s_per_wall_s"] for t in ok
                            )
                            if ok
                            else None
                        )
                        peak = max(
                            (
                                t["peak_device_used_MiB"]
                                for t in ok
                                if t.get("peak_device_used_MiB") is not None
                            ),
                            default=None,
                        )
                        cells = [
                            LABEL[fruit],
                            backend,
                            str(count),
                            f"{len(ok)}/{r['repeats']}",
                            number(median, 6),
                            number(peak, 0),
                            f"[报告]({folder.name}/report.json)",
                        ]
                        if mode == "load":
                            walls = [
                                t["wall_s"] for t in ok if t.get("wall_s") is not None
                            ]
                            wall = statistics.median(walls) if walls else None
                            cells[4:4] = [
                                number(wall, 1),
                                number(wall * (4 // count), 1)
                                if wall is not None and 4 % count == 0
                                else "—",
                            ]
                            cells.insert(-1, r.get("uuid", "—"))
                        (short_rows if mode == "compare" else load_rows).append(cells)
    notes.extend(f"{stage} · {msg}" for stage, msg in errors.items())
    save(root / "summary.json", dict(stages=reports, stage_errors=errors))
    lines = [
        "# 削皮后端测试汇总",
        "",
        "每组进程在同一张卡上运行。完整原始测量保存在同目录的 `summary.json`。",
    ]

    machines = sorted(
        {
            (str(r.get("gpu", "")), str(r.get("uuid", "")), str(r.get("driver", "")))
            for r in reports.values()
            if r.get("gpu")
        }
    )
    for gpu, uuid, driver in machines:
        lines.extend(["", f"测试显卡 {gpu}，设备 {uuid}，驱动 {driver}。"])

    def table(title, header, rows):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
        )
        lines.extend("| " + " | ".join(row) + " |" for row in rows)

    rates = [
        "果实",
        "后端",
        "进程",
        "通过/计划轮数",
        "总吞吐（仿真秒/墙钟秒）",
        "卡显存峰值 MiB",
        "详情",
    ]
    if include_strokes:
        table("短窗口", rates, short_rows)
        table(
            "从完整果实开始的第一刀",
            [
                "果实",
                "模型",
                "后端",
                "物理验收",
                "进程总耗时 s",
                "到保存物理结果 s",
                "卡显存峰值 MiB",
                "求解尝试数",
                "详情",
            ],
            stroke_rows,
        )
        table(
            "整刀削皮效果与受力",
            [
                "果实",
                "后端",
                "刀刃接触跨度 mm",
                "最长自然脱落皮条 mm",
                "含清理的最长皮条 mm",
                "断开连接数",
                "反力峰值 N",
                "反力 RMS N",
                "力矩饱和区间比例",
            ],
            quality_rows,
        )
        lines += [
            "",
            "总耗时包括启动、重试、写盘和物理验收。接触跨度按刀刃与果肉实际接触的轴向距离计算。反力 RMS 为全刀三维合力模长的均方根。",
        ]
    if load_rows:
        table(
            "单卡并发测试",
            [
                *rates[:4],
                "本组实测墙钟 s",
                "4 份短任务估算墙钟 s",
                *rates[4:-1],
                "GPU UUID",
                rates[-1],
            ],
            load_rows,
        )
        lines += [
            "",
            "本组墙钟取成功轮次的中位数，从启动计至所有进程退出，含预热和写盘。4 份短任务按此耗时乘以所需轮数估算。",
        ]
    if notes:
        lines.extend(
            [
                "",
                "## 两版差异与运行提示",
                "",
                *["- " + note.replace("\n", " ") for note in notes],
            ]
        )
    tmp = root / "summary.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "summary.md")
    return root / "summary.md"


def run(args):
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.action == "summary":
        print(summarize(root))
        return 0
    jobs = []
    if args.action == "test":
        for mode in ("compare", "full"):
            for fruit, model in BUNDLES.items():
                fixture = (
                    ROOT / ("bench-inputs" if mode == "compare" else "bundles") / fruit
                )
                jobs.append(
                    (
                        mode,
                        fixture / model if mode == "full" else fixture,
                        f"{mode}-{fruit}",
                        [],
                    )
                )
    # Existing per-fruit overrides still support repeating a single combination.
    overrides = {fruit: getattr(args, fruit, None) for fruit in BUNDLES}
    load_targets = {
        fruit: (backend,) for fruit, backend in overrides.items() if backend
    }
    if not load_targets:
        load_targets = dict.fromkeys(BUNDLES, BACKENDS)
    gpus = getattr(args, "gpus", None) or [args.gpu]
    if len(gpus) > 1:
        gpus = [gpu_values(gpu, "uuid")[0] for gpu in gpus]
        if len(set(gpus)) != len(gpus):
            raise ValueError("Each selected GPU must be a distinct physical device")

    targets = [
        (fruit, backend)
        for fruit, backends in load_targets.items()
        for backend in backends
    ]
    extra_cards = max(0, len(gpus) - len(targets))
    separate_jobs = []
    for index, (fruit, backend) in enumerate(targets):
        fixture = ROOT / "bench-inputs" / fruit
        name = f"load-{fruit}-{backend}"
        options = ["--backend", backend]
        for option in ("steps", "repeats"):
            value = getattr(args, option, None)
            if value is not None:
                options.extend(["--" + option, str(value)])
        split = index < extra_cards
        report = root / name / "report.json"
        separate_name = name + "-4p"
        if (split and report.is_file() and 4 in read(report)["levels"]) or (
            not split and (root / separate_name).exists()
        ):
            raise ValueError(
                f"{name} 使用了不同的分卡方式。请沿用原来的卡列表和组合，或为新布局选择新目录。"
            )
        if split:
            separate_jobs.append(
                ("load", fixture, separate_name, [*options, "--levels", "4"])
            )
            options.extend(["--levels", "1", "2"])
        jobs.append(("load", fixture, name, options))
    jobs.extend(separate_jobs)
    errors_file = root / "stage-errors.json"
    errors = read(errors_file) if errors_file.is_file() else {}

    def run_job(job, gpu):
        mode, fixture, name, extra = job
        path = root / name
        if mode == "load":
            # The preceding short comparison may have been produced in this invocation.
            comparison = root / f"compare-{fixture.name}/report.json"
            if comparison.is_file():
                extra = [*extra, "--comparison", str(comparison)]
        command = [
            sys.executable,
            "-m",
            "scripts.peel_bench.run",
            mode,
            str(fixture),
            str(path),
            "--gpu",
            gpu,
            "--resume",
            *extra,
        ]
        return subprocess.run(command, cwd=ROOT).returncode

    failed = False
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for _, stage in groupby(jobs, key=itemgetter(0)):
            pending = list(stage)
            for offset in range(0, len(pending), len(gpus)):
                batch = pending[offset : offset + len(gpus)]
                running = {
                    pool.submit(run_job, job, gpu): job[2]
                    for job, gpu in zip(batch, gpus)
                }
                for future in as_completed(running):
                    name = running[future]
                    code = future.result()
                    if code:
                        errors[name] = f"测试进程退出码 {code}，详见终端及该目录报告"
                    else:
                        errors.pop(name, None)
                    save(errors_file, errors)
                    print(summarize(root), flush=True)
                    report = root / name / "report.json"
                    if (
                        code
                        or not report.is_file()
                        or not read(report).get("all_trials_ok")
                    ):
                        failed = True
    return int(failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    for name in ("test", "load", "summary"):
        sub = commands.add_parser(name)
        sub.add_argument("output", type=Path)
        if name != "summary":
            devices = sub.add_mutually_exclusive_group(required=True)
            devices.add_argument("--gpu", help="Single physical GPU index or UUID")
            devices.add_argument(
                "--gpus",
                nargs="+",
                help="Space-separated GPU indices or UUIDs, one independent test group per card",
            )
        if name == "load":
            sub.add_argument(
                "--steps",
                type=int,
                help="Timed 2 ms intervals per worker (default 500, or 1 s)",
            )
            sub.add_argument(
                "--repeats", type=int, help="Trials per load level (default 3)"
            )
            for fruit in BUNDLES:
                sub.add_argument("--" + fruit, choices=("warp", "taichi"))
    args = p.parse_args()
    sys.exit(run(args))
