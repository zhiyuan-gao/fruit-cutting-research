"""Run H800 benchmark stages and collect their evidence for a human decision."""

import argparse
from pathlib import Path
import statistics
import subprocess
import sys

from scripts.peel_pipeline.common import ROOT, read, save

BUNDLES = {"cucumber": "german-class-i-C01", "avocado": "fruit-001"}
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
                if not folder.name.startswith("load-"):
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
                    ("warp", "taichi")
                    if mode == "compare"
                    else [r["selection"]["backend"]]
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
                        (short_rows if mode == "compare" else load_rows).append(cells)
    errors = (
        read(root / "stage-errors.json")
        if (root / "stage-errors.json").is_file()
        else {}
    )
    notes.extend(f"{stage} · {msg}" for stage, msg in errors.items())
    save(root / "summary.json", dict(stages=reports, stage_errors=errors))
    lines = [
        "# 削皮后端测试汇总",
        "",
        "后端和并发数由实验者按果实分别选择。完整原始测量保存在同目录的 `summary.json`。",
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
        table("人工指定后端后的并发测试", rates, load_rows)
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
    else:
        for fruit in BUNDLES:
            backend = getattr(args, fruit)
            if backend:
                options = ["--backend", backend, "--levels", "1", "2"]
                comparison = root / f"compare-{fruit}/report.json"
                if comparison.is_file():
                    options += ["--comparison", str(comparison)]
                jobs.append(
                    (
                        "load",
                        ROOT / "bench-inputs" / fruit,
                        f"load-{fruit}-{backend}",
                        options,
                    )
                )
    errors_file = root / "stage-errors.json"
    errors = read(errors_file) if errors_file.is_file() else {}
    failed = False
    for mode, fixture, name, extra in jobs:
        path = root / name
        command = [
            sys.executable,
            "-m",
            "scripts.peel_bench.run",
            mode,
            str(fixture),
            str(path),
            "--gpu",
            args.gpu,
            "--resume",
            *extra,
        ]
        proc = subprocess.run(command, cwd=ROOT)
        if proc.returncode:
            errors[name] = f"测试进程退出码 {proc.returncode}，详见终端及该目录报告"
        else:
            errors.pop(name, None)
        save(errors_file, errors)
        print(summarize(root), flush=True)
        report = path / "report.json"
        if (
            proc.returncode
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
            sub.add_argument("--gpu", required=True)
        if name == "load":
            for fruit in BUNDLES:
                sub.add_argument("--" + fruit, choices=("warp", "taichi"))
    args = p.parse_args()
    if args.action == "load" and not (args.cucumber or args.avocado):
        p.error("Specify the human choice with --cucumber or --avocado")
    sys.exit(run(args))
