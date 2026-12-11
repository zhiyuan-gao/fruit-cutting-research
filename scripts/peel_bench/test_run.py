"""Protect throughput rankings and the comparison of cut outcomes."""

import argparse
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from .run import load_memory_need, replay_differences, summarize
from .full import differing_bonds, full_stroke
from . import review
from unittest.mock import patch
from scripts.peel_pipeline.common import read, save


class BenchTests(unittest.TestCase):
    def test_single_benchmark_expects_one_backend(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.peel_bench.run",
                "load",
                "unused-input",
                "unused-out",
                "--gpu",
                "0",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("review load", proc.stderr)

    def test_load_only_defaults_to_both_and_can_repeat_a_single_combination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argparse.Namespace(
                action="load",
                gpu="0",
                output=root,
                cucumber=None,
                avocado=None,
                steps=None,
                repeats=None,
            )
            # Even without any preceding short or full reports, dispatch the full matrix.
            with patch.object(
                review.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 1),
            ) as runner:
                self.assertEqual(review.run(args), 1)
                commands = [call.args[0] for call in runner.call_args_list]
                self.assertEqual(
                    [(Path(c[4]).name, c[c.index("--backend") + 1]) for c in commands],
                    [
                        ("cucumber", "warp"),
                        ("cucumber", "taichi"),
                        ("avocado", "warp"),
                        ("avocado", "taichi"),
                    ],
                )
                self.assertTrue(
                    all(
                        "--comparison" not in c
                        and "--steps" not in c
                        and "--repeats" not in c
                        for c in commands
                    )
                )
                runner.reset_mock()
                args.avocado = "warp"
                args.steps, args.repeats = 4, 1
                review.run(args)
                command = runner.call_args.args[0]
                self.assertEqual(runner.call_count, 1)
                self.assertEqual(Path(command[5]).name, "load-avocado-warp")
                self.assertEqual(command[command.index("--steps") + 1], "4")
                self.assertEqual(command[command.index("--repeats") + 1], "1")

    def test_multi_gpu_groups_overlap_and_report_elapsed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            barrier = threading.Barrier(2)
            assignments = {}

            def fake(command, cwd):
                out = Path(command[5])
                gpu = command[command.index("--gpu") + 1]
                backend = command[command.index("--backend") + 1]
                assignments[out.name] = gpu
                barrier.wait(timeout=5)
                out.mkdir()
                save(
                    out / "report.json",
                    dict(
                        mode="load",
                        uuid=gpu,
                        levels=[1, 2, 4],
                        repeats=1,
                        selection={"backend": backend},
                        all_trials_ok=True,
                        trials=[
                            dict(
                                backend=backend + "-coupled",
                                count=n,
                                directory=str(n),
                                status="ok",
                                wall_s=n + 2,
                                aggregate_sim_s_per_wall_s=0.1,
                            )
                            for n in (1, 2, 4)
                        ],
                    ),
                )
                return subprocess.CompletedProcess(command, 0)

            args = argparse.Namespace(action="load", output=root, gpus=["0", "1"])
            with (
                patch.object(
                    review, "gpu_values", side_effect=lambda g, _: ["GPU-" + g]
                ),
                patch.object(review.subprocess, "run", side_effect=fake),
            ):
                self.assertEqual(review.run(args), 0)
            self.assertEqual(
                assignments,
                {
                    "load-cucumber-warp": "GPU-0",
                    "load-cucumber-taichi": "GPU-1",
                    "load-avocado-warp": "GPU-0",
                    "load-avocado-taichi": "GPU-1",
                },
            )
            self.assertIn(
                "| 黄瓜 | warp | 4 | 1/1 | 6.0 | 6.0 |",
                (root / "summary.md").read_text(),
            )

    def test_eight_card_load_splits_levels_without_duplicating_trials(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            barrier = threading.Barrier(8)
            assignments = {}

            def fake(command, cwd):
                out = Path(command[5])
                gpu = command[command.index("--gpu") + 1]
                levels = list(map(int, command[command.index("--levels") + 1 :]))
                backend = command[command.index("--backend") + 1]
                fruit = Path(command[4]).name
                assignments[gpu] = (fruit, backend, levels)
                barrier.wait(timeout=5)
                out.mkdir()
                save(
                    out / "report.json",
                    dict(
                        mode="load",
                        uuid=gpu,
                        levels=levels,
                        repeats=3,
                        selection={"backend": backend},
                        all_trials_ok=True,
                        trials=[],
                    ),
                )
                return subprocess.CompletedProcess(command, 0)

            args = argparse.Namespace(
                action="load", output=root, gpus=list(map(str, range(8)))
            )
            with (
                patch.object(
                    review, "gpu_values", side_effect=lambda g, _: ["GPU-" + g]
                ),
                patch.object(review.subprocess, "run", side_effect=fake),
            ):
                self.assertEqual(review.run(args), 0)
            combos = [
                ("cucumber", "warp"),
                ("cucumber", "taichi"),
                ("avocado", "warp"),
                ("avocado", "taichi"),
            ]
            for i, combo in enumerate(combos):
                self.assertEqual(assignments[f"GPU-{i}"], (*combo, [1, 2]))
                self.assertEqual(assignments[f"GPU-{i + 4}"], (*combo, [4]))
            stages = read(root / "summary.json")["stages"].values()
            self.assertEqual(sum(r["repeats"] * len(r["levels"]) for r in stages), 36)
            self.assertIn("GPU-7", (root / "summary.md").read_text())

    def test_review_runs_remaining_work_after_failure_and_preserves_partial_metrics(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = []

            def fake(command, cwd):
                mode, fixture, out = command[3:6]
                jobs.append(command)
                out = Path(out)
                out.mkdir()
                if len(jobs) == 1:
                    return subprocess.CompletedProcess(command, 1)
                info = dict(
                    contact_span_mm=221.0,
                    natural_strip_mm=210.0,
                    attempts=2,
                    flags=["test flag"],
                )
                row = dict(
                    backend="warp-full",
                    directory="trial",
                    count=1,
                    status="review",
                    wall_s=3100.123,
                    worker_metrics=[info],
                )
                load = {}
                if mode == "load":
                    backend = command[command.index("--backend") + 1]
                    load["selection"] = {"backend": backend}
                save(
                    out / "report.json",
                    dict(
                        **load,
                        mode=mode,
                        model="avocado/fruit-001",
                        levels=[1, 2] if mode == "load" else [1],
                        repeats=1,
                        trials=[row] if mode == "full" else [],
                        all_trials_ok=False,
                    ),
                )
                return subprocess.CompletedProcess(command, 0)

            with patch.object(review.subprocess, "run", side_effect=fake):
                self.assertEqual(
                    review.run(argparse.Namespace(action="test", gpu="0", output=root)),
                    1,
                )
            self.assertEqual(
                [c[3] for c in jobs],
                ["compare", "compare", "full", "full", "load", "load", "load", "load"],
            )
            report = (root / "summary.md").read_text()
            for item in [
                "待复核",
                "test flag",
                "221.0",
                "210.0",
                "3100.1",
                "compare-cucumber",
            ]:
                self.assertIn(item, report)
            self.assertIn(
                "compare-cucumber", read(root / "summary.json")["stage_errors"]
            )
            self.assertEqual(
                [Path(c[5]).name for c in jobs[4:]],
                [
                    "load-cucumber-warp",
                    "load-cucumber-taichi",
                    "load-avocado-warp",
                    "load-avocado-taichi",
                ],
            )
            self.assertTrue(all("--comparison" not in c for c in jobs[4:6]))
            self.assertTrue(
                all(
                    c[c.index("--comparison") + 1]
                    == str(root / "compare-avocado/report.json")
                    for c in jobs[6:]
                )
            )
            self.assertIn("单卡并发测试", report)
            for fruit in ("黄瓜", "牛油果"):
                for backend in ("warp", "taichi"):
                    for n in (1, 2):
                        self.assertIn(f"| {fruit} | {backend} | {n} |", report)

    def test_full_worker_retains_metrics_on_acceptance_and_quality_rejection(self):
        from types import SimpleNamespace
        import os
        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "bundle.json", {"model": "avocado/fruit-001"})

            def simulate(case):
                save(
                    case / "result.json",
                    dict(
                        mpm_backend=os.environ["PEEL_MPM_BACKEND"],
                        valid_sim_s=0.004,
                        solver_s=0.1,
                        cut_bonds=3,
                        min_J=0.6,
                    ),
                )
                save(case / "clock-history.json", {"attempts": [{}]})
                save(
                    case / "stroke-summary.json",
                    dict(
                        longest_connected_removed_rind_mm=51,
                        longest_strip_detached_naturally=True,
                        motor_saturation_fraction=0,
                    ),
                )
                np.savez(
                    case / "controls.npz",
                    wrenches=[[3.0, 4, 0, 0, 0, 0], [0.0, 0, 0, 0, 0, 0]],
                    active_edge_pulp_contacts=[1, 1],
                    executed_trace=[[0.0, 0, 0, 0.2], [0.002, 0, 0, 0.15]],
                )

            for accepted in (False, True):

                def check(case, *, check_restart):
                    self.assertFalse(check_restart)
                    save(
                        case / "physics-validation.json",
                        {"longest_natural_strip_axial_span_mm": 50},
                    )
                    save(
                        case / "physics-audit.json",
                        dict(
                            accepted=accepted,
                            review_flags=[] if accepted else ["test"],
                            quality_warnings=[],
                        ),
                    )
                    if not accepted:
                        raise RuntimeError("test")

                out = root / str(accepted)
                out.mkdir()
                window = SimpleNamespace(
                    begin=lambda: None, end=lambda: None, start=time.monotonic()
                )
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "run": SimpleNamespace(
                                simulate=simulate, check_physics=check
                            )
                        },
                    ),
                    patch.dict(os.environ),
                    patch.object(sys, "path", sys.path.copy()),
                    patch(
                        "scripts.peel_bench.full.materialize",
                        side_effect=lambda *a: (out / "stroke-001/data").mkdir(
                            parents=True
                        ),
                    ),
                    patch("scripts.peel_bench.full.traceback.print_exc"),
                ):
                    full_stroke("warp", root, out, window)
                m = read(out / "metrics.json")
                self.assertEqual(m["status"], "ok" if accepted else "review")
                self.assertAlmostEqual(m["contact_span_mm"], 50)
                self.assertEqual(
                    (
                        m["mpm_backend"],
                        m["force_peak_N"],
                        m["natural_strip_mm"],
                        m["broken_bonds"],
                    ),
                    ("warp", 5, 50, 3),
                )

    def test_full_compares_bond_identity_even_if_counts_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / s for s in ("warp", "taichi")]
            for d, ticks in zip(dirs, [[0, 7, 9], [4, 0, 11]]):
                case = d / "worker-1/stroke-001/data"
                case.mkdir(parents=True)
                np.savez(case / "rollout.npz", break_tick=ticks)
            self.assertEqual(differing_bonds(*dirs), 2)

    def test_resume_only_repeats_failed_full_backend(self):
        from types import SimpleNamespace
        from . import run as bench

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / "bundle.json", {"model": "avocado/fruit-001"})
            args = argparse.Namespace(
                mode="full",
                fixture=root,
                output=root / "full",
                gpu="0",
                warmup=5,
                steps=None,
                levels=[1],
                repeats=1,
                reserve_gpu_mib=0,
                reserve_ram_mib=0,
                resume=True,
                backend=None,
                comparison=None,
            )
            calls = []

            def measure(args, folder, backend, count, gpu):
                calls.append(backend)
                case = folder / "worker-1/stroke-001/data"
                case.mkdir(parents=True)
                failed = len(calls) == 1
                if not failed:
                    np.savez(case / "rollout.npz", break_tick=[1, 0])
                return dict(
                    directory=folder.name,
                    backend=backend,
                    count=count,
                    status="failed" if failed else "ok",
                    baseline_gpu_MiB=0,
                    peak_device_used_MiB=None,
                    peak_process_tree_RSS_MiB=100,
                    wall_s=10,
                )

            def gpu_values(gpu, fields):
                return (
                    ["GPU-for-test", "H800", "1", "80000", "9.0", "Default"]
                    if fields.startswith("uuid")
                    else ["80000"]
                )

            with (
                patch.object(bench, "measure", side_effect=measure),
                patch.object(bench, "gpu_values", side_effect=gpu_values),
                patch.object(bench.subprocess, "check_output", return_value=""),
                patch.dict(
                    sys.modules,
                    {"prepare": SimpleNamespace(install_scene_assets=lambda: None)},
                ),
                patch.object(sys, "path", sys.path.copy()),
            ):
                self.assertFalse(bench.run(args))
                self.assertTrue(bench.run(args))
                self.assertTrue(bench.run(args))
            self.assertEqual(calls, ["warp-full", "taichi-full", "warp-full"])
            report = read(args.output / "report.json")
            self.assertEqual(len(report["previous_trials"]), 1)
            self.assertEqual(
                report["output_differences"], [{"differing_bond_states": 0}]
            )
            self.assertNotIn("selection", report)

    def test_load_budget_covers_history_and_grows_with_target_gpu_samples(self):
        short = dict(
            count=1,
            baseline_gpu_MiB=800,
            peak_device_used_MiB=2500,
            peak_process_tree_RSS_MiB=2400,
        )
        self.assertEqual(load_memory_need("cucumber", 1, []), (7168, 0))
        self.assertEqual(load_memory_need("cucumber", 2, [short]), (14336, 4800))
        self.assertEqual(load_memory_need("avocado", 2, [short]), (16384, 4800))
        expensive = dict(
            count=2,
            baseline_gpu_MiB=800,
            peak_device_used_MiB=18800,
            peak_process_tree_RSS_MiB=6000,
        )
        self.assertEqual(
            load_memory_need("avocado", 2, [short, expensive]), (18000, 6000)
        )

    def test_only_complete_repeated_levels_rank_by_total_throughput(self):
        def row(n, rate):
            return dict(
                backend="coupled",
                count=n,
                aggregate_sim_s_per_wall_s=rate,
                peak_device_used_MiB=1000 * n,
                wall_s=n + 1,
                status="ok",
            )

        rows = [
            row(1, 2),
            row(1, 4),
            row(2, 3.8),
            row(2, 4.2),
            row(4, 8),
            dict(count=4, backend="coupled", status="failed"),
            row(8, 9),
        ]
        summary = summarize(rows, 2)
        self.assertEqual(
            [(r["count"], r["median_sim_s_per_wall_s"]) for r in summary],
            [(1, 3), (2, 4)],
        )

    def test_report_distinguishes_force_error_and_cut_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp) / s for s in ("warp", "taichi")]
            for folder, last_position, broken, force in [
                (a, 0, False, 0.0),
                (b, 0.001, True, 2.0),
            ]:
                (folder / "worker-1").mkdir(parents=True)
                np.savez(
                    folder / "worker-1/physics.npz",
                    position=[[0, 0, last_position]],
                    broken=[True, broken],
                    wrench=[[force, 0, 0, 0, 0, 0]],
                )
            diff = replay_differences(a, b)
            self.assertEqual(diff["differing_bond_states"], 1)
            self.assertEqual(diff["force_vector_rms_difference_N"], 2)
            self.assertAlmostEqual(diff["position_max_mm"], 1)
