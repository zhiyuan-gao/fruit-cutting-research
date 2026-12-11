"""Protect throughput rankings and the comparison of cut outcomes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .run import choose_backend, load_memory_need, replay_differences, summarize


class BenchTests(unittest.TestCase):
    def test_load_uses_faster_coupled_backend_for_the_same_gpu_and_fixture(self):
        target = dict(
            uuid="GPU-local", fixture_sha256="avocado", driver="1", versions={}
        )
        for warp, taichi, winner in [
            (4, 2, "warp"),
            (2, 4, "taichi"),
            (3, 3, "taichi"),
        ]:
            trials = [
                dict(
                    backend=backend + "-coupled",
                    count=1,
                    status="ok",
                    aggregate_sim_s_per_wall_s=rate,
                )
                for backend, rates in [
                    ("warp", [warp, warp, 90]),
                    ("taichi", [taichi] * 3),
                ]
                for rate in rates
            ]
            report = dict(
                target, mode="compare", complete=True, repeats=3, trials=trials
            )
            self.assertEqual(choose_backend(report, target)["backend"], winner)
        for override in [
            {"mode": "replay"},
            {"mode": "transfer"},
            {"complete": False},
            {"fixture_sha256": "cucumber"},
            {"uuid": "GPU-other"},
            {"repeats": 4},
            {"trials": [dict(trials[0], status="failed"), *trials[1:]]},
            {
                "trials": [
                    dict(trials[0], aggregate_sim_s_per_wall_s=float("nan")),
                    *trials[1:],
                ]
            },
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                choose_backend(report | override, target)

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
