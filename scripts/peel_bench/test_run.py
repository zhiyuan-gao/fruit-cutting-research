"""Protect throughput rankings and the comparison of cut outcomes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from .run import replay_differences, summarize


class BenchTests(unittest.TestCase):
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
