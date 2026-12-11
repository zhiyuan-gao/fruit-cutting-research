"""Regression tests for deployment, failure isolation and two-stage publication."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .common import read, save, sha
from .collect import (
    compatible_hardware,
    dispatch,
    physics_finished,
    finished,
    materialize,
    INPUTS,
)


class SplitCollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_hopper_can_compute_and_cannot_take_rtx_job(self):
        gpu = {"uuid": "GPU-123"}
        inventory = {"GPU-123": "NVIDIA H800 SXM5"}
        compatible_hardware([gpu], inventory, True)
        with self.assertRaisesRegex(ValueError, "RT cores"):
            compatible_hardware([gpu], inventory, False)

    def test_failure_does_not_stop_next_fruit(self):
        p = self.root / "jobs.json"
        jobs = [dict(instance=k, model="avocado/" + k, bundle=k) for k in ("a", "b")]
        save(p, dict(gpus=[dict(uuid="GPU-123")], jobs=jobs))
        with (
            patch("subprocess.check_output", return_value="GPU-123, NVIDIA H800\n"),
            patch(
                "scripts.peel_pipeline.collect.execute",
                side_effect=[ValueError("incomplete input"), "physics_complete"],
            ) as execute,
        ):
            with self.assertRaisesRegex(RuntimeError, "incomplete input"):
                dispatch(p, self.root / "runs", defer_render=True)
        self.assertEqual(execute.call_count, 2)
        statuses = self.root / "runs/.status"
        self.assertEqual(read(statuses / "a.json")["status"], "failed")
        self.assertEqual(read(statuses / "b.json")["status"], "physics_complete")

    def test_physics_is_independent_of_camera_publication(self):
        p = self.root / "stroke-001/data"
        p.mkdir(parents=True)
        for key in [
            "physics-validation.json",
            "joint-torques.npz",
            "rollout.npz",
            "material-end.npz",
            "cleanup.npz",
            "controls.npz",
        ]:
            (p / key).touch()
        save(p / "physics-audit.json", dict(accepted=True))
        save(
            self.root / "physics-collection.json",
            dict(strokes=[dict(stroke=1)], reached=True),
        )
        self.assertTrue(physics_finished(self.root, None))
        self.assertFalse(finished(self.root, None))
        (p / "controls.npz").unlink()
        self.assertFalse(physics_finished(self.root, None))

    def test_corrupt_bundle_can_be_repaired_and_retried(self):
        bundle = self.root / "bundle"
        for name in (
            *INPUTS,
            "shell-check.json",
            "data/surface.npz",
            "asset/fruit.usdz",
        ):
            dest = bundle / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"fixture")
        (self.root / "tool.usdc").write_bytes(b"tool")
        cfg = dict(
            fruit="cucumber",
            cucumber_id="c",
            stroke_id=1,
            tool_asset="tool.usdc",
            fruit_usdz_sha256=sha(bundle / "asset/fruit.usdz"),
        )
        save(bundle / "data/config.json", cfg)
        save(
            bundle / "derived-inputs.json",
            dict(tool_asset_sha256=sha(self.root / "tool.usdc")),
        )
        files = {
            str(f.relative_to(bundle)): sha(f) for f in bundle.rglob("*") if f.is_file()
        }
        save(bundle / "bundle.json", dict(model="cucumber/c", files=files))
        (bundle / "data/stroke.npz").write_bytes(b"truncated")
        output = self.root / "moved" / "runs" / "c"
        output.mkdir(parents=True)
        with patch("scripts.peel_pipeline.collect.ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                materialize(bundle, output, "cucumber/c")
            self.assertFalse((output / "stroke-001").exists())
            (bundle / "data/stroke.npz").write_bytes(b"fixture")
            materialize(bundle, output, "cucumber/c")
            materialize(bundle, output, "cucumber/c")
        self.assertEqual(
            read(output / "stroke-001/data/config.json")["fruit_sample"], "asset"
        )
        self.assertEqual(sha(output / "asset/fruit.usdz"), cfg["fruit_usdz_sha256"])
