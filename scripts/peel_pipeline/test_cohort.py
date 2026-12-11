"""Offline tests for selection, dataset export and Franka observations."""

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from .cohort import TARGETS, finalize, plan, review, roster
from .collect import execute
from .common import read, save


class CohortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inputs(self, category, n, goal, per_model):
        root = self.root
        targets = root / "targets.json"
        devices = root / "devices.json"
        save(devices, dict(gpus=[dict(uuid="GPU-test", kit_index=0)]))
        models = {}
        for i in range(n):
            key = f"fruit-{i:03}"
            model = f"{category}/{key}"
            instance = f"{category}-{key}"
            geometry = hashlib.sha256(model.encode()).hexdigest()
            models[key] = geometry
            b = root / "bundles" / model
            b.mkdir(parents=True)
            save(
                b / "bundle.json",
                dict(model=model, files={"asset/fruit.usdz": geometry}),
            )
            out = root / "runs" / instance
            out.mkdir(parents=True)
            save(
                out / "job.json",
                dict(model=model, instance=instance, geometry_sha256=geometry),
            )
            rows = []
            for stroke in range(1, per_model + 1):
                data = f"stroke-{stroke:03}/data"
                case = out / data
                case.mkdir(parents=True)
                save(
                    case / "config.json",
                    dict(
                        fruit=category,
                        fruit_id=key,
                        stroke_id=stroke,
                        fruit_usdz_sha256=geometry,
                    ),
                )
                save(case / "recording-audit.json", dict(accepted=True))
                save(case / "training.json", dict(status="ready"))
                row = dict(stroke=stroke, data=data, video=data + "/demo.mp4")
                for field, file in (
                    ("training", "training.npz"),
                    ("rgbd", "rgbd.npz"),
                    ("video", "demo.mp4"),
                    ("joint_torques", "joint-torques.npz"),
                    ("audit", "recording-audit.json"),
                ):
                    row[field] = data + "/" + file
                    (case / file).touch()
                rows.append(row)
            save(out / "collection.json", dict(strokes=rows, reached=True))
            save(out / "dataset.json", dict(strokes=rows))
        save(
            targets,
            dict(
                categories={
                    category: dict(
                        models=models, models_to_collect=n, strokes_to_select=goal
                    )
                }
            ),
        )
        return targets, devices

    def test_whole_fruits_then_manual_selection(self):
        for category, models, quota in (("cucumber", 8, 50), ("avocado", 15, 100)):
            targets, devices = self.inputs(category, models, quota, 11)
            dest = self.root / (category + "-jobs.json")
            plan(targets, category, self.root / "bundles", devices, dest)
            jobs = read(dest)["jobs"]
            self.assertEqual(len(jobs), models)
            self.assertTrue(all("strokes" not in job for job in jobs))
            sheet, chosen = (
                self.root / (category + "-review.json"),
                self.root / (category + "-selected.json"),
            )
            review(targets, category, self.root / "runs", sheet)
            data = read(sheet)
            rows = data["strokes"]
            self.assertEqual(len(rows), models * 11)
            self.assertFalse(any(row["selected"] for row in rows))
            with self.assertRaises(FileExistsError):
                review(targets, category, self.root / "runs", sheet)
            with self.assertRaisesRegex(ValueError, "manually selected 0"):
                finalize(targets, sheet, chosen)
            for row in rows[-quota:]:
                row["selected"] = True
            save(sheet, data)
            finalize(targets, sheet, chosen)
            actual = {
                (r["instance"], s)
                for r in read(chosen)["collections"]
                for s in r["strokes"]
            }
            self.assertEqual(
                actual, {(r["instance"], r["stroke"]) for r in rows[-quota:]}
            )
            rows[0] = rows[1]
            save(sheet, data)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                finalize(targets, sheet, self.root / "bad-selection.json")
            out = self.root / "runs" / jobs[0]["instance"]
            progress = read(out / "collection.json")
            progress["reached"] = False
            save(out / "collection.json", progress)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                review(
                    targets, category, self.root / "runs", self.root / "partial.json"
                )

    def test_each_species_dispatches_its_whole_fruit_collector(self):
        (self.root / ".cache").mkdir()
        runs = self.root / "launched"
        runs.mkdir()
        for category in ("cucumber", "avocado"):
            targets, devices = self.inputs(category, 1, 1, 1)
            manifest = self.root / (category + "-jobs.json")
            plan(targets, category, self.root / "bundles", devices, manifest)
            (job,) = read(manifest)["jobs"]
            with (
                patch("scripts.peel_pipeline.collect.ROOT", self.root),
                patch("scripts.peel_pipeline.collect.materialize"),
                patch(
                    "scripts.peel_pipeline.collect.finished", side_effect=[False, True]
                ),
                patch("scripts.peel_pipeline.collect.subprocess.run") as launch,
            ):
                status = execute(
                    job, read(devices)["gpus"][0], runs, self.root, False, False
                )
            self.assertEqual(status, "complete")
            argv = launch.call_args.args[0]
            self.assertNotIn("--strokes", argv)
            if category == "cucumber":
                self.assertIn("--until-coverage", argv)
                self.assertIn("--use-prepared", argv)
            else:
                self.assertTrue(argv[1].endswith("scripts/avocado_peel/collect.py"))

    def test_geometry_identity_and_pending_models(self):
        t, d = self.inputs("avocado", 2, 1, 1)
        cfg = read(t)
        target = cfg["categories"]["avocado"]
        target["models_to_collect"] = 3
        save(t, cfg)
        with self.assertRaisesRegex(ValueError, "2/3"):
            plan(t, "avocado", self.root / "bundles", d, self.root / "jobs.json")
        target["models"]["alias"] = next(iter(target["models"].values()))
        save(t, cfg)
        with self.assertRaisesRegex(ValueError, "repeated geometry"):
            roster(t, "avocado")
        ref = read(TARGETS)["categories"]
        self.assertEqual(
            (ref["cucumber"]["strokes_to_select"], ref["avocado"]["strokes_to_select"]),
            (50, 100),
        )
        self.assertEqual(
            (ref["cucumber"]["models_to_collect"], ref["avocado"]["models_to_collect"]),
            (8, 15),
        )
