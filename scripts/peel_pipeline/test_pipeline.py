"""Regression tests for the boundaries between collection, images and movement."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .collect import dispatch, execute, export_sources, finished
from .common import read, save


class SchedulerTests(unittest.TestCase):
    def test_pause_completion_and_published_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "a"
            out.mkdir()
            job = dict(instance="a", model="cucumber/cucumber-001", strokes=1)
            save(
                out / "job.json",
                dict(instance="a", model=job["model"], bundle_sha256=None),
            )
            save(out / "pause-request.json", {})
            gpu = dict(uuid="GPU-test", kit_index=0)
            self.assertEqual(execute(job, gpu, root, root, False, False), "paused")
            save(out / "collection.json", dict(reached=False, strokes=[{"stroke": 1}]))
            save(
                out / "dataset.json",
                dict(
                    strokes=[
                        dict(
                            stroke=1,
                            training="a",
                            video="demo.mp4",
                            rgbd="b",
                            joint_torques="torques",
                            audit="audit.json",
                        )
                    ]
                ),
            )
            self.assertFalse(finished(out, 1))
            for f in ["a", "b", "torques"]:
                (out / f).touch()
            save(out / "audit.json", dict(accepted=True))
            self.assertFalse(finished(out, 1))
            (out / "demo.mp4").touch()
            self.assertTrue(finished(out, 1))
            self.assertFalse(finished(out, None))
            self.assertEqual(execute(job, gpu, root, root, False, False), "complete")
            dest = root / "sources.json"
            export_sources(root, dest)
            self.assertEqual(read(dest)["collections"][0]["path"], "a")

    def test_invalid_assignments_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            g = dict(uuid="GPU-test", kit_index=0)
            job = dict(instance="a", model="cucumber/cucumber-001")
            for gpus, jobs in [
                ([g, g], [job]),
                ([g], [job, job]),
                ([g], [dict(job, seed=12)]),
                ([g], [dict(job, model="avocado/fruit-001")]),
            ]:
                save(folder / "jobs.json", dict(gpus=gpus, jobs=jobs))
                with self.assertRaises(ValueError):
                    dispatch(folder / "jobs.json", folder / "jobs")

    def test_two_workers_dispatch_once_per_fruit(self):
        import threading

        barrier = threading.Barrier(2)
        seen = []

        def check(job, gpu, *args):
            seen.append((job["instance"], gpu["uuid"]))
            barrier.wait(timeout=5)
            return "prepared"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpus = [dict(uuid="GPU-" + str(i), kit_index=i) for i in range(2)]
            jobs = [
                dict(
                    instance="c" + str(i),
                    model="cucumber/cucumber-001",
                    bundle="bundle",
                )
                for i in range(2)
            ]
            save(root / "jobs.json", dict(gpus=gpus, jobs=jobs))
            with (
                patch(
                    "subprocess.check_output",
                    return_value="GPU-0, RTX test\nGPU-1, RTX test\n",
                ),
                patch("scripts.peel_pipeline.collect.execute", side_effect=check),
            ):
                dispatch(root / "jobs.json", root / "jobs", True)
            self.assertEqual({name for name, _ in seen}, {"c0", "c1"})
            self.assertEqual({gpu for _, gpu in seen}, {"GPU-0", "GPU-1"})


if __name__ == "__main__":
    unittest.main()
