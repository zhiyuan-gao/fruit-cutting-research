"""Inject an inversion at segment boundaries to exercise the production retry driver."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np

from adaptive_stroke import run
from material import dump


def check(fail_fine):
    with TemporaryDirectory() as tmp:
        case = Path(tmp) / "stroke" / "data"
        case.mkdir(parents=True)
        dump(case / "config.json", dict(dt_s=0.000004, control_s=0.002, intervals=1500))
        (case.parent / "reference.npz").touch()
        expected = [(0, 1, None), (500, 2, 1000), (1000, 1, None), (1000, 2, 1500)]
        seen = []

        def solver(argv, **kwargs):
            work = Path(argv[5])
            start, factor = map(int, argv[7:9])
            stop = int(argv[9]) if len(argv) > 9 else None
            seen.append((start, factor, stop))
            n = len(seen)
            end, status, failure = [
                (700, "partial", "material_inversion"),
                (1000, "checkpoint", None),
                (1000, "partial", "material_inversion"),
                (1500, "complete", None),
            ][n - 1]
            if n == 1:
                (work / "state-500.npz").touch()
            if n in (2, 3) and fail_fine:
                end, status, failure = 800, "partial", "material_inversion"
                np.savez(work / "controls.npz", phase=["peel"])
            elif n == 2:
                (work / "state-1000.npz").touch()
            dump(
                work / "result.json",
                dict(status=status, failure=failure, failure_kind=failure, completed_intervals=end),
            )
            dump(work / "physics-process.json", dict(wall_s=1, exit_code=0))

        with patch("run.render"), patch("adaptive_stroke.subprocess.run", side_effect=solver):
            if fail_fine:
                try:
                    run(case)
                except RuntimeError as err:
                    assert "inversion" in str(err)
                else:
                    raise AssertionError("Accepted a failure at the smaller timestep")
                assert seen == expected[:2] + [(500, 4, 1000)]
                assert not (case / "result.json").exists()
            else:
                run(case)
                assert seen == expected
                assert json.loads((case / "result.json").read_text())["status"] == "complete"
                run(case)
                assert seen == expected


def check_load_recovery():
    with TemporaryDirectory() as tmp:
        case = Path(tmp) / "stroke" / "data"
        case.mkdir(parents=True)
        dump(
            case / "config.json",
            dict(dt_s=4e-6, control_s=0.002, intervals=2500, load_feedback=True),
        )
        (case.parent / "reference.npz").touch()
        observed = []

        def solver(argv, **kwargs):
            work = Path(argv[5])
            config = json.loads((work / "config.json").read_text())
            mode = (config.get("flatten_under_load", False), config.get("balance_rake", False))
            observed.append((int(argv[7]), mode))
            start = int(argv[7])
            for step, force in [(start + 500, 60), (start + 1000, 170)]:
                np.savez(
                    work / f"state-{step}.npz",
                    wrench=[0, force, 0, 0, 0, 0],
                    controller=json.dumps({"feed_state": {"lag": 0.0002, "rate": 1.0}}),
                )
            complete = len(observed) == 3
            dump(
                work / "result.json",
                dict(
                    status="complete" if complete else "partial",
                    completed_intervals=2500 if complete else start + 1100,
                    failure=None if complete else "mechanical feed stalled",
                ),
            )
            dump(work / "physics-process.json", dict(wall_s=1, exit_code=0))

        with patch("run.render"), patch("adaptive_stroke.subprocess.run", side_effect=solver):
            run(case)
            run(case)
        assert observed == [(0, (False, False)), (1000, (True, False)), (1500, (True, True))]


if __name__ == "__main__":
    check(False)
    check(True)
    check_load_recovery()
    print("Inversion, normal clock, saved prefix and load-feedback retry checks passed")
