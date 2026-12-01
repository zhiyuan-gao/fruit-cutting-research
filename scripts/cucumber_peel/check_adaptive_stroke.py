"""Inject an inversion at segment boundaries to exercise the production retry driver."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
            if n == 2 and fail_fine:
                end, status, failure = 800, "partial", "material_inversion"
            elif n == 2:
                (work / "state-1000.npz").touch()
            dump(
                work / "result.json",
                dict(status=status, failure=failure, failure_kind=failure, completed_intervals=end),
            )
            dump(work / "physics-process.json", dict(wall_s=1, exit_code=0))

        with patch("adaptive_stroke.subprocess.run", side_effect=solver):
            if fail_fine:
                try:
                    run(case)
                except RuntimeError as err:
                    assert "inversion" in str(err)
                else:
                    raise AssertionError("Accepted a failure at the smaller timestep")
                assert seen == expected[:2] and not (case / "result.json").exists()
            else:
                run(case)
                assert seen == expected
                assert json.loads((case / "result.json").read_text())["status"] == "complete"
                run(case)
                assert seen == expected


if __name__ == "__main__":
    check(False)
    check(True)
    print("Checkpoint retry, normal-step recovery, restart, and repeat-failure checks passed")
