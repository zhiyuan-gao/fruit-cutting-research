"""Measure, render, and index one completed avocado stroke."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "src")]
from material import evaluate
from peel_quality import measure
from run import render, deferred, check_physics
from collection_report import update


def finish(case):
    report = case / ("physics-audit.json" if deferred() else "recording-audit.json")
    if not report.exists() or not json.loads(report.read_text())["accepted"]:
        evaluate(case)
        measure(case)
        if deferred():
            check_physics(case)
        else:
            render(case)
    update(
        case.parent.parent, json.loads((case / "config.json").read_text())["stroke_id"], physics_only=deferred()
    )


if __name__ == "__main__":
    finish(Path(sys.argv[1]).resolve())
