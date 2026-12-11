"""Collect successive strokes on the same fruit, publishing only verified per-stroke data."""

from pathlib import Path
import argparse
import json, os, sys, subprocess, fcntl
from itertools import count
from math import degrees

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
modules = ROOT / "scripts/cucumber_peel"
sys.path[:0] = [str(modules), str(ROOT / "src")]
from run import deferred
from adaptive_stroke import run
from pause_collection import check as check_pause, record, CollectionPaused


def archive_inverted_lane(case, previous, error):
    """Keep terminal inversion trials separate from the accepted material lineage."""
    if not str(error).startswith(
        ("Stroke stopped at ", "Material inversion before withdrawal:")
    ):
        return False
    history = json.loads((case / "clock-history.json").read_text())["attempts"]
    last = history[-1]
    attempt = case / "clock-attempts" / f"{last['attempt']:03d}" / "data"
    result = json.loads((attempt / "result.json").read_text())
    cfg = json.loads((case / "config.json").read_text())
    if (
        result.get("failure_kind") != "material_inversion"
        or result["status"] != "partial"
        or last["step_us"] != cfg["dt_s"] * 1e6 / 4
        or (case / "result.json").exists()
    ):
        return False
    first = cfg["stroke_id"] == 1
    if first:
        angle_deg = int(round(cfg.get("cut_meridian_deg", 0.0))) % 360
    else:
        if not json.loads((previous / ("physics-audit.json" if deferred() else "recording-audit.json")).read_text())["accepted"]:
            return False
        angle_deg = round(degrees(cfg["fruit_angle_rad"]))
    name = f"{case.parent.name}-angle-{angle_deg:03d}"
    output = case.parent.parent
    archive = output / f"rejected-{name}"
    if archive.exists():
        raise FileExistsError(archive)
    if first:
        from retry_first import prepare

        pending = output / ".first-retry-ready"
        if not pending.exists():
            prepare(case, pending)
        pending_cfg = json.loads((pending / "data/config.json").read_text())
        if (
            pending_cfg["reference_asset_sha256"] != cfg["reference_asset_sha256"]
            or pending_cfg["cut_meridian_deg"] == cfg.get("cut_meridian_deg", 0.0)
            or not json.loads((pending / "unloaded-check.json").read_text())["passed"]
        ):
            raise ValueError("Unexpected staged first route")
    # Keep relative asset references valid at the same directory depth.
    # The existing recording audit indexes rejected physics through diagnostics/.
    link = output / "diagnostics" / name
    link.parent.mkdir(exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(Path("..") / archive.name, target_is_directory=True)
    if link.resolve() != archive.resolve():
        raise ValueError(f"Unexpected diagnostics link: {link}")
    case.parent.rename(archive)
    if first:
        try:
            pending.rename(case.parent)
        except OSError:
            archive.rename(case.parent)
            raise
    print(f"Archived {name} after exhausting inversion retries.", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--after", type=Path, help="Preceding collection whose target must be verified"
    )
    parser.add_argument("--strokes", type=int, help="Stop after this many accepted strokes")
    parser.add_argument("--resume", action="store_true", help="Acknowledge this collection's pause")
    args = parser.parse_args()
    if args.strokes is not None and args.strokes < 1:
        parser.error("--strokes must be positive")
    out = args.out.resolve()
    os.environ["PEEL_COLLECTION"] = str(out)
    guard = (out / "collection.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume:
        (out / "pause-request.json").unlink(missing_ok=True)
        (out / "pause-status.json").unlink(missing_ok=True)
    pending = out / ".first-retry-ready"
    if pending.exists() and not (out / "stroke-001").exists():
        check_pause()
        if not json.loads((pending / "unloaded-check.json").read_text())["passed"]:
            raise ValueError("Staged first route has no passing unloaded check")
        pending.rename(out / "stroke-001")
    if args.after is not None:
        from handoff import wait_for

        wait_for(args.after.resolve(), out)
    index = out / ("physics-collection.json" if deferred() else "collection.json")
    published = json.loads(index.read_text()) if index.is_file() else {}
    rows = published.get("strokes", [])
    if rows:
        last = out / f"stroke-{rows[-1]['stroke']:03d}" / "data"
        if (
            not (last / ("physics-validation.json" if deferred() else "validation.json")).is_file()
            or not json.loads((last / ("physics-audit.json" if deferred() else "recording-audit.json")).read_text())["accepted"]
        ):
            raise ValueError(
                "Published stroke missing its validation or acceptance record"
            )
        if published["reached"] or (args.strokes and len(rows) >= args.strokes):
            return
    for i in count(rows[-1]["stroke"] + 1 if rows else 1):
        check_pause()
        case = out / f"stroke-{i:03d}" / "data"
        previous = out / f"stroke-{i - 1:03d}" / "data"
        while True:
            check_pause()
            if i > 1 and not case.exists():
                subprocess.run(
                    [sys.executable, str(HERE / "next.py"), str(previous), str(case)],
                    check=True,
                )
            try:
                run(case)
                break
            except RuntimeError as err:
                if not archive_inverted_lane(case, previous, err):
                    raise
        subprocess.run([sys.executable, str(HERE / "finish.py"), str(case)], check=True)
        summary = json.loads((case / "stroke-summary.json").read_text())
        if summary["coverage_middle"] >= 0.80 or i == args.strokes:
            return


if __name__ == "__main__":
    try:
        main()
    except CollectionPaused:
        record(os.environ["PEEL_COLLECTION"])
