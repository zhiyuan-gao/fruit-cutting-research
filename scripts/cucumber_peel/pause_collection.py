"""Cooperative cutoff for a single collection. The solver flushes its last valid interval."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as pending:
        json.dump(value, pending, indent=2)
        pending.write("\n")
    os.replace(pending.name, path)


def requested():
    folder = os.environ.get("PEEL_COLLECTION")
    if folder and (Path(folder) / "pause-request.json").exists():
        return True
    when = os.environ.get("PEEL_DEADLINE")
    return bool(when and datetime.now(timezone.utc) >= datetime.fromisoformat(when))


class CollectionPaused(Exception):
    pass


def check():
    if requested():
        raise CollectionPaused("Collection deadline reached")


def record(output, *, request=False):
    output = Path(output)
    if not output.is_dir():
        raise ValueError(f"No existing collection to pause: {output}")
    index = output / "collection.json"
    if (output / "physics-collection.json").is_file() and (not index.is_file() or os.environ.get("PEEL_DEFER_RENDER") == "1"):
        index = output / "physics-collection.json"
    collection = json.loads(index.read_text()) if index.exists() else {}
    if collection.get("reached"):
        return
    now = datetime.now().astimezone().isoformat()
    marker = output / "pause-request.json"
    if not marker.exists():
        write_json(marker, {"requested_at": now})
    summary = output / "pause-status.json"
    if request and summary.is_file() and json.loads(summary.read_text()).get("phase") == "saved_and_stopped":
        return
    completed = collection.get("strokes", [])
    data = output / f"stroke-{len(completed)+1:03d}" / "data"
    attempts = sorted(data.glob("clock-attempts/*/data"))
    latest = attempts[-1] if attempts else None
    status = {}
    if latest:
        result = latest / "result.json"
        if result.exists():
            status = json.loads(result.read_text())
        states = sorted(latest.glob("state-*.npz"), key=lambda p: int(p.stem.split("-")[1]))
    else:
        states = []
    write_json(summary, dict(
        recorded_at=now, phase="stop_requested" if request else "saved_and_stopped",
        accepted_strokes=len(completed),
        middle_coverage=completed[-1]["middle_coverage"] if completed else 0.0,
        current_stroke=str(data.relative_to(output)) if data.is_dir() else None,
        attempt=str(latest.relative_to(output)) if latest else None,
        step=status.get("completed_intervals"),
        physical_time_s=status.get("valid_sim_s"),
        latest_checkpoint=str(states[-1].relative_to(output)) if states else None,
        recorded_result=status.get("status")
    ))


if __name__ == "__main__":
    import sys
    record(sys.argv[1], request=True)
