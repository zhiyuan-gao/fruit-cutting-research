"""Start the next avocado only after the preceding collection has verified its target."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import numpy as np
from material import dump
from pause_collection import check as check_pause


def completed(previous):
    index = previous / "collection.json"
    if not index.is_file():
        return False
    report = json.loads(index.read_text())
    rows = report.get("strokes", [])
    if (
        not rows
        or not report.get("reached")
        or rows[-1]["middle_coverage"] < report["target_middle_coverage"]
    ):
        return False
    last = previous / f"stroke-{rows[-1]['stroke']:03d}" / "data"
    return (
        (last / "validation.json").is_file()
        and json.loads((last / "recording-audit.json").read_text())["accepted"]
        and json.loads((last / "training.json").read_text())["status"] == "ready"
    )


def wait_for(previous, out):
    if previous == out or not (previous / "collection.lock").is_file():
        raise ValueError(f"Invalid preceding collection {previous}")
    status = out / "handoff.json"

    def publish(state, **fields):
        dump(
            status,
            dict(
                state=state,
                previous=previous.name,
                current=out.name,
                updated_at=datetime.now(timezone.utc).isoformat(),
                **fields,
            ),
        )

    publish("waiting_for_verified_target")
    print(
        f"Waiting for {previous.name} to reach its verified coverage target", flush=True
    )
    while True:
        check_pause()
        if completed(previous):
            # The index is published just before the previous collector exits.
            # Wait for it to leave the GPU and recheck the published result.
            with (previous / "collection.lock").open("r") as guard:
                fcntl.flock(guard, fcntl.LOCK_SH)
                if completed(previous):
                    break
        time.sleep(20)
    publish("checking_unloaded_path")
    unloaded(out / "stroke-001" / "data")
    publish("collection_started")
    print(f"{previous.name} verified. Starting {out.name}.", flush=True)


def unloaded(case):
    from arm import Arm
    from prepare import sha

    ref = case.parent / "reference.npz"
    cfg = json.loads((case / "config.json").read_text())
    report = case.parent / "unloaded-check.json"
    inputs = dict(
        reference_sha256=sha(ref),
        plan_sha256=sha(case / "plan.npz"),
        tool_asset=cfg["tool_asset"],
        fruit_sha256=cfg["reference_asset_sha256"],
    )
    if report.is_file():
        saved = json.loads(report.read_text())
        if saved.get("inputs") == inputs and saved["passed"]:
            return
    robot = Arm(case)
    joint_margin = np.minimum(
        robot.q - robot.panda.limits[:, 0], robot.panda.limits[:, 1] - robot.q
    ).min()
    speed_ratio = torque_ratio = position_error = 0.0
    try:
        for i in range(1, len(robot.ref)):
            if i % 100 == 0:
                check_pause()
            pos, _ = robot.step(i, 0.0, np.zeros(6))
            joint_margin = min(
                joint_margin,
                float(
                    np.minimum(
                        robot.q - robot.panda.limits[:, 0],
                        robot.panda.limits[:, 1] - robot.q,
                    ).min()
                ),
            )
            speed_ratio = max(speed_ratio, robot.peak_ratio)
            torque_ratio = max(
                torque_ratio, float((abs(robot.sub_cmd) / robot.limit).max())
            )
            position_error = max(
                position_error, float(np.linalg.norm(pos - robot.target[i]))
            )
    finally:
        robot.close()
    metrics = dict(
        position_margin_deg=float(np.rad2deg(joint_margin)),
        peak_joint_speed_ratio=speed_ratio,
        peak_requested_torque_ratio=torque_ratio,
        max_tip_error_mm=position_error * 1000,
    )
    passed = bool(
        np.isfinite(list(metrics.values())).all()
        and joint_margin > 0
        and speed_ratio <= 1.0
        and torque_ratio < 1.0
    )
    dump(
        report, dict(inputs=inputs, passed=passed, zero_material_wrench=True, **metrics)
    )
    if not passed:
        raise ValueError(f"Unloaded first stroke outside joint limits: {metrics}")
