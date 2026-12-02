"""Measure Panda tracking in air and the response to known world-frame tool loads."""

import argparse
import json
from pathlib import Path
import numpy as np
from arm import Arm, DT, WORLD


def check(case):
    a = Arm(case)
    checks = []
    try:
        for wrench in ([3.0, 0, 0, 0, 0, 0], [0, 0, -3.0, 0, 0, 0], [0, 0, 0, 0, 0.3, 0]):
            a.conn.send(("probe", (a.ref[0], np.array(wrench))))
            qdd, m, tau = map(np.asarray, a.read())
            actual = m @ qdd
            error = np.linalg.norm(actual - tau) / np.linalg.norm(tau)
            checks.append(
                dict(
                    world_wrench=wrench,
                    expected_joint_Nm=tau.tolist(),
                    inferred_joint_Nm=actual.tolist(),
                    relative_error=error,
                )
            )
            if error > 0.08:
                raise ValueError(f"Incorrect tool wrench response: {checks[-1]}")
        a.reset(a.ref[0], np.zeros(7), 0.0)
        errors = []
        orient = []
        speeds = []
        maximum_fk = 0.0
        for i in range(1, len(a.ref)):
            tip, rot = a.step(i, 0.0, np.zeros(6))
            np.testing.assert_allclose(a.clock, i * DT, rtol=0, atol=1e-10)
            for channel in (a.sub_cmd, a.sub_applied, a.sub_measured):
                assert channel.shape == (4, 7) and np.isfinite(channel).all()
            np.testing.assert_allclose(a.sub_applied, np.clip(a.sub_cmd, -a.limit, a.limit), rtol=1e-6, atol=1e-6)
            measured, _ = a.panda.geometry(a.q)
            maximum_fk = max(
                maximum_fk, np.linalg.norm(measured[:3, 3] - (a.origin + WORLD.apply(tip)))
            )
            errors.append(np.linalg.norm(tip - a.target[i]))
            orient.append((rot.inv() * a.rot[i]).magnitude())
            speeds.append(a.peak_ratio)
        report = dict(
            load_checks=checks,
            verified_torque_samples_per_interval=4,
            verified_robot_dt_s=DT / 4,
            air_duration_s=(len(a.ref) - 1) * DT,
            air_peak_tip_error_mm=1000 * max(errors),
            air_peak_angle_deg=np.rad2deg(max(orient)),
            air_peak_velocity_ratio=max(speeds),
            peak_fk_difference_mm=1000 * maximum_fk,
        )
        print(json.dumps(report), flush=True)
        if max(errors) > 0.002 or max(speeds) > 1.01 or maximum_fk > 2e-6:
            raise ValueError("Air tracking outside tolerance")
        (case / "robot-check.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        a.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    check(parser.parse_args().case)
