"""Check synchronized channels and measured-pose command origins in a Franka recording."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from franka_trial import HAND_TO_BLADE_P, HAND_TO_BLADE_R, ORIGIN, WORLD


def check(folder):
    meta = json.loads((folder / "result.json").read_text())
    with np.load(folder / "trajectory.npz") as data:
        s, times = data["signals"], data["time_s"]
        dt = meta["coupling_step_s"]
        np.testing.assert_allclose(times, dt * np.arange(1, len(times) + 1))
        assert list(data["joint_names"]) == [f"panda_joint{i}" for i in range(1, 8)]
        for field in (
            "joint_pos_rad",
            "joint_vel_rad_s",
            "joint_torque_command_Nm",
            "joint_torque_feedback_Nm",
            "joint_position_target_rad",
        ):
            assert (
                data[field].shape == (len(times), 7) and np.isfinite(data[field]).all()
            )
        np.testing.assert_array_equal(times, s[:, 0])
        np.testing.assert_array_equal(data["joint_pos_rad"], s[:, 20:27])
        np.testing.assert_array_equal(data["wrist_wrench_hand_N_Nm"], s[:, 14:20])
        hand = WORLD * Rotation.from_quat(s[:, -4:]) * HAND_TO_BLADE_R.inv()
        force_hand = hand.inv().apply(WORLD.apply(s[:, 7:10]))
        moment_hand = hand.inv().apply(WORLD.apply(s[:, 10:13])) + np.cross(
            HAND_TO_BLADE_P, force_hand
        )
        np.testing.assert_allclose(
            s[:, 14:20], np.c_[force_hand, moment_hand], atol=2e-4
        )
        # Wrist truth is stamped at interval end. The reaction enters PhysX on the next interval.
        np.testing.assert_allclose(s[1:, 27:30], WORLD.apply(s[:-1, 7:10]), atol=1e-6)
        if meta["action_mode"] in ("measured_surface_delta", "nominal_plane"):
            act = data["action_feed_mm_press_mm_pitch_deg"]
            starts = data["action_measured_start_xyz_quat_xyzw"]
            goals = data["action_goal_xyz_quat_xyzw"]
            when = data["action_time_s"]
            np.testing.assert_allclose(when, np.arange(len(act)) / meta["control_hz"])
            ticks = np.rint(when / dt).astype(int)
            ends = np.r_[ticks[1:], len(times)] - 1
            np.testing.assert_allclose(
                starts[1:], np.c_[s[ticks[1:] - 1, 4:7], s[ticks[1:] - 1, -4:]]
            )
            knife = data["links"][0, list(data["body_names"]).index("Knife")]
            np.testing.assert_allclose(
                starts[0, :3], WORLD.inv().apply(knife[:3] - ORIGIN), atol=1e-7
            )
            initial = WORLD.inv() * Rotation.from_quat(np.roll(knife[3:], -1))
            assert (
                initial.inv() * Rotation.from_quat(starts[0, 3:])
            ).magnitude() < 1e-6
            np.testing.assert_allclose(goals, np.c_[s[ends, 1:4], s[ends, -8:-4]])
            if meta["action_mode"] == "nominal_plane":
                np.testing.assert_allclose(goals[:, 0], 0, atol=1e-9)
                np.testing.assert_allclose(
                    Rotation.from_quat(goals[:, 3:]).as_rotvec()[:, 1:], 0, atol=1e-8
                )
            else:
                np.testing.assert_allclose(
                    np.linalg.norm(goals[:, :3] - starts[:, :3], axis=1) * 1000,
                    np.linalg.norm(act[:, :2], axis=1),
                    atol=1e-9,
                )
                angle = (
                    Rotation.from_quat(goals[:, 3:])
                    * Rotation.from_quat(starts[:, 3:]).inv()
                ).magnitude()
                np.testing.assert_allclose(
                    angle,
                    Rotation.from_euler("x", act[:, 2], degrees=True).magnitude(),
                    atol=1e-9,
                )
    print(
        f"{folder}: {len(times)} synchronized samples, {meta['action_mode']}, {meta['controller']}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path)
    for folder in parser.parse_args().episodes:
        check(folder)
