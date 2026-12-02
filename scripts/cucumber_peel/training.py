"""Align camera observations to measured knife states and subsequent expert pose commands."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from material import dump
from peeling_env.fruit import DEFAULT_CONTROL_HZ


def export(case):
    case = Path(case)
    with (
        np.load(case / "rgbd.npz") as cameras,
        np.load(case / "controls.npz") as ctl,
        np.load(case / "joint-torques.npz") as arm,
    ):
        clock = arm["time_s"]
        trace = ctl["executed_trace"]
        np.testing.assert_array_equal(trace[:, 0], clock)
        image_time = cameras["time_s"]
        indices = np.rint(image_time / (clock[1] - clock[0])).astype(int)
        np.testing.assert_allclose(clock[indices], image_time, atol=1e-8, rtol=0)
        expected = np.arange(int(np.floor(clock[-1] * DEFAULT_CONTROL_HZ + 1e-7)) + 1)
        np.testing.assert_allclose(image_time, expected / DEFAULT_CONTROL_HZ, atol=1e-8, rtol=0)
        for camera in ("fixed", "wrist"):
            pose = cameras[camera + "_world_from_optical"]
            depth = cameras[camera + "_depth_m"]
            rgb = cameras[camera + "_rgb"]
            assert len(pose) == len(depth) == len(rgb) == len(image_time)
            assert pose.shape[1:] == (4, 4) and rgb.shape[:-1] == depth.shape
            assert np.isfinite(depth).all() and (depth > 0).any(axis=(1, 2)).all()
            assert np.isfinite(pose).all() and rgb.shape[-1] == 3
        target = ctl["planned_xyz_m"].copy()
        target[:, 1] -= ctl["vertical_correction_m"]
        quat = ctl["target_quat_xyzw"]
        delta = target[1:] - trace[:-1, 1:4]
        rotation = Rotation.from_quat(trace[:-1, 4:]).inv() * Rotation.from_quat(quat[1:])
        assert np.isfinite(delta).all() and len(arm["wrench_solver_N_Nm"]) == len(clock) - 1
        pending = case / "training.tmp.npz"
        np.savez_compressed(
            pending, observation_time_s=image_time, observation_control_index=indices,
            control_time_s=clock, actual_xyz_m=trace[:, 1:4], actual_quat_xyzw=trace[:, 4:],
            target_xyz_m=target, target_quat_xyzw=quat, action_time_s=clock[:-1],
            action_delta_solver_m=delta, action_delta_tool_rotvec_rad=rotation.as_rotvec(),
            interval_end_s=arm["interval_end_s"], wrench_solver_N_Nm=arm["wrench_solver_N_Nm"],
            joint_position_rad=arm["q_rad"], joint_velocity_rad_s=arm["qd_rad_s"],
        )
        pending.replace(case / "training.npz")
        dump(case / "training.json", dict(
            rgbd="rgbd.npz", actions="training.npz", torques="joint-torques.npz",
            observation_hz=DEFAULT_CONTROL_HZ, camera_frames=len(indices), control_intervals=len(clock)-1,
            action_definition="At control time i, the expert commands the corrected knife pose at i+1. Translation uses solver axes; rotation is relative to the measured tool at i. Commands between images retain the expert's intermediate feedback.",
            wrench_definition="Interval-average knife wrench in solver axes, timestamped at interval end; no measured wrench precedes the initial observation.",
            torque_time_definition="interval start + substep_offsets_s, for each of the three seven-joint torque channels.",
        ))
