"""Align camera observations to measured knife states and subsequent expert pose commands."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from material import dump
import json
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
        if np.any(np.diff(clock) <= 0):
            raise ValueError("Control timestamps must increase")
        expected = np.arange(int(np.floor(clock[-1] * DEFAULT_CONTROL_HZ + 1e-7)) + 1)
        np.testing.assert_allclose(image_time, expected / DEFAULT_CONTROL_HZ, atol=1e-8, rtol=0)
        for camera in ("fixed", "wrist"):
            pose = cameras[camera + "_world_from_optical"]
            rgb = cameras[camera + "_rgb"]
            assert len(pose) == len(rgb) == len(image_time)
            assert pose.shape[1:] == (4, 4)
            depth_key = camera + "_depth_m"
            if depth_key not in cameras:
                raise ValueError(f"{depth_key} is missing. Re-render RGB-D from the saved scene.")
            depth = cameras[depth_key]
            assert rgb.shape[:-1] == depth.shape
            assert np.isfinite(depth).all() and (depth > 0).any(axis=(1, 2)).all()
            assert np.isfinite(pose).all() and rgb.shape[-1] == 3
        modalities = {"fixed": "RGB-D", "wrist": "RGB-D"}
        if "target_quat_xyzw" not in ctl or not np.isfinite(ctl["target_quat_xyzw"]).all():
            dump(case / "training.json", dict(status="missing_expert_orientation", rgbd="rgbd.npz",
                 torques="joint-torques.npz", camera_frames=len(indices), modalities=modalities))
            return
        if "fixed_prim_path" in cameras and "wrist_prim_path" in cameras:
            camera_paths = {name: str(cameras[name + "_prim_path"]) for name in modalities}
        else:
            camera_paths = {}
        cfg = json.loads((case / "config.json").read_text())
        if cfg.get("tool_layout") == "horizontal_sleeve":
            if camera_paths.get("wrist") != "/World/Robot/panda_hand/WristD435/OfficialD435/RGB":
                raise ValueError("Training frames are missing the mounted D435 viewpoint")
        for channel in ("commanded_Nm", "applied_Nm", "measured_projected_Nm"):
            torque = arm[channel]
            if torque.shape != (len(clock)-1, 4, 7) or not np.isfinite(torque).all():
                raise ValueError(f"Incomplete seven-joint torque record: {channel}")
        np.testing.assert_allclose(arm["substep_offsets_s"], [.0005,.001,.0015,.002], rtol=0, atol=1e-10)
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
            status="ready", modalities=modalities, camera_paths=camera_paths, rgbd="rgbd.npz", actions="training.npz", torques="joint-torques.npz",
            depth_definition="Rendered optical-axis depth aligned to each RGB image, in metres; zero denotes invalid.",
            observation_hz=DEFAULT_CONTROL_HZ, camera_frames=len(indices), control_intervals=len(clock)-1,
            action_definition="At control time i, the expert commands the corrected knife pose at i+1. Translation uses solver axes; rotation is relative to the measured tool at i. Commands between images retain the expert's intermediate feedback.",
            wrench_definition="Interval-average knife wrench in solver axes, timestamped at interval end; no measured wrench precedes the initial observation.",
            torque_time_definition="interval start + substep_offsets_s, for each of the three seven-joint torque channels.",
        ))
