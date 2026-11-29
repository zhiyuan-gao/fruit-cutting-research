"""Attach the measured MPM stroke to the fixed knife mount using Franka kinematics."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import trimesh

from fixture import clearance_check, outside_mesh
from franka_cucumber import CucumberAsset
from franka_replay import replay
from franka_trial import (
    CACHE,
    WORLD,
    ORIGIN,
    HAND_TO_BLADE_P,
    HAND_TO_BLADE_R,
    hand_target,
    home,
)
from whole_path import exterior
from peeling_env.fruit import TIP_SECTION_ORIGIN, cucumber_tip_points


def transform(p, r):
    value = np.eye(4)
    value[:3, :3] = r.as_matrix()
    value[:3, 3] = p
    return value


def world_pose(row):
    return transform(row[:3], R.from_quat(np.roll(row[3:], -1)))


@contextmanager
def stroke_source(folder, planned):
    if not planned:
        with np.load(folder / "stroke.npz") as data:
            yield data
        return
    from peeling_env.physics import ROOT, knife_geometry, patch, register

    cfg = json.loads((folder / "plan-config.json").read_text())
    with np.load(folder / "plan.npz") as path:
        trace = np.column_stack([path["time_s"], path["xyz_m"], path["quat_xyzw"]])
    tip = cfg["tip_section"]
    rest = patch(
        0.001,
        0.0115,
        cfg["back_extent_m"],
        front_extent=cfg["front_extent_m"],
        tip_section=tip,
    )[0]
    tool = knife_geometry(ROOT)
    origin = np.zeros(3)
    if cfg["blade_station_mm"]:
        tool, origin = register(tool, cfg["blade_station_mm"] / 1000)
    yield dict(
        trace=trace,
        rest=rest,
        blade_station_local_m=origin,
        verts=tool[0],
        faces=tool[1],
        tip_section=tip,
    )


def prepare(folder, calibration, fruit_shift_x_mm=0.0, *, planned=False):
    shift = np.array([fruit_shift_x_mm / 1000, 0.0, 0.0])
    with np.load(calibration) as ref:
        names = ref["body_names"].tolist()
        initial = dict(zip(names, map(world_pose, ref["links"][0]), strict=True))
        seed = ref["joint_pos_rad"][0]
    base = initial["panda_link0"]
    urdf = CACHE / "EmbodiedSWE/robobench/robots/assets/franka/panda_kinematics.urdf"
    cfg = SimpleNamespace(
        franka_urdf=urdf,
        base_pos=base[:3, 3],
        base_rot=np.roll(R.from_matrix(base[:3, :3]).as_quat(), 1),
        default_dof_pos=seed,
    )
    joints = {j.get("name"): j for j in ET.parse(urdf).findall("joint")}
    chain = []
    for name in [f"panda_joint{i}" for i in range(1, 9)] + ["panda_hand_joint"]:
        j = joints[name]
        origin = j.find("origin")
        tf = transform(
            np.fromstring(origin.get("xyz"), sep=" "),
            R.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")),
        )
        axis = (
            np.fromstring(j.find("axis").get("xyz"), sep=" ")
            if j.get("type") == "revolute"
            else None
        )
        chain.append((j.find("child").get("link"), tf, axis))
    fingers = {
        n: np.linalg.solve(initial["panda_hand"], initial[n])
        for n in names
        if "finger" in n
    }
    with stroke_source(folder, planned) as d:
        tip_section = bool(d["tip_section"]) if "tip_section" in d else False
        if tip_section:
            shift[2] += TIP_SECTION_ORIGIN[1]
        station = (
            d["blade_station_local_m"] if "blade_station_local_m" in d else np.zeros(3)
        )
        # Move the fruit laterally on the board to the selected sharp section. The
        # adapter and the physical knife retain their calibrated relative transform.
        shift += WORLD.apply([station[0], 0.0, 0.0])
        origin = ORIGIN + shift
        mount = transform(HAND_TO_BLADE_P, HAND_TO_BLADE_R) @ transform(
            station, R.identity()
        )
        trace = d["trace"]
        links = []
        angles = []
        errors = []
        for row in trace:
            p = row[1:4]
            r = R.from_quat(row[4:8])
            hand_position, hand_rotation = hand_target(p - r.apply(station), r)
            try:
                q = home(cfg, hand_position + shift, hand_rotation)
            except ValueError as exc:
                raise ValueError(
                    f"IK failed at {row[0]:.3f} s, axial position {p[2] * 1000:.2f} mm"
                ) from exc
            cfg.default_dof_pos = q
            angles.append(q)
            bodies = {"panda_link0": base}
            current = base
            for k, (name, tf, axis) in enumerate(chain):
                current = current @ tf
                if axis is not None:
                    current = current @ transform(
                        np.zeros(3), R.from_rotvec(q[k] * axis)
                    )
                bodies[name] = current
            for n, rel in fingers.items():
                bodies[n] = current @ rel
            bodies["Knife"] = current @ mount
            knife = bodies["Knife"]
            errors.append(np.linalg.norm(knife[:3, 3] - (WORLD.apply(p) + origin)))
            if (
                errors[-1] > 1e-5
                or (R.from_matrix(knife[:3, :3]).inv() * WORLD * r).magnitude() > 1e-5
            ):
                raise ValueError(
                    "Prescribed knife pose inconsistent with joint solution"
                )
            links.append(
                [
                    np.r_[
                        bodies[n][:3, 3],
                        np.roll(R.from_matrix(bodies[n][:3, :3]).as_quat(), 1),
                    ]
                    for n in names
                ]
            )
        rest = d["rest"]
        fruit_mesh = exterior()
        if tip_section:
            fruit_mesh.vertices = cucumber_tip_points(fruit_mesh.vertices)
        held = outside_mesh(
            fruit_mesh,
            rest[:, 0].max() + 0.0005,
            rest[:, 2].min() - 0.0005,
            rest[:, 2].max() + 0.0005,
            rest[:, 1].min() - 0.0005,
        )
        manager = trimesh.collision.CollisionManager()
        manager.add_object("intact", held)
        tool = trimesh.Trimesh(d["verts"], d["faces"], process=False)
        time = trace[:, 0]
        pos = trace[:, 1:4]
        rot = R.from_quat(trace[:, 4:8])
        travel = (
            np.linalg.norm(np.diff(pos, axis=0), axis=1)
            + (rot[1:] * rot[:-1].inv()).magnitude()
            * np.linalg.norm(tool.vertices, axis=1).max()
        )
        checks = np.concatenate(
            [
                np.linspace(a, b, max(1, int(np.ceil(length / 0.0008))), endpoint=False)
                for a, b, length in zip(time[:-1], time[1:], travel, strict=True)
            ]
            + [time[-1:]]
        )
        positions = np.column_stack([np.interp(checks, time, c) for c in pos.T])
        audit = clearance_check(
            manager,
            tool,
            positions,
            Slerp(time, rot)(checks).as_quat(),
            np.arange(len(checks)),
        )
        fruit_asset = CucumberAsset(WORLD, origin, tip_section=tip_section)
        board_height = fruit_asset.board_height
        knife_floor = min(
            float(
                (WORLD * R.from_quat(row[4:8])).apply(tool.vertices)[:, 2].min()
                + (origin + WORLD.apply(row[1:4]))[2]
            )
            for row in trace
        )
        limits = [joints[f"panda_joint{i}"].find("limit") for i in range(1, 8)]
        low, high, velocities = (
            np.array([float(limit.get(attr)) for limit in limits])
            for attr in ("lower", "upper", "velocity")
        )
        q = np.asarray(angles)
        dq = np.diff(q, axis=0) / np.diff(time)[:, None]
        fruit_registration = np.eye(4)
        if tip_section:
            fruit_registration[:3, :3] = np.diag([-1, 1, -1])
            fruit_registration[:3, 3] = cucumber_tip_points(np.zeros(3))
        audit.update(
            min_joint_margin_deg=float(np.rad2deg(np.minimum(q - low, high - q).min())),
            max_joint_speed_ratio=float(np.max(np.abs(dq) / velocities)),
            speed_limit_exceeded_intervals=int(
                np.any(np.abs(dq) > velocities, axis=1).sum()
            ),
            solver_origin_offset_world_mm=(shift * 1000).tolist(),
            fruit_local_to_world=(
                transform(origin, WORLD) @ fruit_registration
            ).tolist(),
            cucumber_tip_section=tip_section,
            fruit_world_bounds_mm=(
                np.stack([fruit_asset.world.min(axis=0), fruit_asset.world.max(axis=0)])
                * 1000
            ).tolist(),
            min_sampled_blade_board_clearance_mm=(knife_floor - board_height) * 1000,
            max_ik_edge_error_mm=1000 * max(errors),
            joints="prescribed IK, kinematic replay",
        )
        geometry_file = "plan-geometry.json" if planned else "geometry.json"
        (folder / geometry_file).write_text(json.dumps(audit, indent=2) + "\n")
        if planned:
            np.savez_compressed(
                folder / "planned-joints.npz",
                time_s=time,
                joint_pos_rad=q,
                joint_velocity_limits_rad_s=velocities,
            )
            return
        idx = d["frame_index"]
        np.savez_compressed(
            folder / "trajectory.npz",
            time_s=trace[:, 0],
            target_joint_pos_rad=angles,
            solver_origin_world_m=origin,
            tip_section=tip_section,
            sample_s=trace[idx, 0],
            body_names=names,
            links=np.asarray(links)[idx],
            sample_cut=trace[idx, -1] > 0,
            **{
                k: d[k]
                for k in [
                    "particles",
                    "sample_pieces",
                    "rest",
                    "skin",
                    "verts",
                    "faces",
                ]
            },
        )
    replay(
        folder / "trajectory.npz",
        (folder / "scene.usdc").resolve(),
        focus_on_stroke=(folder / "plan.npz").is_file(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "calibration",
        type=Path,
        help="Recorded Franka base and fixed finger poses from the same scene",
    )
    parser.add_argument(
        "--fruit-shift-x-mm",
        type=float,
        default=0.0,
        help="Translate the fixed cucumber along the table X axis before the cut",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Check the saved pre-cut poses without requiring an MPM rollout",
    )
    args = parser.parse_args()
    prepare(
        args.folder, args.calibration, args.fruit_shift_x_mm, planned=args.plan_only
    )
