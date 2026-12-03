"""Run one expert stroke or a continuous eight-stroke episode with a PhysX Panda."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPERT = ROOT / "configs/avocado-peel"
sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "scripts/peeling")]


def simulate(dest, sequence=False):
    import omni.kit.app
    from panda import Panda
    from physx_robot import make_stage, SUBSTEP
    from scipy.spatial.transform import Rotation

    manager = omni.kit.app.get_app().get_extension_manager()
    for name in ("omni.physx", "omni.physics.tensors", "omni.physx.tensors"):
        manager.set_extension_enabled_immediate(name, True)

    panda = Panda(EXPERT / "reference.npz")
    if sequence:
        from sequence import episode_scale, targets
        target, times, angles, chapters = targets(episode_scale(dest))
    else:
        with np.load(EXPERT / "reference.npz") as reference:
            target = reference["q"]
            times = reference["time_s"]
    dt = float(times[1] - times[0])
    substeps = round(dt / SUBSTEP)
    np.testing.assert_allclose(np.diff(times), substeps * SUBSTEP, atol=1e-10)
    stage, physics, view, robot = make_stage(panda.rigid_bodies(EXPERT), panda.joints, panda.limits)
    idx = np.array([0], np.uint32)
    assert list(robot.shared_metatype.dof_names) == [f"panda_joint{i}" for i in range(1, 8)]
    order = [list(robot.shared_metatype.link_names).index(n) for n in panda.link_names]
    robot.set_dof_positions(target[0].astype("f")[None], idx)
    robot.set_dof_velocities(np.zeros((1, 7), "f"), idx)
    view.update_articulations_kinematic()
    rotor = np.diag(robot.get_dof_armatures()[0].astype(float))
    positions, velocities, poses = [], [], []

    def observe():
        tf = robot.get_link_transforms()[0, order].astype(float)
        links = np.tile(np.eye(4), (8, 1, 1))
        links[:, :3, 3] = tf[:, :3]
        links[:, :3, :3] = Rotation.from_quat(tf[:, 3:]).as_matrix()
        poses.append(panda.link_poses(links))
        positions.append(robot.get_dof_positions()[0].copy())
        velocities.append(robot.get_dof_velocities()[0].copy())

    observe()
    clock = 0.0
    prev_velocity = np.zeros(7)
    for start, end in zip(target[:-1], target[1:]):
        velocity = (end - start) / dt
        acceleration = np.clip((velocity - prev_velocity) / dt, -20.0, 20.0)
        for k in range(substeps):
            q = robot.get_dof_positions()[0]
            qd = robot.get_dof_velocities()[0]
            desired = start + (k + 1) / substeps * (end - start)
            acc = acceleration + 140**2 * (desired - q) + 280 * (velocity - qd)
            mass = robot.get_generalized_mass_matrices()[0] + rotor
            bias = (robot.get_gravity_compensation_forces()[0]
                    + robot.get_coriolis_and_centrifugal_compensation_forces()[0])
            torque = np.clip(mass @ acc + bias, -panda.effort, panda.effort)
            robot.set_dof_actuation_forces(torque.astype("f")[None], idx)
            physics.simulate(SUBSTEP, clock)
            physics.fetch_results()
            clock += SUBSTEP
        observe()
        prev_velocity = velocity
    np.testing.assert_allclose(clock, times[-1], atol=1e-9)
    q = np.stack(positions)
    if not np.isfinite(poses).all() or np.max(np.abs(q - target)) > 0.05:
        raise ValueError("Invalid measured arm trajectory")
    np.savez_compressed(dest / "control.npz", time_s=times, joint_position_rad=q,
                        joint_velocity_rad_s=velocities, body_names=panda.names, links_world=poses,
                        action_time_s=times[:-1], action_target_joint_rad=target[1:])
    if sequence:
        np.savez_compressed(dest / "sequence.npz", fruit_angle_rad=angles, chapter_indices=chapters)
    print("PhysX completed", len(q) - 1, "control intervals", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("simulate", "render", "render-eight"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--eight", action="store_true", help="Run eight strokes in one episode")
    parser.add_argument("--chapter", type=int, choices=range(1, 9), help="Render one chapter of --eight")
    args = parser.parse_args()
    if (args.phase == "render" and args.eight) != (args.chapter is not None):
        parser.error("--chapter is required only when rendering with --eight")
    if args.phase == "render-eight" and not args.eight:
        parser.error("render-eight requires --eight")
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=True)
    if args.phase != "simulate" and args.eight != (path / "sequence.npz").is_file():
        parser.error("Render with --eight --chapter N for an eight-stroke episode only")
    artifact = "control.npz" if args.phase == "simulate" else "rgbd.npz"
    artifact_dir = path / f"stroke-{args.chapter:02d}" if args.chapter else path
    if (artifact_dir / artifact).exists():
        parser.error(f"{artifact_dir / artifact} already exists. Use a fresh output directory.")
    sys.argv = sys.argv[:1]
    build = Path("/isaac-sim/VERSION").read_text().strip()
    if not build.startswith("5.1."):
        raise RuntimeError(f"Expected Isaac Sim 5.1, found {build}")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting",
         "limit_cpu_threads": 6, "extra_args": ["--/app/extensions/registryEnabled=false"]},
        experience=str(Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"),
    )
    if args.phase == "simulate":
        simulate(path, args.eight)
        (path / "isaac.json").write_text(json.dumps({"isaac_sim": build}) + "\n")
    else:
        from scene import capture
        if args.phase == "render-eight":
            for chapter in range(1, 9):
                if (path.parent / "pause.request").exists():
                    print("Paused at a chapter boundary", flush=True)
                    os._exit(75)
                folder = path / f"stroke-{chapter:02d}"
                # A chapter is published only after cameras and surface state are written.
                if all((folder / f).is_file() for f in ("rgbd.npz", "peel.npz", "summary.json", "scene.usdc")):
                    continue
                capture(app, path, chapter)
        else:
            capture(app, path, args.chapter)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
