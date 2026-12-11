"""Isaac Sim 6.1 process: integrate one fixed-base PhysX articulation at 2 kHz."""

import os
import json
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

SUBSTEP = 0.0005


def make_stage(bodies, joints, limits):
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
    import omni.physx
    import omni.physics.tensors as tensors

    def v(data):
        return Gf.Vec3f(*map(float, data))

    def quat(data):
        return Gf.Quatf(float(data[3]), v(data[:3]))

    def pose(joint, index, matrix):
        getattr(joint, f"CreateLocalPos{index}Attr")(v(matrix[:3, 3]))
        getattr(joint, f"CreateLocalRot{index}Attr")(quat(R.from_matrix(matrix[:3, :3]).as_quat()))

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(v([0, 0, -1]))
    scene.CreateGravityMagnitudeAttr(9.81)
    settings = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    settings.CreateEnableGPUDynamicsAttr(False)
    settings.CreateBroadphaseTypeAttr("MBP")
    root = UsdGeom.Xform.Define(stage, "/World/Panda").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root)
    art = PhysxSchema.PhysxArticulationAPI.Apply(root)
    art.CreateSleepThresholdAttr(0.0)
    paths = []
    for i, body in enumerate(bodies):
        path = "/World/Panda/" + body["name"]
        paths.append(Sdf.Path(path))
        prim = UsdGeom.Xform.Define(stage, path)
        frame = body["frame"]
        prim.AddTranslateOp().Set(Gf.Vec3d(*map(float, frame[:3, 3])))
        prim.AddOrientOp().Set(quat(R.from_matrix(frame[:3, :3]).as_quat()))
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        phys = PhysxSchema.PhysxRigidBodyAPI.Apply(prim.GetPrim())
        phys.CreateLinearDampingAttr(0.0)
        phys.CreateAngularDampingAttr(0.0)
        mass = UsdPhysics.MassAPI.Apply(prim.GetPrim())
        mass.CreateMassAttr(body["mass"])
        mass.CreateCenterOfMassAttr(v(body["com"]))
        mass.CreateDiagonalInertiaAttr(v(body["inertia"]))
        mass.CreatePrincipalAxesAttr(quat(body["axes"]))
        if i == 0:
            anchor = UsdPhysics.FixedJoint.Define(stage, "/World/Panda/BaseJoint")
            anchor.CreateBody1Rel().SetTargets([paths[0]])
            pose(anchor, 0, frame)
        else:
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/Panda/panda_joint{i}")
            joint.CreateBody0Rel().SetTargets([paths[i - 1]])
            joint.CreateBody1Rel().SetTargets([paths[i]])
            pose(joint, 0, joints[i - 1])
            joint.CreateAxisAttr("Z")
            joint.CreateLowerLimitAttr(float(np.rad2deg(limits[i - 1, 0])))
            joint.CreateUpperLimitAttr(float(np.rad2deg(limits[i - 1, 1])))
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(float(np.pi / 180))
            drive.CreateTargetVelocityAttr(0.0)
            PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateArmatureAttr(0.1)
    stage_id = UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
    interface = omni.physx.get_physx_simulation_interface()
    interface.attach_stage(stage_id)
    interface.simulate(SUBSTEP, 0.0)
    interface.fetch_results()
    view = tensors.create_simulation_view("numpy", stage_id=stage_id, backend="physx")
    view.set_subspace_roots("/")
    robot = view.create_articulation_view("/World/Panda")
    if robot.count != 1 or robot.max_dofs != 7:
        raise RuntimeError(f"Unresolved Panda articulation {robot.count}, {robot.max_dofs}")
    return stage, interface, view, robot


def integrate(conn):
    from panda import Panda

    case, reference, qinit = conn.recv()
    cfg = json.loads((Path(case) / "config.json").read_text())
    (Path(case) / "physx-version.json").write_text(json.dumps({"isaac_sim": installed}) + "\n")
    guard_start = cfg.get("limit_tracking_from_s")
    torque_period = cfg.get("torque_update_s", SUBSTEP)
    if torque_period not in (SUBSTEP, 4 * SUBSTEP):
        raise ValueError(f"Unsupported torque period {torque_period}")
    hold = round(torque_period / SUBSTEP)
    with np.load(reference) as ref:
        speed_limits = ref["q_limits"]
    limited_steps, first_limited_s, peak_requested = 0, None, 0.0
    panda = Panda(Path(reference))
    spec = conn.recv()
    stage, interface, view, robot = make_stage(spec, panda.joints, panda.limits)
    meta = robot.shared_metatype
    names = list(meta.link_names)
    dofs = list(meta.dof_names)
    assert dofs == [f"panda_joint{i}" for i in range(1, 8)], dofs
    idx = np.array([0], np.uint32)
    order = [names.index(n) for n in panda.link_names]
    forces = np.zeros((1, 8, 3), "f")
    torques = np.zeros_like(forces)
    positions = np.zeros_like(forces)
    wrist = order[-1]

    def reset(q, qd):
        robot.set_dof_positions(np.asarray(q, "f")[None], idx)
        robot.set_dof_velocities(np.asarray(qd, "f")[None], idx)
        view.update_articulations_kinematic()

    def state():
        tf = robot.get_link_transforms()[0, order].astype(float)
        links = np.tile(np.eye(4), (8, 1, 1))
        links[:, :3, 3] = tf[:, :3]
        links[:, :3, :3] = R.from_quat(tf[:, 3:]).as_matrix()
        return (
            robot.get_dof_positions()[0].tolist(),
            robot.get_dof_velocities()[0].tolist(),
            panda.link_poses(links).tolist(),
        )

    # PhysX reports the rigid-body mass matrix without the diagonal rotor inertia.
    rotor = np.diag(robot.get_dof_armatures()[0].astype(float))
    clock = 0.0
    reset(qinit, np.zeros(7))
    conn.send(state())
    while True:
        action, data = conn.recv()
        if action == "close":
            if guard_start is not None:
                report = dict(
                    enabled_from_s=guard_start,
                    commanded_speed_fraction=0.9,
                    limited_robot_substeps=limited_steps,
                    first_limited_s=first_limited_s,
                    maximum_requested_tracking_speed_ratio=peak_requested,
                )
                (Path(case) / "velocity-controller.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            return
        if action == "reset":
            q, qd, clock = data
            reset(q, qd)
            conn.send(state())
            continue
        if action == "probe":
            q, load = data

            def velocity_after(wrench):
                reset(q, np.zeros(7))
                robot.set_dof_actuation_forces(robot.get_gravity_compensation_forces().copy(), idx)
                forces[0, wrist] = wrench[:3]
                torques[0, wrist] = wrench[3:]
                positions[0, wrist] = panda.geometry(q)[0][:3, 3]
                robot.apply_forces_and_torques_at_position(forces, torques, positions, idx, True)
                interface.simulate(SUBSTEP, clock)
                interface.fetch_results()
                return robot.get_dof_velocities()[0].astype(float)

            reset(q, np.zeros(7))
            matrix = robot.get_generalized_mass_matrices()[0].astype(float) + rotor
            velocity = (velocity_after(load) - velocity_after(-load)) / (2 * SUBSTEP)
            impulse_joint = panda.geometry(q)[1].T @ load
            conn.send((velocity.tolist(), matrix.tolist(), impulse_joint.tolist()))
            continue
        prev, qref, vref, acc, load = data
        req = []
        applied = []
        projected = []
        ratios = []
        for k in range(4):
            q = robot.get_dof_positions()[0].astype(float)
            qd = robot.get_dof_velocities()[0].astype(float)
            tip, J = panda.geometry(q)
            if k % hold == 0:
                ext = J.T @ load
                m = robot.get_generalized_mass_matrices()[0].astype(float) + rotor
                bias = (
                    robot.get_gravity_compensation_forces()[0]
                    + robot.get_coriolis_and_centrifugal_compensation_forces()[0]
                ).astype(float)
                local = prev + (k + hold) / 4 * (qref - prev)
                desired_acc = acc + 140**2 * (local - q) + 280 * (vref - qd)
                if guard_start is not None and clock + 1e-9 >= guard_start:
                    # The position-error term can ask for more speed than the nominal trajectory.
                    desired_speed = vref + (140**2 / 280) * (local - q)
                    ratio = float(np.max(np.abs(desired_speed) / speed_limits))
                    peak_requested = max(peak_requested, ratio)
                    if ratio > 0.9:
                        limited_steps += 1
                        if first_limited_s is None:
                            first_limited_s = clock
                        desired_acc = acc + 280 * (
                            np.clip(desired_speed, -0.9 * speed_limits, 0.9 * speed_limits) - qd
                        )
                cmd = m @ desired_acc + bias - 0.98 * ext
                motor = np.clip(cmd, -panda.effort, panda.effort)
            # Viscous friction is passive. Apply via the joint drive's zero-speed target.
            robot.set_dof_actuation_forces(motor.astype("f")[None], idx)
            forces[0, wrist] = load[:3]
            torques[0, wrist] = load[3:]
            positions[0, wrist] = tip[:3, 3]
            robot.apply_forces_and_torques_at_position(forces, torques, positions, idx, True)
            interface.simulate(SUBSTEP, clock)
            interface.fetch_results()
            clock += SUBSTEP
            req.append(cmd)
            applied.append(robot.get_dof_actuation_forces()[0].astype(float))
            projected.append(robot.get_dof_projected_joint_forces()[0].astype(float))
            ratios.append(robot.get_dof_velocities()[0].copy())
        conn.send(
            (
                state(),
                np.array(req).tolist(),
                np.array(applied).tolist(),
                np.array(projected).tolist(),
                np.array(ratios).tolist(),
                clock,
            )
        )


if __name__ == "__main__":
    conn = Connection(int(sys.argv[1]))
    sys.argv = sys.argv[:1]
    try:
        from importlib.metadata import version

        installed = version("isaacsim")
        if installed.split(".")[:2] != ["6", "1"]:
            raise RuntimeError(f"The cucumber collection requires Isaac Sim 6.1.x, found {installed}")
        import isaacsim
        from isaacsim.simulation_app import AppFramework

        # No viewport, RTX renderer or camera plugins. Only the CPU articulation runs in Kit.
        package = Path(isaacsim.__file__).parent
        args = ["--no-window", "--/app/extensions/registryEnabled=false",
                "--/app/renderer/skipWhileMinimized=false", "--/plugins/carb.tasking.plugin/threadCount=4"]
        for folder in ("extsPhysics", "extscache", "exts", "kit/exts", "kit/extscore"):
            args.extend(["--ext-folder", str(package / folder)])
        for extension in ("omni.physx", "omni.physics.tensors", "omni.physx.tensors"):
            args.extend(["--enable", extension])
        app = AppFramework(argv=args)
        integrate(conn)
    except EOFError:
        pass
    except BaseException:
        traceback.print_exc()
        try:
            conn.send({"error": traceback.format_exc()})
        except (BrokenPipeError, OSError):
            pass
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
