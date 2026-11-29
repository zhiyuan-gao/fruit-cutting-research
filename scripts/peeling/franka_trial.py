"""Single-arm Isaac/MPM cucumber trial. Run inside the research Isaac Sim container."""

import argparse
from importlib import import_module
import json
import os
import socket
import subprocess
from multiprocessing.connection import Connection
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R, Slerp

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/franka"
DT = 0.002
# MPM has +Y up, -Z feed. World has +Z up, +X feed, and the handle points toward the robot.
WORLD = R.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
ORIGIN = np.array([0.0, 0.0, 0.914])
HAND_TO_BLADE_R = R.from_euler("x", 180, degrees=True).inv() * WORLD
HAND_TO_BLADE_P = np.array([0.0, 0.0, 0.105]) - HAND_TO_BLADE_R.apply(
    [0.125, 0.0, 0.045]
)


def hand_target(p, r):
    rot = WORLD * r * HAND_TO_BLADE_R.inv()
    return ORIGIN + WORLD.apply(p) - rot.apply(HAND_TO_BLADE_P), rot


def home(cfg, pos, rot):
    """Solve the reset pose in air using the Panda URDF from the same asset bundle."""
    joints = {
        j.get("name"): j for j in ET.parse(cfg.franka_urdf).getroot().findall("joint")
    }
    chain = [joints[f"panda_joint{i}"] for i in range(1, 9)] + [
        joints["panda_hand_joint"]
    ]
    origins = []
    axes = []
    low = []
    high = []
    for j in chain:
        origin = j.find("origin")
        origins.append(
            (
                np.fromstring(origin.get("xyz"), sep=" "),
                R.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")),
            )
        )
        if j.get("type") == "revolute":
            axes.append(np.fromstring(j.find("axis").get("xyz"), sep=" "))
            lim = j.find("limit")
            low.append(float(lim.get("lower")))
            high.append(float(lim.get("upper")))

    def error(q):
        p = np.asarray(cfg.base_pos)
        r = R.from_quat(np.roll(cfg.base_rot, -1))
        for i, (t, a) in enumerate(origins):
            p = p + r.apply(t)
            r = r * a
            if i < 7:
                r = r * R.from_rotvec(axes[i] * q[i])
        return np.r_[
            p - pos,
            (r * rot.inv()).as_rotvec(),
            1e-4 * (q - np.asarray(cfg.default_dof_pos)),
        ]

    sol = least_squares(
        error,
        cfg.default_dof_pos,
        bounds=(low, high),
        gtol=1e-12,
        ftol=1e-12,
        xtol=1e-12,
    )
    if np.linalg.norm(error(sol.x)[:6]) > 1e-5:
        raise ValueError("Initial knife pose outside working range")
    return tuple(sol.x.tolist())


def targets(case, actions_path=None, surface_grid=None):
    from peeling_env.physics import patch, trajectory

    if case not in ("peel", "air-peel"):
        t = np.arange(14) * 0.1
        p = np.column_stack(
            (np.zeros(14), np.array([1.5] + [-4] * 6 + [8] * 7) * 0.001, np.zeros(14))
        )
        r = R.from_euler("x", np.full(14, -7.0), degrees=True)
    else:
        surf = (
            surface_grid
            if surface_grid is not None
            else patch(0.00062, 0.0115, fruit="cucumber")[-1]
        )
        xy, q, _, phases, _ = trajectory(surf, 0.0038, DT, 0.05, 7.0, dwell_s=0.128)
        from peeling_env.env import PeelingEnvCfg, control_end_ticks

        cfg = PeelingEnvCfg()
        ends = control_end_ticks(phases[0], DT, cfg.control_hz)
        actions = (
            np.zeros((len(ends), 2))
            if actions_path is None
            else np.asarray(json.loads(actions_path.read_text()), dtype=float)
        )
        if (
            actions.shape != (len(ends), 2)
            or not np.isfinite(actions).all()
            or np.any(abs(actions) > 1)
        ):
            raise ValueError(f"Expected {len(ends)} pairs of finite actions in [-1, 1]")
        offsets = [np.zeros(2)]
        knots = np.r_[0, ends]
        for ticks, action in zip(np.diff(knots), actions):
            change = (
                action
                * np.array([cfg.height_step_mm, cfg.pitch_step_deg])
                * ticks
                * DT
                * cfg.control_hz
            )
            offsets.append(np.clip(offsets[-1] + change, [-0.6, -3.0], [0.6, 3.0]))
        offsets = np.array(offsets)

        def evaluate(k):
            h, a = [np.interp(k, knots, v) for v in offsets.T]
            pos = xy[k].copy()
            pos[1] += h * 0.001
            return pos, R.from_quat(q[k]) * R.from_euler("x", -a, degrees=True)

        return evaluate, len(xy) - 1, phases[0]
    sl = Slerp(t, r)

    def evaluate(k):
        now = min(k * DT, t[-1])
        return np.array([np.interp(now, t, p[:, j]) for j in range(3)]), sl(now)

    return evaluate, round(t[-1] / DT), 0


def camera(stage, path, eye, target, up):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    mat = (
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
        .GetInverse()
    )
    cam.AddTransformOp().Set(mat)
    cam.CreateClippingRangeAttr((0.01, 20))
    cam.CreateFocalLengthAttr(22.0)
    return cam


RGBD_CAMERAS = {
    "fixed": "/World/FruitCamera",
    "wrist": "/World/Robot/panda_hand/WristRGBD",
}
RGBD_SIZE = (640, 416)


def policy_cameras(stage):
    fixed = camera(
        stage, RGBD_CAMERAS["fixed"], [0.13, 0.38, 1.12], [0.0, 0.0, 0.894], [0, 0, 1]
    )
    wrist = camera(
        stage,
        RGBD_CAMERAS["wrist"],
        [0.095, -0.055, -0.01],
        HAND_TO_BLADE_P,
        [0, 0, -1],
    )
    for sensor in (fixed, wrist):
        sensor.CreateVerticalApertureAttr(
            sensor.GetHorizontalApertureAttr().Get() * RGBD_SIZE[1] / RGBD_SIZE[0]
        )


def mount_visual(stage, path):
    from pxr import UsdGeom

    adapter = UsdGeom.Cube.Define(stage, path + "/KnifeAdapter")
    adapter.CreateSizeAttr(1.0)
    adapter.AddTranslateOp().Set((0, 0, 0.081))
    adapter.AddScaleOp().Set((0.032, 0.025, 0.052))
    adapter.CreateDisplayColorAttr([(0.11, 0.14, 0.16)])


def mount(stage, verts, faces):
    from pxr import Gf, UsdPhysics, UsdGeom, PhysxSchema, Vt
    import trimesh

    mount_visual(stage, "/World/Robot/panda_hand")
    path = "/World/Robot/Knife"
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
    geom = UsdGeom.Mesh.Define(stage, path + "/Blade")
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype("f")))
    geom.CreateFaceVertexCountsAttr([3] * len(faces))
    geom.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    geom.CreateSubdivisionSchemeAttr("none")
    geom.CreateDisplayColorAttr([(0.58, 0.65, 0.70)])
    prim = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    mesh.density = 0.18 / mesh.volume
    moments, axes = np.linalg.eigh(mesh.moment_inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1

    def quat(r):
        x, y, z, w = r.as_quat()
        return Gf.Quatf(w, Gf.Vec3f(x, y, z))

    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(0.18)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*mesh.center_mass))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(quat(R.from_matrix(axes)))
    j = UsdPhysics.FixedJoint.Define(stage, path + "/Mount")
    j.CreateBody0Rel().SetTargets(["/World/Robot/panda_hand"])
    j.CreateBody1Rel().SetTargets([path])
    j.CreateLocalPos0Attr(Gf.Vec3f(*HAND_TO_BLADE_P))
    j.CreateLocalRot0Attr(quat(HAND_TO_BLADE_R))
    j.CreateLocalPos1Attr((0, 0, 0))
    j.CreateLocalRot1Attr(Gf.Quatf(1))
    policy_cameras(stage)
    camera(stage, "/World/WorkCamera", [1.08, -1.44, 1.77], [0, -0.27, 1.16], [0, 0, 1])


class MaterialWorker:
    def __init__(self, steps, p, r, env):
        parent, child = socket.socketpair()
        self.worker = subprocess.Popen(
            [sys.executable, "-m", "peeling_env.franka_contact", str(child.fileno())],
            env=env,
            pass_fds=(child.fileno(),),
        )
        child.close()
        self.channel = Connection(parent.detach())
        self.channel.send((DT, steps, p, r.as_quat()))
        self.rest, self.skin, self.dt = self.channel.recv()

    def request(self, command, *args):
        self.channel.send((command, args))
        return self.channel.recv()

    def advance(self, p, r, p1, r1, cut):
        return self.request("advance", p, r.as_quat(), p1, r1.as_quat(), cut)

    def finish(self):
        result = self.request("finish")
        self.channel.close()
        if self.worker.wait() != 0:
            raise RuntimeError("MPM worker exited unsuccessfully")
        return result


def run(args):
    import torch
    import omni.usd
    from franka_cucumber import CucumberAsset, CucumberView
    import isaaclab.sim as sim
    from isaaclab.assets import Articulation
    from robobench.robots.franka import FrankaRobot
    from robobench.suites.cutting.configs.envs import _franka
    from robobench.suites.cutting.scenes.slice_food import SliceFoodScene
    from peeling_env.franka_actions import SurfaceDelta
    from peeling_env.fruit import DEFAULT_CONTROL_HZ
    from peeling_env.physics import knife_geometry, patch

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    window = round(1 / (DT * DEFAULT_CONTROL_HZ))
    delta_control = (
        args.delta_actions is not None or args.policy is not None or args.nominal
    )
    nominal = None
    phase_log = []
    surface_motion = []
    reference_z = []
    geometric_targets = []
    policy = None
    surface_grid = (
        patch(0.00062, 0.0115, fruit="cucumber")[-1] if delta_control else None
    )
    goal, steps, forward = targets(args.case, args.actions, surface_grid)
    p0, r0 = goal(0)
    if delta_control:
        surface_delta = SurfaceDelta(surface_grid)
        if args.nominal:
            from peeling_env.franka_nominal import NominalStroke
            from peeling_env.fruit import DEFAULT_PROFILE, peeling_material

            rind = (
                peeling_material("cucumber", DEFAULT_PROFILE)["outer_layer_mm"] * 0.001
            )
            nominal = NominalStroke(
                surface_grid,
                rind,
                0.00132,
                args.nominal_pitch,
                legacy_lookahead=args.legacy_lookahead,
            )
            p0, r0 = nominal.reference(nominal.start_z)
            decisions = 30
        elif args.policy is not None:
            module, function = args.policy.split(":")
            policy = getattr(import_module(module), function)
            decisions = args.decisions
        else:
            actions = np.asarray(
                json.loads(args.delta_actions.read_text()), dtype=float
            )
            if (
                actions.ndim != 2
                or actions.shape[1] != 3
                or not len(actions)
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    "--delta-actions expects a nonempty array of finite [feed_mm, press_mm, pitch_deg] triples"
                )
            decisions = len(actions)
        steps = forward = decisions * window
    start = monotonic()
    cfg = _franka()
    if nominal and args.controller == "impedance":
        cfg.task_prop_gains = (
            (0.0 if args.edge_servo else args.nominal_stiffness),
        ) * 3 + (30.0,) * 3
    cfg.control_mode = args.controller
    cfg.disable_arm_gravity = True
    cfg.default_dof_pos = home(cfg, *hand_target(p0, r0))
    robot = FrankaRobot(cfg)
    servo_steps = round(DT * args.impedance_hz) if args.controller == "impedance" else 1
    servo_dt = DT / servo_steps
    ctx = sim.SimulationContext(
        sim.SimulationCfg(dt=servo_dt, device="cuda:0", render_interval=10)
    )
    stage = omni.usd.get_context().get_stage()
    fruit_asset = CucumberAsset(WORLD, ORIGIN)
    layout = SliceFoodScene()
    scene = layout.assets()
    board_shift = fruit_asset.board_height - layout.cfg.surface_z
    for key in ["light", "island", "board_visual", "board", "arm_stand"]:
        cfg_scene = scene[key]
        pos = np.array(cfg_scene.init_state.pos)
        if key in ("island", "board_visual", "board"):
            pos = pos + [0, 0, board_shift]
        cfg_scene.spawn.func(
            cfg_scene.prim_path.replace("{ENV_REGEX_NS}", "/World"),
            cfg_scene.spawn,
            translation=tuple(pos),
            orientation=cfg_scene.init_state.rot,
        )
    acfg = robot.assets()[robot.name]
    acfg.prim_path = "/World/Robot"
    arm = Articulation(acfg)
    verts, faces, _ = knife_geometry(ROOT)
    mount(stage, verts, faces)
    ctx.reset()
    arm.update(servo_dt)
    robot.bind(
        SimpleNamespace(
            iscene={robot.name: arm}, device=ctx.device, num_envs=1, dt=servo_dt
        )
    )
    # Use the upstream torque law with interpolated pose targets, bypassing its action EMA.
    ctrl = robot.controller.controllers[0]
    q = arm.data.default_joint_pos.clone()
    arm.write_joint_state_to_sim(q, torch.zeros_like(q))
    arm.set_joint_position_target(q)
    ctx.forward()  # Refresh link poses after writing the IK reset configuration.
    arm.update(servo_dt)

    def arr(v):
        return v.detach().cpu().numpy().copy()

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=ctx.device)

    ids = [arm.body_names.index(s) for s in ("panda_hand", "Knife")]
    hand_id, knife_id = ids

    def pose(link):
        pos = arr(arm.data.body_link_pos_w[0, link])
        r = R.from_quat(np.roll(arr(arm.data.body_link_quat_w[0, link]), -1))
        return pos, r

    def measured():
        p, r = pose(knife_id)
        return WORLD.inv().apply(p - ORIGIN), WORLD.inv() * r

    feed_integral = 0.0
    normal_integral = 0.0

    def command(p, r, tick):
        nonlocal normal_integral, feed_integral
        h, qh = hand_target(p, r)
        if args.controller == "diff_ik":
            # Keep the source controller's 20 ms command rate. Its joint PD drives run at 500 Hz.
            if tick % ctrl.control_period == 0:
                hand, rot = pose(hand_id)
                delta = np.r_[
                    (h - hand) / ctrl.cfg.pos_scale,
                    (qh * rot.inv()).as_rotvec() / ctrl.cfg.rot_scale,
                ]
                ctrl.apply(tensor(delta[None]), 0)
            return
        ctrl._target_pos = tensor(h[None])
        ctrl._target_quat = tensor(np.roll(qh.as_quat(), 1)[None])
        torque = ctrl._compute_torque()
        if args.edge_servo:
            # Regulate translation where the cut takes place. Orientation and
            # nullspace still come from the upstream wrist impedance controller.
            world_goal = tensor(ORIGIN + WORLD.apply(p))
            tip = arm.data.body_link_pos_w[:, knife_id]
            hand = arm.data.body_link_pos_w[:, hand_id]
            jac = arm.root_physx_view.get_jacobians()[:, ctrl._jac_ee_idx, :, :][
                :, :, ctrl.joint_ids
            ]
            qvel = arm.data.joint_vel[:, ctrl.joint_ids]
            hand_twist = (jac @ qvel.unsqueeze(-1)).squeeze(-1)
            lever = tip - hand
            vtip = hand_twist[:, :3] + torch.cross(hand_twist[:, 3:], lever, dim=-1)
            err = world_goal - tip
            K = args.nominal_stiffness
            force = K * err - 2 * np.sqrt(K) * vtip
            # Bounded integral of the normal tracking error at the tool. Uses
            # encoders alone; the MPM reaction still acts on the rigid body.
            normal = tensor(WORLD.apply(surface_delta.axes(p)[1]))
            if nominal.phase == "withdraw":
                normal_integral = 0.0
            else:
                normal_integral = float(
                    np.clip(
                        normal_integral + 22000.0 * servo_dt * (err @ normal).item(),
                        -18.0,
                        18.0,
                    )
                )
            force += normal_integral * normal
            if args.hold_lane:
                along = tensor(WORLD.apply(surface_delta.axes(p)[0]))
                if nominal.phase == "withdraw":
                    feed_integral = 0.0
                else:
                    feed_integral = float(
                        np.clip(
                            feed_integral + 18000.0 * servo_dt * (err @ along).item(),
                            -16.0,
                            16.0,
                        )
                    )
                force += feed_integral * along
            wrench = torch.cat((force, torch.cross(lever, force, dim=-1)), dim=1)
            torque += (jac.transpose(1, 2) @ wrench.unsqueeze(-1)).squeeze(-1)
            torque = torch.clamp(torque, -ctrl.cfg.torque_limit, ctrl.cfg.torque_limit)
        arm.set_joint_effort_target(torque, joint_ids=ctrl.joint_ids)

    # Let PhysX attach the tool and initialize all Jacobians before measuring.
    for i in range(round(0.1 / servo_dt)):
        command(p0, r0, i)
        arm.write_data_to_sim()
        ctx.step(render=False)
        arm.update(servo_dt)
    p, r = measured()
    print("RESET", p, r.as_euler("xyz", degrees=True), "target", p0, flush=True)
    if np.linalg.norm(p - p0) > 0.0005:
        raise RuntimeError("Knife reset error exceeds 0.5 mm")
    m = (
        None
        if args.case in ("air", "air-peel")
        else MaterialWorker(steps, p, r, args.worker_env)
    )
    cucumber = CucumberView(stage, fruit_asset, m.rest, m.skin) if m else None
    # The previous interval's resultant is applied for exactly one robot step.
    w = np.zeros(6)
    wrist = np.zeros(6)
    action_log = []
    action_starts = []
    action_goals = []
    data = []
    # Each entry covers the same [t-DT, t] interval as its row in signals.
    torque_commands = []
    torque_feedback = []
    joint_velocities = []
    joint_position_targets = []
    joint_ids = ctrl.joint_ids
    links = []
    samples = []
    particles = []
    sample_pieces = []
    sample_cut = []
    step_no = 0
    min_clear = np.inf

    def snapshot(t):
        samples.append(t)
        links.append(
            np.c_[arr(arm.data.body_link_pos_w[0]), arr(arm.data.body_link_quat_w[0])]
        )
        if m:
            pts, pieces, cut_started = m.request("snapshot")
            particles.append(pts)
            sample_pieces.append(pieces)
            sample_cut.append(cut_started)
            cucumber.update(pts, pieces, cut_started)

    snapshot(0)
    for k in range(steps):
        if delta_control:
            phase = k % window
            if phase == 0:
                if nominal:
                    action = nominal.action(
                        surface_delta,
                        p,
                        r,
                        m.rest,
                        m.skin,
                        particles[-1],
                        sample_pieces[-1],
                        window * DT,
                        hold_lane=args.hold_lane,
                        finish=args.hold_lane and k // window >= decisions - 5,
                    )
                    phase_log.append(nominal.phase)
                    surface_motion.append(nominal.last_surface_displacement.copy())
                    reference_z.append(nominal.last_goal_z)
                    geometric_targets.append(nominal.geometric_target)
                elif policy is None:
                    action = actions[k // window]
                else:
                    action = policy(
                        dict(
                            time_s=k * DT,
                            blade_xyz_m=p.copy(),
                            blade_quat_xyzw=r.as_quat(),
                            joint_pos_rad=arr(arm.data.joint_pos[0, joint_ids]),
                            joint_vel_rad_s=arr(arm.data.joint_vel[0, joint_ids]),
                            joint_torque_command_Nm=arr(
                                arm.data.joint_effort_target[0, joint_ids]
                            ),
                            joint_torque_feedback_Nm=arr(
                                arm.root_physx_view.get_dof_projected_joint_forces()[
                                    0, joint_ids
                                ]
                            ),
                            wrist_wrench_hand_N_Nm=wrist.copy(),
                        )
                    )
                surface_delta.begin(p, r, action)
                if args.hold_lane:
                    nominal.align_lane(surface_delta)
                action_log.append(np.array(action, dtype=float, copy=True))
                action_starts.append(np.r_[p, r.as_quat()])
                end_p, end_r = surface_delta.target(1.0)
                action_goals.append(np.r_[end_p, end_r.as_quat()])
            pg, rg = surface_delta.target((phase + 1) / window)
        else:
            pg, rg = goal(k + 1)
        f = WORLD.apply(w[:3])
        # Hold the previous MPM world resultant over the full coupling interval.
        origin_world = ORIGIN + WORLD.apply(p)
        for substep in range(servo_steps):
            command(pg, rg, k * servo_steps + substep)
            _, r_world = pose(knife_id)
            com = arr(arm.data.body_com_pos_w[0, knife_id])
            torque = WORLD.apply(w[3:]) + np.cross(origin_world - com, f)
            arm.permanent_wrench_composer.set_forces_and_torques(
                tensor(r_world.inv().apply(f)[None, None, :]),
                tensor(r_world.inv().apply(torque)[None, None, :]),
                body_ids=[knife_id],
            )
            arm.write_data_to_sim()
            ctx.step(render=False)
            arm.update(servo_dt)
        p1, r1 = measured()
        torque_commands.append(arr(arm.data.joint_effort_target[0, joint_ids]))
        torque_feedback.append(
            arr(arm.root_physx_view.get_dof_projected_joint_forces()[0, joint_ids])
        )
        joint_velocities.append(arr(arm.data.joint_vel[0, joint_ids]))
        joint_position_targets.append(arr(arm.data.joint_pos_target[0, joint_ids]))
        if not np.isfinite(p1).all() or np.linalg.norm(p1 - p) > 0.004:
            raise RuntimeError("Invalid actual blade increment")
        w, j = (
            m.advance(
                p,
                r,
                p1,
                r1,
                args.case == "peel"
                and k < forward
                and (not nominal or nominal.phase != "withdraw"),
            )
            if m
            else (np.zeros(6), 1.0)
        )
        # Transfer moment to the hand-frame origin for the virtual wrist six-axis observation.
        hand, hrot = pose(hand_id)
        kw = ORIGIN + WORLD.apply(p1)
        fw = WORLD.apply(w[:3])
        wrist = (
            hrot.inv()
            .apply([fw, WORLD.apply(w[3:]) + np.cross(kw - hand, fw)])
            .reshape(-1)
        )
        low = (WORLD * r1).apply(verts)[:, 2].min() + kw[2] - fruit_asset.board_height
        min_clear = min(min_clear, low)
        data.append(
            np.r_[
                (k + 1) * DT,
                pg,
                p1,
                w,
                j,
                wrist,
                arr(arm.data.joint_pos[0, ctrl.joint_ids]),
                f,
                low,
                rg.as_quat(),
                r1.as_quat(),
            ]
        )
        p, r = p1, r1
        step_no = k + 1
        if step_no % 10 == 0 or step_no == steps:
            snapshot(step_no * DT)
        if step_no % 50 == 0:
            print(
                args.case,
                round(step_no * DT, 3),
                "local_y_mm",
                round(p[1] * 1000, 3),
                "Fy",
                round(w[1], 3),
                flush=True,
            )
        if nominal and step_no % window == 0 and nominal.retract_windows >= 5:
            break
    labels, broken = m.finish() if m else (np.empty(0, dtype=int), 0)
    signals = np.array(data)
    if not np.isfinite([torque_commands, torque_feedback, joint_velocities]).all():
        raise FloatingPointError("Non-finite Franka joint telemetry")
    decision_data = (
        dict(
            action_time_s=np.arange(len(action_log)) * window * DT,
            action_feed_mm_press_mm_pitch_deg=np.asarray(action_log),
            action_measured_start_xyz_quat_xyzw=np.asarray(action_starts),
            action_goal_xyz_quat_xyzw=np.asarray(action_goals),
        )
        if delta_control
        else {}
    )
    if nominal:
        decision_data.update(
            action_phase=phase_log,
            reference_material_z_m=reference_z,
            geometric_target_m=geometric_targets,
            intact_rind_displacement_m=surface_motion,
        )
    np.savez_compressed(
        out / "trajectory.npz",
        **decision_data,
        signals=signals,
        time_s=signals[:, 0],
        joint_names=[arm.joint_names[i] for i in joint_ids],
        joint_pos_rad=signals[:, 20:27],
        joint_vel_rad_s=joint_velocities,
        joint_torque_command_Nm=torque_commands,
        joint_torque_feedback_Nm=torque_feedback,
        joint_position_target_rad=joint_position_targets,
        wrist_wrench_hand_N_Nm=signals[:, 14:20],
        sample_s=samples,
        links=links,
        body_names=arm.body_names,
        particles=np.asarray(particles),
        sample_pieces=np.asarray(sample_pieces),
        sample_cut=np.asarray(sample_cut),
        board_height_m=fruit_asset.board_height,
        skin=m.skin if m else [],
        verts=verts,
        faces=faces,
        component_ids=labels,
        rest=m.rest if m else [],
        base=cfg.base_pos,
    )
    meta = dict(
        case=args.case,
        controller=args.controller,
        action_mode="nominal_plane"
        if args.hold_lane
        else ("measured_surface_delta" if delta_control else "reference"),
        control_hz=DEFAULT_CONTROL_HZ,
        wrench_coupling_delay_steps=1,
        robot_step_s=servo_dt,
        coupling_step_s=DT,
        joint_sample_step_s=DT,
        mpm_step_s=m.dt if m else None,
        wall_s=monotonic() - start,
        ticks=step_no,
        force_peak_N=float(np.linalg.norm(signals[:, 7:10], axis=1).max()),
        min_J=float(signals[:, 13].min()),
        min_board_clearance_mm=min_clear * 1000,
        cut_bonds=broken,
        component_sizes=sorted(np.bincount(labels).tolist(), reverse=True) if m else [],
        columns="time|target_xyz_m[3]|actual_xyz_m[3]|mpm_force_N[3]|moment_at_blade_Nm[3]|min_J|hand_frame_wrench[6]|q_arm[7]|applied_world_force_N[3]|board_clearance_m|target_quat_xyzw[4]|actual_quat_xyzw[4]",
    )
    if nominal:
        meta.update(
            nominal=True,
            nominal_pitch_deg=args.nominal_pitch,
            target_selection="legacy_lookahead"
            if args.legacy_lookahead
            else "ordered_waypoints",
            nominal_flesh_offset_mm=1.32,
            nominal_depth_mm=1000 * nominal.depth,
            nominal_translation_stiffness_N_per_m=args.nominal_stiffness
            if args.controller == "impedance"
            else None,
            withdrawal_command_finished=nominal.retract_windows >= 5,
            completed_withdrawal=bool(
                nominal.retract_windows >= 5
                and np.all(signals[-25:, 7:10] == 0)
                and p[1] > nominal.roof(p[2]) + 0.001
            ),
            hold_lane=args.hold_lane,
            force_integral_feed_limit_N=16.0 if args.hold_lane else 0.0,
            impedance_point="blade" if args.edge_servo else "hand",
            normal_integral_limit_N=18.0 if args.edge_servo else 0.0,
        )
    (out / "result.json").write_text(json.dumps(meta, indent=2))
    print("COMPLETE", meta, flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", choices=["air", "press", "peel", "air-peel"], required=True
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--controller", choices=["impedance", "diff_ik"], default="impedance"
    )
    parser.add_argument(
        "--impedance-hz",
        type=int,
        choices=(500, 1000),
        default=1000,
        help="Impedance servo frequency; 500 reproduces the earlier timing",
    )
    action_source = parser.add_mutually_exclusive_group()
    action_source.add_argument(
        "--nominal", action="store_true", help="Unperturbed closed-loop cucumber stroke"
    )
    parser.add_argument(
        "--edge-servo",
        action="store_true",
        help="Regulate impedance at the blade center for the nominal stroke",
    )
    parser.add_argument(
        "--hold-lane",
        action="store_true",
        help="Hold the fixture lane and sustain tangential tracking during the nominal stroke",
    )
    parser.add_argument(
        "--legacy-lookahead",
        action="store_true",
        help="Reproduce the archived nominal trials that advanced by longitudinal lookahead",
    )
    parser.add_argument("--nominal-pitch", type=float, default=32.0)
    parser.add_argument("--nominal-stiffness", type=float, default=2000.0)
    action_source.add_argument(
        "--actions",
        type=Path,
        help="JSON array of normalized height/pitch adjustments, one per 100 ms of peeling",
    )
    action_source.add_argument(
        "--delta-actions",
        type=Path,
        help="JSON sequence of [feed mm, press mm, pitch deg] from measured blade pose per 100 ms",
    )
    action_source.add_argument(
        "--policy",
        help="Python module:function taking current measurements and returning one physical-unit triple",
    )
    parser.add_argument(
        "--decisions", type=int, help="Number of 100 ms decisions for --policy"
    )
    parser.add_argument("--wall-limit-s", type=float, default=600)
    args = parser.parse_args()
    if args.hold_lane and not args.edge_servo:
        parser.error("--hold-lane requires --edge-servo")
    if args.edge_servo and (not args.nominal or args.controller != "impedance"):
        parser.error("--edge-servo requires --nominal with impedance")
    if args.nominal and (
        args.case != "peel"
        or not 0 < args.nominal_pitch < 80
        or not 0 < args.nominal_stiffness <= 5000
    ):
        parser.error(
            "--nominal requires peel, a pitch in (0,80) and a positive stiffness up to 5000 N/m"
        )
    if any([args.actions, args.delta_actions, args.policy]) and args.case not in (
        "peel",
        "air-peel",
    ):
        parser.error("Action sources are supported with peel and air-peel")
    if args.policy is not None:
        if (
            len(args.policy.split(":")) != 2
            or not all(args.policy.split(":"))
            or not args.decisions
            or args.decisions < 1
        ):
            parser.error("--policy requires module:function and --decisions > 0")
    elif args.decisions is not None:
        parser.error("--decisions requires --policy")
    args.record_motion = None
    return args


def run_app(args):
    args.worker_env = os.environ.copy()
    sys.argv = sys.argv[:1]
    sys.path[:0] = [
        str(CACHE / d)
        for d in (
            "deps",
            "EmbodiedSWE",
            "IsaacLab/source/isaaclab",
            "IsaacLab/source/isaaclab_assets",
            "IsaacLab/source/isaaclab_contrib",
        )
    ]
    from isaacsim import SimulationApp

    _app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
            "extra_args": ["--/app/extensions/registryEnabled=false"],
        },
        experience="/isaac-sim/apps/isaacsim.exp.base.python.kit",
    )
    try:
        run(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # This is a supervised one-shot Kit worker; its files and MPM process have already closed.
    # A live stage can block Kit teardown indefinitely on headless PhysX.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    from episode_budget import clock, run_in_budget

    run_in_budget(
        run_app, parse_args(), float(os.environ.get("PEELING_LAUNCH_UPTIME_S", clock()))
    )
