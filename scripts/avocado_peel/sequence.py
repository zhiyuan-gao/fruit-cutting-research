"""Join the eight calibrated blade paths and roll one rigid avocado between cuts."""

import json

import numpy as np
from pxr import Usd, UsdGeom
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp

from panda import DT, ROOT, WORLD, Panda
from peeling_env.fruit import PATCHES

EXPERT = ROOT / "configs/avocado-peel"


def episode_scale(folder):
    spec = folder / "shape.json"
    if not spec.is_file():
        return np.ones(3)
    scale = np.asarray(json.loads(spec.read_text())["scale_xyz"], dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"Invalid fruit dimensions in {spec}")
    return scale


class FruitPlacement:
    """Rotate about the model's long axis and support its reference hull on the board."""

    def __init__(self, scale=(1.0, 1.0, 1.0)):
        stage = Usd.Stage.Open(str(ROOT / "assets/models/avocado.usdz"))
        peel = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Peel")
        vertices = np.asarray(peel.GetPointsAttr().Get())
        self.center = (vertices.min(0) + vertices.max(0)) / 2
        self.scale = np.asarray(scale, dtype=float)
        yz = ((vertices - self.center) * self.scale)[:, 1:]
        self.hull = yz[ConvexHull(yz).vertices]
        with np.load(EXPERT / "reference.npz") as reference:
            self.origin = reference["origin"]
        self.anchor = np.asarray(PATCHES["avocado"][0])
        self.center_world = self.center - self.anchor + self.origin
        self.board = vertices[:, 2].min() + self.origin[2] - self.anchor[2]

    def transform(self, angle):
        rotation = Rotation.from_euler("x", -angle)
        heights = self.hull[:, 1] * np.cos(angle) - self.hull[:, 0] * np.sin(angle)
        center = self.center_world.copy()
        center[2] = self.board - heights.min()
        return rotation, center - rotation.apply(self.center)


def smooth_segment(start, end, speed_limits, min_duration):
    # Quintic interpolation has zero endpoint velocity and peak slope 1.875.
    duration = max(min_duration, 1.875 * np.max(abs(end - start) / speed_limits) / 0.7)
    steps = int(np.ceil(duration / DT))
    u = np.arange(1, steps + 1) / steps
    s = u**3 * (10 + u * (-15 + 6 * u))
    return start + s[:, None] * (end - start), s


def raised(arm, q):
    pose = arm.geometry(q)[0]
    xyz = pose[:3, 3].copy()
    xyz[2] = 1.005
    return arm.ik(q, xyz, Rotation.from_matrix(pose[:3, :3]))


def overhead_transfer(arm, start, end, speed_limits):
    poses = np.stack([arm.geometry(q)[0] for q in (start, end)])
    orientation = Slerp([0, 1], Rotation.from_matrix(poses[:, :3, :3]))
    knots = np.linspace(0, 1, 81)
    joints = []
    for u, rotation in zip(knots, orientation(knots)):
        seed = (1-u) * start + u * end
        xyz = (1-u) * poses[0, :3, 3] + u * poses[1, :3, 3]
        joints.append(arm.ik(seed, xyz, rotation))
    curve = CubicSpline(knots, joints)
    # Choose the duration from the velocity of the time-scaled joint spline.
    u = np.linspace(0, 1, 1001)
    s = u**3 * (10 + u * (-15 + 6*u))
    rate = np.abs(curve(s, 1)) * (30*u**2*(1-u)**2)[:, None]
    duration = max(1.5, np.max(rate / speed_limits) / 0.7)
    _, fraction = smooth_segment(start, end, speed_limits, duration)
    return curve(fraction), fraction


def targets(scale=(1.0, 1.0, 1.0)):
    arm = Panda(EXPERT / "reference.npz")
    placement = FruitPlacement(scale)
    with np.load(EXPERT / "reference.npz") as ref, np.load(EXPERT / "sequence.npz") as data:
        dt = ref["time_s"][1]
        speed_limits = ref["q_limits"]
        first = ref["q"]
        lanes = [first] + [data[f"q_{i}"] for i in range(2, 9)]
        angles = np.unwrap(data["angle_rad"])
        translations = data["translation_m"]
    q_blocks, angle_blocks, chapters = [], [], []
    total = 0
    for i, (lane, angle) in enumerate(zip(lanes, angles)):
        rotation, shift = placement.transform(angle)
        old_shift = placement.origin + WORLD.apply(translations[i]) - rotation.apply(placement.anchor)
        # Reproduce each archived tip pose relative to the fruit, including the
        # small height change from supporting rigid geometry on the board.
        changed_shape = np.any(placement.scale != 1)
        if i or changed_shape:
            # Map the original knife origin between the two fruit frames. Transport
            # the blade edge and feed tangent separately, keeping a rigid tool frame.
            axes = rotation.as_matrix()
            stretch = (axes * placement.scale) @ axes.T
            old_center = rotation.apply(placement.center) + old_shift
            new_center = rotation.apply(placement.center) + shift
            retargeted = []
            q = first[0]
            for archived in lane:
                pose = arm.geometry(archived)[0]
                xyz = new_center + stretch @ (pose[:3, 3] - old_center)
                ori = pose[:3, :3]
                if changed_shape:
                    edge = stretch @ ori[:, 0]
                    edge /= np.linalg.norm(edge)
                    normal = np.cross(stretch @ ori[:, 2], edge)
                    normal /= np.linalg.norm(normal)
                    ori = np.column_stack((edge, normal, np.cross(edge, normal)))
                q = arm.ik(q, xyz, Rotation.from_matrix(ori))
                retargeted.append(q)
            lane = np.stack(retargeted)
        if i:
            last = q_blocks[-1][-1]
            lift = raised(arm, last)
            over = raised(arm, lane[0])
            up, _ = smooth_segment(last, lift, speed_limits, 0.75)
            transfer, fraction = overhead_transfer(arm, lift, over, speed_limits)
            down, _ = smooth_segment(over, lane[0], speed_limits, 1.0)
            q_blocks.extend([up, transfer, down])
            angle_blocks.extend([np.full(len(up), angles[i-1]),
                                 angles[i-1] + fraction * (angle - angles[i-1]),
                                 np.full(len(down), angle)])
            start = total - 1
            cut_start = start + len(up) + len(transfer) + len(down)
            total = cut_start + 1
            lane = lane[1:]  # The descent already produced the initial cut pose.
        else:
            start = cut_start = 0
            if not changed_shape:
                np.testing.assert_allclose(shift, old_shift, atol=1e-8)
        q_blocks.append(lane)
        angle_blocks.append(np.full(len(lane), angle))
        total += len(lane)
        chapters.append([start, cut_start, total - 1])
    q = np.concatenate(q_blocks)
    if np.any(q <= arm.limits[:, 0]) or np.any(q >= arm.limits[:, 1]):
        raise ValueError("The continuous path exceeds a Panda joint limit")
    if np.max(abs(np.diff(q, axis=0)) / (dt * speed_limits)) > 1:
        raise ValueError("The continuous path exceeds a Panda speed limit")
    return q, np.arange(len(q)) * dt, np.concatenate(angle_blocks), np.array(chapters)
