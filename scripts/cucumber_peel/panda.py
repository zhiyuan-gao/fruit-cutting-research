"""Kinematics and mass properties of the calibrated Panda from its pinned URDF."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / ".cache/franka/EmbodiedSWE/robobench/robots/assets/franka/panda_kinematics.urdf"
WORLD = R.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
DT = 0.002


def transform(pos, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation.as_matrix()
    result[:3, 3] = pos
    return result


def from_pose(row):
    return transform(row[:3], R.from_quat(np.roll(row[3:], -1)))


def xyz(node, key):
    return np.fromstring(node.get(key, "0 0 0"), sep=" ")


class Panda:
    def __init__(self, reference):
        with np.load(reference) as ref:
            self.names = ref["names"].tolist()
            saved = dict(zip(self.names, map(from_pose, ref["base_and_mount_poses"])))
        self.base = saved["panda_link0"]
        self.urdf = ET.parse(URDF).getroot()
        self.joints = []
        self.effort = []
        limits = []
        self.fixed = {}
        for joint in self.urdf.findall("joint"):
            child = joint.find("child").get("link")
            parent = joint.find("parent").get("link")
            origin = joint.find("origin")
            local = transform(xyz(origin, "xyz"), R.from_euler("xyz", xyz(origin, "rpy")))
            if joint.get("type") == "revolute":
                np.testing.assert_array_equal(xyz(joint.find("axis"), "xyz"), [0, 0, 1])
                self.joints.append(local)
                lim = joint.find("limit")
                limits.append([float(lim.get("lower")), float(lim.get("upper"))])
                self.effort.append(float(lim.get("effort")))
            else:
                if "finger" in child:
                    local = np.linalg.inv(saved[parent]) @ saved[child]
                self.fixed[child] = (parent, local)
        self.fixed["Knife"] = ("panda_hand", np.linalg.inv(saved["panda_hand"]) @ saved["Knife"])
        self.limits = np.asarray(limits)
        self.effort = np.array(self.effort)
        self.link_names = [f"panda_link{i}" for i in range(8)]
        self.tool = np.eye(4)
        for name in ("panda_link8", "panda_hand", "Knife"):
            self.tool = self.tool @ self.fixed[name][1]

    def forward(self, q):
        c, s = np.cos(q), np.sin(q)
        joint_z = np.tile(np.eye(4), (7, 1, 1))
        joint_z[:, 0, 0] = joint_z[:, 1, 1] = c
        joint_z[:, 0, 1] = -s
        joint_z[:, 1, 0] = s
        links = [self.base]
        for local in self.joints @ joint_z:
            links.append(links[-1] @ local)
        return np.array(links)

    def geometry(self, q):
        links = self.forward(q)
        knife = links[-1] @ self.tool
        axes = links[1:, :3, 2]
        J = np.vstack([np.cross(axes, knife[:3, 3] - links[1:, :3, 3]).T, axes.T])
        return knife, J

    def ik(self, q, pos, rot, iterations=28):
        q = q.copy()
        for _ in range(iterations):
            tip, J = self.geometry(q)
            err = np.r_[pos - tip[:3, 3], (rot * R.from_matrix(tip[:3, :3]).inv()).as_rotvec()]
            if np.linalg.norm(err) < 1e-8:
                return q
            delta = np.linalg.lstsq(J, err, rcond=1e-5)[0]
            q += delta / max(1.0, np.max(np.abs(delta)) / 0.12)
        tip, _ = self.geometry(q)
        if (
            np.linalg.norm(tip[:3, 3] - pos) > 2e-6
            or (rot * R.from_matrix(tip[:3, :3]).inv()).magnitude() > 1e-5
        ):
            raise ValueError("Unreachable knife target")
        return q

    def link_poses(self, links):
        frames = dict(zip(self.link_names, links))
        for name, (parent, local) in self.fixed.items():
            frames[name] = frames[parent] @ local
        values = np.array([frames[n] for n in self.names])
        return np.c_[
            values[:, :3, 3], np.roll(R.from_matrix(values[:, :3, :3]).as_quat(), 1, axis=1)
        ]

    def rigid_bodies(self, case):
        import trimesh

        links = self.forward(np.zeros(7))
        frames = dict(zip(self.link_names, links))
        for name, (parent, local) in self.fixed.items():
            frames[name] = frames[parent] @ local
        props = {}
        for link in self.urdf.findall("link"):
            inertial = link.find("inertial")
            if inertial is None:
                continue
            t = inertial.find("inertia")
            I = np.array(
                [[float(t.get("i" + a + b) or t.get("i" + b + a)) for b in "xyz"] for a in "xyz"]
            )
            props[link.get("name")] = (
                float(inertial.find("mass").get("value")),
                xyz(inertial.find("origin"), "xyz"),
                I,
            )
        with np.load(case / "stroke.npz") as data:
            if "tool_mass_kg" in data:
                props["Knife"] = (float(data["tool_mass_kg"]), data["tool_com_m"], data["tool_inertia_kg_m2"])
            else:
                mesh = trimesh.Trimesh(data["verts"], data["faces"], process=False)
                mesh.density = 0.18 / mesh.volume
                props["Knife"] = (0.18, mesh.center_mass, mesh.moment_inertia)
        bodies = []
        for i, name in enumerate(self.link_names):
            masses = []
            centres = []
            tensors = []
            for key in [name] if i < 7 else [name] + [k for k in self.fixed if k in props]:
                m, com, I = props[key]
                rel = np.linalg.inv(links[i]) @ frames[key]
                rot = rel[:3, :3]
                masses.append(m)
                centres.append(rot @ com + rel[:3, 3])
                tensors.append(rot @ I @ rot.T)
            total = sum(masses)
            center = np.average(centres, weights=masses, axis=0)
            tensor = np.sum(tensors, axis=0)
            for m, delta in zip(masses, centres - center):
                tensor += m * (np.eye(3) * delta.dot(delta) - np.outer(delta, delta))
            diag, axes = np.linalg.eigh(tensor)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            bodies.append(
                dict(
                    name=name,
                    frame=links[i],
                    mass=total,
                    com=center,
                    inertia=diag,
                    axes=R.from_matrix(axes).as_quat(),
                )
            )
        return bodies
