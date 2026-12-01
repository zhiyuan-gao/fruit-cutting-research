"""Torque-driven Panda carrying the calibrated blade, with 500 Hz explicit MPM coupling."""

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj
import trimesh

WORLD = R.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
DT = 0.002
ROOT = Path.cwd()
URDF = ROOT / ".cache/franka/EmbodiedSWE/robobench/robots/assets/franka/panda_kinematics.urdf"


def fmt(values):
    return " ".join(f"{v:.15g}" for v in values)


def quat(r):
    return fmt(np.roll(r.as_quat(), 1))


def trans(row):
    return row[:3], R.from_quat(np.roll(row[3:], -1))


def attrs(row):
    return dict(pos=fmt(row[:3]), quat=fmt(row[3:]))


def relative(parent, child):
    p, r = trans(parent)
    t, s = trans(child)
    return dict(pos=fmt(r.inv().apply(t - p)), quat=quat(r.inv() * s))


def build(case, base, names):
    urdf = ET.parse(URDF).getroot()
    cfg = ET.Element("mujoco", model="Panda with peeling knife")
    ET.SubElement(cfg, "compiler", angle="radian", fusestatic="false")
    ET.SubElement(cfg, "option", timestep=".0005", gravity="0 0 -9.81", integrator="implicitfast")
    w = ET.SubElement(cfg, "worldbody")
    motors = ET.SubElement(cfg, "actuator")
    refs = dict(zip(names, base))
    chain = {
        "panda_link0": ET.SubElement(w, "body", name="panda_link0", **attrs(refs["panda_link0"]))
    }
    limits = []
    for j in urdf.findall("joint"):
        name = j.find("child").get("link")
        parent = j.find("parent").get("link")
        o = j.find("origin")
        xy = dict(
            pos=o.get("xyz"),
            quat=quat(R.from_euler("xyz", np.fromstring(o.get("rpy", "0 0 0"), sep=" "))),
        )
        if "finger" in name:
            xy = relative(refs[parent], refs[name])
        link = ET.SubElement(chain[parent], "body", name=name, **xy)
        chain[name] = link
        if j.get("type") == "revolute":
            lim = j.find("limit")
            axis = j.find("axis").get("xyz")
            jid = j.get("name")
            ET.SubElement(
                link,
                "joint",
                name=jid,
                type="hinge",
                axis=axis,
                armature="0.1",
                damping="1",
                range=f"{lim.get('lower')} {lim.get('upper')}",
                limited="true",
            )
            limit = float(lim.get("effort"))
            limits.append(limit)
            ET.SubElement(
                motors,
                "motor",
                name="motor_" + jid,
                joint=jid,
                gear="1",
                ctrllimited="true",
                ctrlrange=fmt([-limit, limit]),
            )
    for l in urdf.findall("link"):
        ix = l.find("inertial")
        if ix is None or l.get("name") == "panda_link0":
            continue
        inertia = ix.find("inertia")
        assert np.allclose(np.fromstring(ix.find("origin").get("rpy", "0 0 0"), sep=" "), 0)
        ET.SubElement(
            chain[l.get("name")],
            "inertial",
            pos=ix.find("origin").get("xyz"),
            mass=ix.find("mass").get("value"),
            fullinertia=" ".join(
                inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
            ),
        )
    knife = ET.SubElement(
        chain["panda_hand"], "body", name="Knife", **relative(refs["panda_hand"], refs["Knife"])
    )
    with np.load(case / "stroke.npz") as s:
        mesh = trimesh.Trimesh(s["verts"], s["faces"], process=False)
    mesh.density = 0.18 / mesh.volume
    I = mesh.moment_inertia
    ET.SubElement(
        knife,
        "inertial",
        mass=".18",
        pos=fmt(mesh.center_mass),
        fullinertia=fmt(I[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )
    xml = ET.tostring(cfg, encoding="unicode")
    (case / "arm.xml").write_text(xml)
    return mj.MjModel.from_xml_string(xml), np.asarray(limits)


class Arm:
    def __init__(self, case):
        with np.load(case.parent / "reference.npz") as r:
            self.ref = r["q"]
            self.origin = r["origin"]
            self.vel_lim = r["q_limits"]
            self.names = r["names"].tolist()
            self.model, self.limit = build(case, r["base_and_mount_poses"], self.names)
        with np.load(case / "plan.npz") as p:
            self.target = p["xyz_m"]
            self.rot = R.from_quat(p["quat_xyzw"])
        m = self.model
        self.d, self.ik = mj.MjData(m), mj.MjData(m)
        self.d.qpos[:] = self.ref[0]
        mj.mj_forward(m, self.d)
        self.bodies = [m.body(n).id for n in self.names]
        self.blade = m.body("Knife").id
        self.J = np.zeros((6, 7))
        self.M = np.zeros((7, 7))
        self.prev_ref = self.ref[0].copy()
        self.prev_vel = np.zeros(7)
        self.cmd_avg = np.zeros(7)
        self.applied_avg = np.zeros(7)
        self.peak_ratio = 0.0
        p, r = self.pose()
        assert (
            np.linalg.norm(p - self.target[0]) < 2e-6 and (r.inv() * self.rot[0]).magnitude() < 1e-5
        )

    def pose(self):
        return WORLD.inv().apply(
            self.d.xpos[self.blade] - self.origin
        ), WORLD.inv() * R.from_matrix(self.d.xmat[self.blade].reshape(3, 3))

    def links(self):
        return np.c_[self.d.xpos[self.bodies], self.d.xquat[self.bodies]]

    def step(self, i, off, wrench):
        d = self.d
        m = self.model
        b = self.blade
        qref = self.ref[i].copy()
        target = self.origin + WORLD.apply(self.target[i] - [0, off, 0])
        rot = WORLD * self.rot[i]
        for _ in range(3):
            self.ik.qpos[:] = qref
            mj.mj_forward(m, self.ik)
            err = np.r_[
                target - self.ik.xpos[b],
                (rot * R.from_matrix(self.ik.xmat[b].reshape(3, 3)).inv()).as_rotvec(),
            ]
            if np.linalg.norm(err) < 2e-8:
                break
            mj.mj_jacBody(m, self.ik, self.J[:3], self.J[3:], b)
            qref += np.linalg.lstsq(self.J, err, rcond=1e-5)[0]
        vref = np.clip((qref - self.prev_ref) / DT, -self.vel_lim * 0.9, self.vel_lim * 0.9)
        acc = np.clip((vref - self.prev_vel) / DT, -20.0, 20.0)
        load = np.r_[WORLD.apply(wrench[:3]), WORLD.apply(wrench[3:])]
        req = []
        applied = []
        sub_ratios = []
        for k in range(4):
            mj.mj_jacBody(m, d, self.J[:3], self.J[3:], b)
            tau_ext = self.J.T @ load
            d.qfrc_applied[:] = tau_ext
            mj.mj_fullM(m, d, self.M)
            local_ref = self.prev_ref + ((k + 1) / 4) * (qref - self.prev_ref)
            a = acc + 140**2 * (local_ref - d.qpos) + 2 * 140 * (vref - d.qvel)
            cmd = self.M @ a + d.qfrc_bias - 0.98 * tau_ext
            d.ctrl[:] = cmd
            mj.mj_step(m, d)
            req.append(cmd.copy())
            applied.append(d.qfrc_actuator.copy())
            sub_ratios.append(np.max(np.abs(d.qvel) / self.vel_lim))
            mj.mj_forward(m, d)
        self.sub_cmd = np.array(req)
        self.sub_applied = np.array(applied)
        self.cmd_avg = self.sub_cmd.mean(axis=0)
        self.applied_avg = self.sub_applied.mean(axis=0)
        self.peak_ratio = max(sub_ratios)
        self.prev_ref = qref
        self.prev_vel = vref
        return self.pose()


if __name__ == "__main__":
    import sys

    a = Arm(Path(sys.argv[1]))
    e = []
    s = []
    for i in range(1, len(a.ref)):
        p, r = a.step(i, 0.0, np.zeros(6))
        e.append(np.linalg.norm(p - a.target[i]))
        s.append(a.peak_ratio)
    print("air run maximum tracking error (mm), speed ratio", max(e) * 1000, max(s))
