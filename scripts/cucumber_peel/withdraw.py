"""Append a short physical lift at the cut endpoint when the blade still contacts tissue."""

import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from material import dump, BASE
from arm import WORLD


def extended(case):
    cfg = json.loads((case / "config.json").read_text())
    if "nominal_exit_s" in cfg:
        return
    with np.load(case / "plan.npz") as z:
        p = dict(z)
    with np.load(case.parent / "reference.npz") as z:
        r = dict(z)
    with np.load(case / "stroke.npz") as z:
        s = dict(z)
    dt = 0.002
    t = np.arange(1, 501) * dt
    clock = p["time_s"]
    xyz = p["xyz_m"]
    rot = Rotation.from_quat(p["quat_xyzw"])
    t0 = clock[-1]
    ease = t**3 * (10 + t * (-15 + 6 * t))
    tangent = (xyz[-1] - xyz[-2]) / dt
    tail = 0.035 * (1 - np.exp(-t / 0.035))
    pos = xyz[-1] + tail[:, None] * tangent + ease[:, None] * [0, 0.045, 0]
    om = (rot[-1] * rot[-2].inv()).as_rotvec() / dt
    rots = Rotation.from_rotvec(tail[:, None] * om) * rot[-1]
    model = mj.MjModel.from_xml_path(str(BASE / "arm.xml"))
    state = mj.MjData(model)
    knife = model.body("Knife").id
    J = np.zeros((6, 7))
    q = r["q"][-1].copy()
    joints = []
    for x, rot_target in zip(WORLD.apply(pos) + r["origin"], WORLD * rots):
        for _ in range(12):
            state.qpos[:] = q
            mj.mj_forward(model, state)
            e = np.r_[
                x - state.xpos[knife],
                (
                    rot_target * Rotation.from_matrix(state.xmat[knife].reshape(3, 3)).inv()
                ).as_rotvec(),
            ]
            if np.linalg.norm(e) < 1e-8:
                break
            mj.mj_jacBody(model, state, J[:3], J[3:], knife)
            q += np.linalg.lstsq(J, e, rcond=1e-5)[0]
        else:
            raise ValueError("withdrawal IK")
        joints.append(q.copy())
    allq = np.vstack([r["q"], joints])
    fullclock = np.r_[clock, t0 + t]
    if (
        np.any((allq < model.jnt_range[:, 0]) | (allq > model.jnt_range[:, 1]))
        or np.max(np.abs(np.diff(allq, axis=0)) / (dt * r["q_limits"])) > 1.0
    ):
        raise ValueError("withdrawal joint range")
    p.update(
        time_s=fullclock,
        xyz_m=np.vstack([xyz, pos]),
        quat_xyzw=np.vstack([rot.as_quat(), rots.as_quat()]),
        phase=np.r_[p["phase"], np.repeat("exit", len(t))],
        depth_m=np.r_[p["depth_m"], p["depth_m"][-1] - (pos[:, 1] - pos[0, 1])],
    )
    r.update(time_s=fullclock, q=allq)
    s.update(trace=np.c_[fullclock, p["xyz_m"], p["quat_xyzw"]], phase=p["phase"])
    for dest, val in [
        (case / "plan.npz", p),
        (case / "stroke.npz", s),
        (case.parent / "reference.npz", r),
    ]:
        temp = dest.with_name(dest.stem + ".pending.npz")
        np.savez_compressed(temp, **val)
        temp.replace(dest)
    cfg.update(
        nominal_exit_s=float(t0), intervals=len(fullclock) - 1, duration_s=float(fullclock[-1])
    )
    dump(case / "config.json", cfg)
