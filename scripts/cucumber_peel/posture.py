"""Screen redundant elbow postures against measured blade loads at fixed tool poses."""

import argparse
import json
import os
import tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.cluster.vq import kmeans2
from panda import Panda, ROOT, WORLD
from material import canonical


def collision_checker(panda, case, ref, fruit_world=None):
    import fcl

    def convex(vertices):
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        tris = vertices[faces]
        norms = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        flip = np.einsum("ij,ij->i", norms, hull.equations[:, :3]) < 0
        faces[flip] = faces[flip, ::-1]
        return fcl.CollisionObject(
            fcl.Convex(vertices, len(faces), np.c_[np.full(len(faces), 3), faces].ravel())
        )

    base = ROOT / "configs/cucumber-peel"
    with np.load(base / "arm-hulls.npz") as data:
        names = data.files
        obs = [convex(data[key]) for key in names]
    boards = []
    for lo, hi in [
        ([-0.30257, -0.13000, 0.82355], [0.30015, 0.13, 0.84769]),
        ([-0.57482, -0.38068, -0.03468], [0.57482, 0.38068, 0.82378]),
        ref.get("stand_bounds_world_m", ([-0.19994, -0.78010, -0.00023], [0.19994, -0.37990, 0.85823])),
    ]:
        lo, hi = np.array(lo), np.array(hi)
        boards.append(fcl.CollisionObject(fcl.Box(*(hi - lo)), fcl.Transform((lo + hi) / 2)))
    if fruit_world is None:
        with np.load(case / "lineage.npz") as l, np.load(canonical(case) / "surface.npz") as sf:
            fruit_world = WORLD.apply(Rotation.from_euler("z", float(l["angle"])).apply(sf["v"]) + l["translation"]) + ref["origin"]
    boards.append(convex(fruit_world[ConvexHull(fruit_world).vertices]))
    pairs = [(ob, b) for i, ob in enumerate(obs) for j, b in enumerate(boards) if j != 2 or i >= 2]
    for i, ob in enumerate(obs):
        for j in range(i):
            if (i >= 7 and j >= 7) or (i <= 8 and i - j < 3) or (i > 8 and j >= 6):
                continue
            pairs.append((ob, obs[j]))
    req = fcl.DistanceRequest()

    def clearance(path, stop_below=0.001):
        gap = 0.05
        for q in path:
            frames = dict(zip(panda.link_names, panda.forward(q)))
            for key, (parent, local) in panda.fixed.items():
                frames[key] = frames[parent] @ local
            for name, ob in zip(names, obs):
                pose = frames[name]
                ob.setTransform(fcl.Transform(pose[:3, :3], pose[:3, 3]))
            for a, b in pairs:
                gap = min(gap, fcl.distance(a, b, req, fcl.DistanceResult()))
                if gap < stop_below:
                    return gap
        return gap

    return clearance


def search(case, loadfile, destination, speed_limit=1.8, measured_at_pose=False, earlier=None):
    with np.load(case.parent / "reference.npz") as z:
        ref = dict(z)
    with np.load(case / "plan.npz") as z:
        axial = z["xyz_m"][:, 2]
        phases = z["phase"]
        pos = WORLD.apply(z["xyz_m"]) + ref["origin"]
        rot = WORLD * Rotation.from_quat(z["quat_xyzw"])
    panda = Panda(case.parent / "reference.npz")
    bodies = panda.rigid_bodies(case)
    com = np.array([b["com"] for b in bodies][1:])
    masses = np.array([b["mass"] for b in bodies][1:])
    with np.load(loadfile) as data:
        loads = data["wrench_solver_N_Nm"][::6]
    loads = loads[np.linalg.norm(loads[:, :3], axis=1) > 5]
    scale = np.array([25, 35, 25, 1.3, 1.3, 1.3])
    centers, _ = kmeans2(loads / scale, 12, minit="++", seed=891)
    samples = loads[[np.argmin(np.linalg.norm(loads / scale - c, axis=1)) for c in centers]]
    samples = np.vstack([samples, loads[np.argmax(np.linalg.norm(loads[:, :3], axis=1))]])
    w = np.c_[WORLD.apply(samples[:, :3]), WORLD.apply(samples[:, 3:])]

    ids = np.unique(np.r_[0, np.arange(35, len(pos), 80), len(pos) - 1])
    start = int(np.argmin(abs(ids - min(520, len(pos) // 4))))
    windows = [w] * len(ids)
    if earlier is not None and not measured_at_pose:
        # Keep the location and phase of each measured wrench. A heavy entry load
        # on one cucumber shoulder is a poor estimate for the clear withdrawal.
        observations = []
        for source in (*earlier, loadfile):
            with np.load(source) as torques, np.load(source.parent / "controls.npz") as controls:
                observations.append(
                    (
                        controls["executed_trace"][1:, 3],
                        controls["phase"][1:],
                        torques["wrench_solver_N_Nm"],
                    )
                )
        for j, index in enumerate(ids):
            local = []
            for coords, phase, observed in observations:
                near = np.flatnonzero(
                    (phase == phases[index]) & (abs(coords - axial[index]) <= 0.008)
                )
                if not len(near):
                    continue
                ordered = near[np.argsort(np.linalg.norm(observed[near, :3], axis=1))]
                selected = ordered[
                    np.linspace(0, len(ordered) - 1, min(12, len(ordered))).astype(int)
                ]
                local.extend(observed[selected])
            if local:
                local = np.asarray(local)
                windows[j] = np.c_[WORLD.apply(local[:, :3]), WORLD.apply(local[:, 3:])]
    if measured_at_pose:
        with np.load(loadfile) as data, np.load(loadfile.parent / "controls.npz") as controls:
            observed = data["wrench_solver_N_Nm"]
            coord = controls["nominal_sample"][1:]
        start = int(np.argmin(abs(ids - coord[-1])))
        stride = np.median(np.diff(ids))
        for j, index in enumerate(ids):
            if index > coord[-1] + stride:
                continue
            near = np.flatnonzero(abs(coord - index) < stride)
            if not len(near):
                near = np.array([np.argmin(abs(coord - index))])
            selected = near[np.linspace(0, len(near) - 1, len(samples) - 1).astype(int)]
            peak = near[np.argmax(np.linalg.norm(observed[near, :3], axis=1))]
            forces = observed[np.r_[selected, peak]]
            windows[j] = np.c_[WORLD.apply(forces[:, :3]), WORLD.apply(forces[:, 3:])]

    def effort(q, j):
        links = panda.forward(q)[1:]
        centres = np.einsum("nij,nj->ni", links[:, :3, :3], com) + links[:, :3, 3]
        gravity = np.empty(7)
        for i in range(7):
            jac = np.cross(links[i, :3, 2], centres[i:] - links[i, :3, 3])
            gravity[i] = jac[:, 2] @ masses[i:] * 9.81
        _, J = panda.geometry(q)
        return np.max(np.abs(gravity - windows[j] @ J) / panda.effort, axis=1)

    anchor = ids[start]
    lo = panda.limits[:, 0] + 0.02
    hi = panda.limits[:, 1] - 0.02

    def ik(i, seed):
        try:
            q = panda.ik(seed, pos[i], rot[i], iterations=36)
        except (ValueError, np.linalg.LinAlgError):
            return None
        return q if np.all((q > lo) & (q < hi)) else None

    def score(path):
        by_position = [effort(q, j) for j, q in enumerate(path)]
        risks = np.concatenate(by_position)
        stalled_risk = (
            np.percentile(np.concatenate(by_position[max(0, start - 1) : start + 2]), 90)
            if measured_at_pose else 0.0
        )
        return stalled_risk + (
            np.percentile(risks, 90) + 0.30 * np.percentile(risks, 99) + 0.38 * np.mean(risks > 1)
        )

    original = ref["q"][ids]
    seeds = [original[start]]
    for sign in (-1, 1):
        q = original[start].copy()
        last = None
        for _ in range(35):
            _, J = panda.geometry(q)
            null = np.linalg.svd(J)[2][-1]
            if last is not None and null @ last < 0:
                null = -null
            last = null
            q = ik(anchor, q + sign * 0.16 * null)
            if q is None:
                break
            seeds.append(q.copy())
    rng = np.random.default_rng(108)
    for _ in range(140):
        q = ik(anchor, rng.uniform(lo, hi))
        if q is not None and min(np.linalg.norm(t - q) for t in seeds) > 0.22:
            seeds.append(q)
    candidates = [(score(original), original)]
    print("elbow seed count", len(seeds), flush=True)
    for seed in seeds:
        for steer in (False, True):
            qs = np.empty_like(original)
            qs[start] = seed
            valid = True
            for direction in (-1, 1):
                q = seed
                for j in range(start + direction, -1 if direction < 0 else len(ids), direction):
                    _, J = panda.geometry(q)
                    null = np.linalg.svd(J)[2][-1]
                    options = []
                    for offset in (0.0, -0.19, 0.19, -0.38, 0.38) if steer else (0.0,):
                        nxt = ik(ids[j], q + offset * null)
                        if nxt is None or max(abs(nxt - q)) > 0.9:
                            continue
                        if steer:
                            margin = min(np.min(nxt - lo), np.min(hi - nxt))
                            cost = (
                                np.percentile(effort(nxt, j), 80)
                                + 0.024 / (margin + 0.025)
                                + 0.055 * abs(offset)
                            )
                        else:
                            cost = 0.0
                        options.append((cost, nxt))
                    if not options:
                        valid = False
                        break
                    q = min(options, key=lambda row: row[0])[1]
                    qs[j] = q
                if not valid:
                    break
            if valid:
                candidates.append((score(qs), qs))
    clearance = collision_checker(panda, case, ref)
    for value, qs in sorted(candidates, key=lambda x: x[0]):
        gap = clearance(qs)
        if gap < 0.002:
            continue
        axis = np.arange(len(pos))
        seed = np.stack([np.interp(axis, ids, col) for col in qs.T], axis=1)
        dense = np.array([panda.ik(q, x, r) for q, x, r in zip(seed, pos, rot)])
        if np.any((dense < lo) | (dense > hi)):
            continue
        speed = np.max(abs(np.diff(dense, axis=0)) / (0.002 * ref["q_limits"]))
        print(
            "candidate",
            round(value, 3),
            "speed",
            round(float(speed), 3),
            "gap",
            round(gap * 1000, 2),
            flush=True,
        )
        if speed > speed_limit:
            continue
        gap = clearance(dense[::12])
        if gap < 0.002:
            continue
        np.savez_compressed(destination, **dict(ref, q=dense))
        report = dict(
            original_score=score(original),
            selected_score=float(value),
            min_sampled_clearance_mm=gap * 1000,
            max_nominal_velocity_ratio=float(speed),
            full_routes=len(candidates),
            load_matched_to_observed_pose=measured_at_pose,
            load_history=[source.parent.parent.name for source in (*(earlier or ()), loadfile)],
            search_anchor_nominal_sample=int(anchor),
            solver_frame_load_samples=samples.tolist(),
        )
        destination.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            {k: v for k, v in report.items() if k != "solver_frame_load_samples"},
            flush=True,
        )
        return report
    raise ValueError("No collision-screened posture within nominal joint limits")


def retime_for_joint_speed(data, reference, cfg):
    """Slow the same Cartesian path around a fast elbow motion before simulating it."""
    from scipy import ndimage
    from scipy.spatial.transform import Slerp

    with (
        np.load(reference) as z,
        np.load(data / "plan.npz") as p,
        np.load(data / "stroke.npz") as s,
    ):
        ref, plan, stroke = dict(z), dict(p), dict(s)
    dt = cfg["control_s"]
    fraction = np.max(abs(np.diff(ref["q"], axis=0)) / (dt * ref["q_limits"]), axis=1)
    scale = np.maximum(
        1.0, ndimage.gaussian_filter1d(ndimage.maximum_filter1d(fraction / 0.9, 65), 10)
    )
    scale = np.maximum(scale, fraction / 0.9)
    stretched = np.r_[0.0, np.cumsum(dt * scale)]
    t = np.arange(int(np.ceil(stretched[-1] / dt)) + 1) * dt
    stretched *= t[-1] / stretched[-1]
    axis = np.arange(len(stretched))
    idx = np.interp(t, stretched, axis)

    def interp(arr):
        return np.stack([np.interp(idx, axis, col) for col in arr.T], axis=1)

    q = interp(ref["q"])
    xyz = interp(plan["xyz_m"])
    quat = Slerp(axis, Rotation.from_quat(plan["quat_xyzw"]))(idx).as_quat()
    phase = plan["phase"][np.ceil(idx).astype(int)]
    cfg.update(
        intervals=len(t) - 1,
        duration_s=float(t[-1]),
        nominal_exit_s=float(np.interp(cfg["nominal_exit_s"], plan["time_s"], stretched)),
        nominal_speed_ratio=float(np.max(abs(np.diff(q, axis=0)) / (dt * ref["q_limits"]))),
    )
    if cfg["nominal_speed_ratio"] > 1.0:
        raise ValueError("The retimed arm path exceeds a nominal joint velocity limit")
    ref.update(q=q, time_s=t)
    plan.update(
        xyz_m=xyz,
        quat_xyzw=quat,
        phase=phase,
        time_s=t,
        depth_m=np.interp(idx, axis, plan["depth_m"]),
    )
    stroke.update(trace=np.c_[t, xyz, quat], phase=phase)
    for target, values in (
        (reference, ref),
        (data / "plan.npz", plan),
        (data / "stroke.npz", stroke),
    ):
        # Plan and material inputs can be hardlinked to the preceding diagnostic trial.
        temporary = target.with_name(target.stem + ".retimed.npz")
        np.savez_compressed(temporary, **values)
        temporary.replace(target)


def retry_stalled(case, attempt):
    """Retain the failed trial and replay the same Cartesian path from the same material."""
    from material import dump

    output = case.parent.parent
    rejected = output / "diagnostics" / (case.parent.name + "-stalled-posture")
    rejected.parent.mkdir(exist_ok=True)
    config = json.loads((case / "config.json").read_text())
    if rejected.exists():
        angle = round(np.degrees(config["fruit_angle_rad"]))
        rejected = rejected.with_name(f"{rejected.name}-{angle:03d}deg")

    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / case.parent.name
        data = stage / "data"
        data.mkdir(parents=True)
        for name in (
            "lineage.npz",
            "initial.npz",
            "stroke.npz",
            "plan.npz",
            "material-start.npz",
        ):
            os.link(case / name, data / name)
        if (case / "kitchen-heights.npz").is_file():
            os.link(case / "kitchen-heights.npz", data / "kitchen-heights.npz")
        if (case / "route-screen.json").is_file():
            os.link(case / "route-screen.json", data / "route-screen.json")
        loadfile = attempt / "joint-torques.npz"
        metrics = search(case, loadfile, stage / "reference.npz", measured_at_pose=True)
        if metrics["selected_score"] >= metrics["original_score"] - 1e-6:
            return False
        config.update(
            posture_retry=True,
            nominal_speed_ratio=metrics["max_nominal_velocity_ratio"],
            posture_load_source=str(
                (rejected / "data" / loadfile.relative_to(case)).relative_to(output)
            ),
        )
        if metrics["max_nominal_velocity_ratio"] > 1.0:
            retime_for_joint_speed(data, stage / "reference.npz", config)
        dump(data / "config.json", config)
        case.parent.rename(rejected)
        try:
            stage.rename(case.parent)
        except OSError:
            rejected.rename(case.parent)
            raise
    print(
        f"Retrying the same cut with a load-screened elbow posture; prior trial in {rejected}",
        flush=True,
    )
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("case", "loadfile", "destination"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    search(args.case, args.loadfile, args.destination)
