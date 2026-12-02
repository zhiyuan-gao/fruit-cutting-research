"""Restore a measured end-of-interval state; optionally refine only the material clock."""

import json
import numpy as np

REGULAR_CHECKPOINT_INTERVALS = 500


def prefix_steps(path, interval):
    """Count physical substeps across checkpoint branches with different step sizes."""
    config = json.loads((path / "config.json").read_text())
    native = config["substeps_per_interval"] * config.get("native_factor", 1)
    if not (path / "launch.json").exists():
        return interval * native
    launch = json.loads((path / "launch.json").read_text())
    start = launch["step"]
    if not start or not launch["parent"]:
        return interval * native
    return (
        prefix_steps((path / launch["parent"]).resolve(), min(start, interval))
        + max(0, interval - start) * native
    )


def load_state(parent, step, case, sim, robot, recovery, factor):
    # A withdrawal branch may extend the plan but must reproduce the material and every input in the saved prefix.
    parent_config = json.loads((parent / "config.json").read_text())
    if (parent_config.get("cut_topology") == "bond_stencil") != sim.cut_stencil:
        raise ValueError("Checkpoint uses a different rule for material connectivity")
    for name in ("initial.npz", "lineage.npz"):
        if not (parent / name).samefile(case / name):
            raise ValueError(f"Checkpoint material differs: {name}")
    with np.load(parent / "controls.npz") as controls:
        # A slowed feed may have consumed fewer nominal samples than actual control steps.
        used = (
            int(np.ceil(controls["nominal_sample"][: step + 1].max()))
            if "nominal_sample" in controls
            else step
        )
    for name, keys in [
        ("plan.npz", ("time_s", "xyz_m", "quat_xyzw", "phase", "depth_m")),
        ("../reference.npz", ("q", "time_s")),
    ]:
        with np.load(parent / name) as old, np.load(case / name) as new:
            for k in keys:
                np.testing.assert_allclose(
                    old[k][: used + 1], new[k][: used + 1], rtol=0, atol=1e-12
                ) if old[k].dtype.kind != "U" else np.testing.assert_array_equal(
                    old[k][: used + 1], new[k][: used + 1]
                )
    with (
        np.load(parent.parent / "reference.npz") as old,
        np.load(case.parent / "reference.npz") as new,
    ):
        for k in ("origin", "base_and_mount_poses"):
            np.testing.assert_array_equal(old[k], new[k])
    with np.load(parent / f"state-{step}.npz") as ck:
        old_factor = parent_config.get("native_factor", 1)
        ratio = factor / old_factor
        sim.tick = round(int(ck["tick"]) * ratio)
        dynamic = (
            "x",
            "v",
            "F",
            "side",
            "piece",
            "index",
            "anchor",
            "broken",
            "engaged",
            "blade_cut_endpoint",
            "opened_bonds",
            "work",
            "tool_n",
            "tool_u",
            "pcount",
            "partner",
            "pair_n",
            "pair_u",
            "max_count",
            "bin_peak",
            "counter",
            "gv",
            "gd",
        )
        for field in dynamic:
            value = ck[field]
            if field in ("counter", "engaged", "broken"):
                # The zero sentinel is intact. Round a positive event towards its
                # next coarse tick, preserving both causality and that sentinel.
                value = np.ceil(value * ratio).astype(value.dtype)
            gpu = getattr(sim, field)
            if np.ndim(value) == 0:
                gpu[None] = np.asarray(value).item()
            else:
                gpu.from_numpy(np.ascontiguousarray(value))
        sim.labels = ck["labels"]
        if sim.compensated_advection and "position_remainder" in ck:
            sim.position_remainder.from_numpy(ck["position_remainder"])
        if sim.has_support:
            sim.support_primary[None] = int(np.bincount(sim.labels).argmax())
        sim.edges_old = ck["edges_old"]
        if sim.cut_stencil:
            stencil = sim.stencil
            stencil.slots = ck["index"]
            stencil.anchor = ck["anchor"]
            stencil.near = np.any(stencil.slots != stencil.raw, axis=1).astype(np.int32)
            stencil.next_slot = max(sim.original_nodes, int(stencil.slots.max()) + 1)
            sim.split_near.from_numpy(stencil.near)
        if str(ck["robot_backend"]) != "isaac61_physx":
            raise ValueError("Incompatible robot checkpoint")
        robot.reset(ck["qpos"], ck["qvel"], float(ck["robot_time"]))
        robot.prev_ref = ck["prev_ref"]
        robot.prev_vel = ck["prev_vel"]
        recovery.__dict__.update(json.loads(str(ck["controller"])))
        elapsed = float(ck["solver_elapsed_s"])
        if "solver_elapsed_includes_prefix" not in ck:
            elapsed += json.loads((parent / "result.json").read_text()).get("prefix_solver_s", 0.0)
        entry = json.loads(str(ck["entry"]))
        consecutive = int(ck["consecutive"])
        lastw = ck["wrench"]
    with (
        np.load(parent / "controls.npz") as c,
        np.load(parent / "joint-torques.npz") as a,
        np.load(parent / "rollout.npz") as r,
    ):
        snaps = r["idx"] <= step
        ids = r["idx"][snaps].tolist()
        assert ids[-1] == step
        frames = list(r["particles"][snaps])
        labels = list(r["sample_pieces"][snaps])
        np.testing.assert_array_equal(frames[-1], sim.positions())
        geom = list(c["executed_trace"][: step + 1])
        np.testing.assert_allclose(geom[-1][1:4], robot.pose()[0], rtol=0, atol=1e-6)
        contacts, offsets, depth, fresh = (
            list(c[k][: step + 1])
            for k in (
                "edge_body_pulp_contacts",
                "vertical_correction_m",
                "interface_penetration_m",
                "recent_pulp_bonds",
            )
        )
        poses, joint, vel, desired = (
            list(a[k][: step + 1]) for k in ("links", "q_rad", "qd_rad_s", "reference_q_rad")
        )
        req, applied, measured, speed, wrenches = (
            list(a[k][:step])
            for k in (
                "commanded_Nm",
                "applied_Nm",
                "measured_projected_Nm",
                "peak_velocity_ratio",
                "wrench_solver_N_Nm",
            )
        )
        np.testing.assert_array_equal(wrenches[-1], lastw)
        js = list(r["trace"][:step, -1])
    return (
        geom,
        poses,
        contacts,
        offsets,
        depth,
        fresh,
        joint,
        vel,
        desired,
        req,
        applied,
        measured,
        speed,
        wrenches,
        js,
        ids,
        frames,
        labels,
        consecutive,
        entry,
        elapsed,
    )


def finer_inputs(case, factor):
    if factor == 1:
        return case
    if factor not in (2, 4):
        raise ValueError("unsupported subdivision")
    target = case / "fine-clock"
    target.mkdir(exist_ok=True)
    with np.load(case / "initial.npz") as a:
        values = dict(a)
    for k in ("normal_scale", "gamma_k"):
        values[k] = values[k] / factor**2
    values["dt"] = values["dt"] / factor
    values["pic"] = -np.expm1(np.log1p(-values["pic"]) / factor)
    np.savez_compressed(target / "initial.npz", **values)
    return target
