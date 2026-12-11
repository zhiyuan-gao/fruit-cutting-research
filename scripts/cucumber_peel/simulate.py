"""Full, two-way-coupled first stroke with measured drive torques and particle snapshots."""

from pathlib import Path
import sys
import os
import json
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pause_collection import requested
from arm import Arm
from continuation import start_material, end_material
from mpm_cutting.backend import solver
from recovery import BoundedRecovery
from peeling_env.flesh_entry import FleshEntry


def run(case, parent=None, resume_step=0, factor=1, stop_step=None, *, benchmark_window=None, mpm_backend=None):
    from restore import REGULAR_CHECKPOINT_INTERVALS, load_state, finer_inputs, prefix_steps

    cfg = json.loads((case / "config.json").read_text())
    checkpoint_intervals = cfg.get("checkpoint_control_intervals", REGULAR_CHECKPOINT_INTERVALS)
    with np.load(case / "stroke.npz") as s:
        rest, skin, edges, depths, knife_edge = (
            s[k] for k in ("rest", "skin", "edges", "depths", "edge")
        )
        interface_depth = s["pulp_signed_depth"] if "pulp_signed_depth" in s else depths
        interface_level = 0.0 if "pulp_signed_depth" in s else cfg["rind_mm"] * .001
    with np.load(case / "plan.npz") as p:
        times, phase = p["time_s"], p["phase"]
    prescribed = cfg.get("prescribed_pose_commands", False)
    nominal_time = times.copy()
    nominal_phase = phase.copy()
    nominal_n = len(times) - 1
    controlled = bool(cfg.get("load_feedback", False))
    n = int(np.ceil(nominal_n * 2.35)) if controlled else nominal_n
    dt = cfg["dt_s"]
    control = cfg["control_s"]
    sub = cfg["substeps_per_interval"]
    native_sub = sub * factor
    native_dt = dt / factor
    init = time.monotonic()
    support_map = None
    if cfg.get("detached_support", False):
        from support import for_case
        support_map = for_case(case)
        if cfg.get("tool_layout") == "horizontal_sleeve" and support_map.parent.name != "data":
            raise ValueError("Missing support heights for the selected lower stand")
        with np.load(support_map) as surface, np.load(case.parent / "reference.npz") as reference:
            np.testing.assert_array_equal(surface["solver_origin_world_m"], reference["origin"])
    mpm_backend = mpm_backend or os.environ.get("PEEL_MPM_BACKEND", "taichi")
    sim = solver(mpm_backend)(
        case,
        finer_inputs(case, factor),
        n,
        trace_inversions=True,
        cut_stencil=cfg.get("cut_topology") == "bond_stencil",
        support_map=support_map,
        compensated_advection=cfg.get("compensated_advection", False),
    )
    from contact_counts import DeviceCounts, host_counts

    if mpm_backend == "warp":
        from mpm_cutting.warp_solver import DeviceCounts

    mode = cfg.get("contact_observation", "cached")
    if mode not in ("original", "cached", "gpu", "compare"):
        raise ValueError(f"Unknown contact observation mode {mode}")
    device_counts = (
        DeviceCounts(sim, rest, skin, knife_edge) if mode in ("gpu", "compare") else None
    )
    observation_times = {name: [] for name in ("original", "cached", "gpu")}
    robot = Arm(case)
    start_material(case, sim)
    recovery = BoundedRecovery()
    probe = FleshEntry(rest, skin, interface_depth, interface_level, edges)
    # Of the two skin/pulp interfaces of each vertical column, use the upper one for entry.
    if cfg.get("stroke_id", 1) > 1:
        u, v = edges.T
        selected = (
            (skin[u] != skin[v])
            & (abs(rest[u, 1] - rest[v, 1]) > 0.00055)
            & (abs(rest[u, 2] - rest[v, 2]) < 1e-8)
        )
        probe.spans = np.flatnonzero(selected)
        probe.a, probe.b = edges[selected].T
        probe.fraction = (
            (interface_level - interface_depth[probe.a]) / (interface_depth[probe.b] - interface_depth[probe.a])
        )[:, None]
    a, b = probe.a, probe.b
    upper = (rest[a, 1] - rest[b, 1]) * (skin[a].astype(float) - skin[b].astype(float)) > 0.0
    probe.a = a[upper]
    probe.b = b[upper]
    probe.fraction = probe.fraction[upper]
    probe.spans = probe.spans[upper]
    begin = times[np.flatnonzero(phase == "exit")[0] - 1]
    end = times[-1]
    from feed import Feed

    nominal_end_height = robot.target[
        np.searchsorted(nominal_time, cfg.get("nominal_exit_s", end)), 1
    ]
    final_target = robot.target[-1].copy()
    if controlled:
        relief_angle = (
            max(0.0, cfg.get("nominal_rake_deg", 18.0) - 4.0)
            if cfg.get("flatten_under_load", False)
            else 0.0
        )
        feed = Feed(
            robot,
            nominal_phase,
            n,
            np.deg2rad(relief_angle),
            cfg.get("balance_rake", False),
            cfg.get("tangent_exit", False),
            np.searchsorted(nominal_time, cfg.get("timed_lift_from_s", cfg.get("nominal_exit_s")))
            if cfg.get("timed_exit_lift")
            else None,
            cfg.get("withdrawal_rate_factor", 1.0),
            online_unjam=cfg.get("online_unjam", False),
        )
        times = np.arange(n + 1) * control
        phase = np.full(n + 1, "entry", dtype="<U5")
        recovery.limit_m = 0.0007
    progress = [0.0]
    rates = [1.0]
    loads = [0.0]
    relief = [0.0]
    rake_adjustment = [0.0]
    edge_contacts = [0]
    unjam_log = [[0.0] * 5]
    p0, r0 = robot.pose()
    wrench = np.zeros(6)
    geom = [np.r_[0.0, p0, r0.as_quat()]]
    poses = [robot.links()]
    contacts = [0]
    offsets = [0.0]
    depth = [np.nan]
    freshness = [0]
    joint = [robot.q.copy()]
    vel = [robot.qd.copy()]
    desired = [joint[0].copy()]
    req = []
    applied = []
    measured = []
    speed = []
    wrenches = []
    js = []
    ids = [0]
    point_frames = [sim.positions()]
    label_frames = [sim.labels.copy()]
    consecutive = 0
    entry = None
    failure = None
    steps = 0
    failure_kind = None
    clear_count = 0
    cleared = False
    exit_clock = cfg.get("nominal_exit_s", end)
    prefix_wall = 0.0
    deadline_pause = False
    prefix_target_quat = None
    if parent is not None:
        (
            geom,
            poses,
            contacts,
            offsets,
            depth,
            freshness,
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
            point_frames,
            label_frames,
            consecutive,
            entry,
            prefix_wall,
        ) = load_state(parent, resume_step, case, sim, robot, recovery, factor)
        clear_count = getattr(recovery, "checkpoint_clear_count", 0)
        steps = resume_step
        pos = point_frames[-1]
        if ids[-1] % 10:
            # Off-grid pause frames are terminal previews, not regular 50 Hz samples.
            ids.pop()
            point_frames.pop()
            label_frames.pop()
        wrench = wrenches[-1]
        p0, r0 = robot.pose()
        if controlled:
            for k, val in recovery.feed_state.items():
                setattr(feed, k, val)
            if feed.unjam is not None:
                feed.unjam.__dict__.update(getattr(recovery, "unjam_state", {}))
            with np.load(parent / "controls.npz") as prev:
                ran = slice(0, resume_step + 1)
                unjam_log = (
                    list(prev["unjam"][ran])
                    if "unjam" in prev
                    else [[0.0] * 5 for _ in range(resume_step + 1)]
                )
                phase[ran] = prev["phase"][ran]
                robot.target[ran] = prev["planned_xyz_m"][ran]
                if "target_quat_xyzw" in prev:
                    prefix_target_quat = prev["target_quat_xyzw"][ran]
                else:
                    prefix_target_quat = np.full((resume_step + 1, 4), np.nan)
                progress, rates, loads, relief = [
                    list(prev[k][ran])
                    for k in ("nominal_sample", "feed_ratio", "last_torque_usage", "load_relief_m")
                ]
                rake_adjustment = (
                    list(prev["rake_relief_deg"][ran])
                    if "rake_relief_deg" in prev
                    else [0.0] * (resume_step + 1)
                )
                edge_contacts = (
                    list(prev["active_edge_pulp_contacts"][ran])
                    if "active_edge_pulp_contacts" in prev
                    else list(contacts)
                )
            robot.sub_applied = np.asarray(applied[-1])
        assert sim.tick == resume_step * native_sub
        print(
            "restored", resume_step, "native dt", native_dt, "prefix wall", prefix_wall, flush=True
        )
    sim.sync()
    start = time.monotonic()
    checkpoint_wall = 0.0
    for i in range(resume_step + 1, min(stop_step or n, n) + 1):
        if benchmark_window is not None and i == benchmark_window.first:
            sim.sync()
            benchmark_window.begin()
        path_time = times[i]
        usage = 0.0
        if controlled:
            travel = geom[-51][3] - p0[2] if len(geom) >= 51 else np.inf
            phase[i], usage = feed.target(i, robot, p0, wrench, travel, edge_contacts[-1])
            path_time = feed.progress * control
        off = 0.0
        if not prescribed:
            off, _ = recovery.command(
                phase[i], control, min(1.0, (path_time - begin) / (exit_clock - begin))
            )
        if controlled:
            off -= feed.relief
            if feed.unjam is not None:
                off += feed.unjam.depth
                recovery.unjam_state = vars(feed.unjam).copy()
            feed.last_off = off
            recovery.feed_state = feed.state()
        try:
            p1, r1 = robot.step(i, off, wrench)
            wrench, j = sim.advance(p0, r0, p1, r1, True)
        except (ValueError, FloatingPointError) as err:
            failure = str(err)
            ticks = sim.inversion_tick.to_numpy()
            inverted = np.flatnonzero(ticks)
            if len(inverted):
                failure_kind = "material_inversion"
                with np.load(case / "lineage.npz") as lineage:
                    original_ids = lineage["pids"][inverted]
                np.savez_compressed(
                    case / "inverted-particles.npz",
                    indices=inverted,
                    original_ids=original_ids,
                    first_native_tick=ticks[inverted],
                    first_J=sim.inversion_J.to_numpy()[inverted],
                    rest=rest[inverted],
                    position=sim.inversion_x.to_numpy()[inverted],
                    skin=skin[inverted],
                    tool_normal=sim.inversion_tool_normal.to_numpy()[inverted],
                    piece=sim.inversion_piece.to_numpy()[inverted],
                )
            F = sim.F.to_numpy()
            determinants = np.linalg.det(F)
            bad = int(np.nanargmin(determinants))
            np.savez_compressed(
                case / "failed-interval.npz",
                indices=np.flatnonzero(determinants < 0.15),
                min_index=bad,
                min_J=determinants[bad],
                rest=rest[bad],
                position=sim.positions()[bad],
                F=F[bad],
                piece=sim.labels[bad],
                tip=p1,
            )
            print(
                "STOP",
                failure,
                "index",
                bad,
                "end J",
                determinants[bad],
                "rest",
                rest[bad],
                flush=True,
            )
            break
        pos = sim.positions()
        check_clear = path_time > exit_clock and p1[1] > nominal_end_height + 0.006
        if cfg.get("normal_withdrawal"):
            check_clear = path_time >= exit_clock and np.linalg.norm(p1 - final_target) <= .002

        def observations(method):
            if method == "gpu":
                main = int(np.bincount(sim.labels).argmax())
                return tuple(
                    device_counts.measure(
                        p1, r1.inv().as_matrix(), recovery.radius_m, main, int(check_clear)
                    )
                )
            return host_counts(
                sim,
                pos,
                rest,
                skin,
                knife_edge,
                p1,
                r1,
                recovery.radius_m,
                check_clear,
                cached=method == "cached",
            )

        if mode == "compare":
            methods = ("original", "cached", "gpu")
            observed = {}
            for k in range(3):
                method = methods[(i + k) % 3]
                then = time.perf_counter()
                observed[method] = observations(method)
                observation_times[method].append(time.perf_counter() - then)
            if len(set(observed.values())) != 1:
                raise ValueError(f"Contact observation mismatch at {i}: {observed}")
            count, edge_count, supported_count = observed["gpu"]
        else:
            count, edge_count, supported_count = observations(mode)
        if not controlled and not prescribed:
            edge_count = count
        edge_contacts.append(edge_count)
        if phase[i] == "peel" and not prescribed:
            recovery.observe(times[i], edge_count)
        pen, fresh, _ = probe.measure(
            p1,
            pos,
            sim.cuts(),
            sim.tick,
            round(0.020 / native_dt),
            opened=sim.opened_bonds.to_numpy(),
        )
        consecutive = (
            consecutive + 1 if phase[i] in ("entry", "peel") and pen >= 0.001 and fresh else 0
        )
        if entry is None and consecutive >= 2:
            entry = dict(t_s=times[i], penetration_mm=pen * 1000, recent_pulp_bonds=int(fresh))
        geom.append(np.r_[times[i], p1, r1.as_quat()])
        poses.append(robot.links())
        joint.append(robot.q.copy())
        vel.append(robot.qd.copy())
        desired.append(robot.prev_ref.copy())
        req.append(robot.sub_cmd.copy())
        applied.append(robot.sub_applied.copy())
        measured.append(robot.sub_measured.copy())
        speed.append(robot.peak_ratio)
        wrenches.append(wrench.copy())
        js.append(j)
        contacts.append(count)
        offsets.append(off)
        depth.append(pen)
        freshness.append(fresh)
        rake_adjustment.append(float(np.rad2deg(feed.applied_rake)) if controlled else 0.0)
        u = feed.unjam if controlled else None
        unjam_log.append(
            [u.elapsed, u.trials, np.rad2deg(u.angle), u.depth, u.backoff] if u else [0.0] * 5
        )
        progress.append(feed.progress if controlled else i)
        rates.append(feed.rate if controlled else 1.0)
        loads.append(usage)
        relief.append(feed.relief if controlled else 0.0)
        if "nominal_exit_s" in cfg and path_time >= exit_clock:
            clear_now = count == 0 and np.linalg.norm(wrench[:3]) < 0.5
            if not clear_now and check_clear:
                # A hanging strip can still rub on the knife after the edge has cleared the supported fruit.
                clear_now = supported_count == 0
            clear_count = clear_count + 1 if clear_now else 0
            cleared = clear_count >= 5 and (not controlled or feed.backoff < 0.00025)
        if i % 10 == 0 or i == n or i == stop_step or (cleared and not prescribed):
            ids.append(i)
            point_frames.append(pos)
            label_frames.append(sim.labels.copy())
        p0, r0 = p1, r1
        steps = i
        if benchmark_window is not None and i == benchmark_window.last:
            sim.sync()
            benchmark_window.end()
        deadline_pause = requested()
        if os.environ.get("PEEL_SAVE_EXIT_STATE") and (
            deadline_pause
            or
            i % checkpoint_intervals == 0
            or i in (3400, 3550, 3620, 3670)
            or i == n
            or i == stop_step
            or (cleared and not prescribed)
        ):
            checkpoint_start = time.monotonic()
            recovery.checkpoint_clear_count = clear_count
            fields = (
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
            values = {name: getattr(sim, name).to_numpy() for name in fields}
            if sim.compensated_advection:
                values["position_remainder"] = sim.position_remainder.to_numpy()
            values.update(
                solver_elapsed_s=prefix_wall + checkpoint_start - start - checkpoint_wall,
                solver_elapsed_includes_prefix=True,
                tick=sim.tick,
                labels=sim.labels,
                edges_old=sim.edges_old,
                qpos=robot.q.copy(),
                qvel=robot.qd.copy(),
                robot_backend="isaac61_physx",
                robot_time=robot.clock,
                prev_ref=robot.prev_ref.copy(),
                prev_vel=robot.prev_vel.copy(),
                wrench=wrench,
                controller=json.dumps(vars(recovery)),
                consecutive=consecutive,
                entry=json.dumps(entry),
            )
            pending = case / "checkpoint.pending.npz"
            np.savez_compressed(pending, **values)
            os.replace(pending, case / f"state-{i}.npz")
            checkpoint_wall += time.monotonic() - checkpoint_start
            print(
                "Saved exact end-of-interval state",
                i,
                "checkpoint wall",
                checkpoint_wall,
                flush=True,
            )
        if i in (1, 10) or i % 100 == 0:
            print(
                f"{i}/{n} t={times[i]:.3f} J={j:.4f} pulp={count} wrench={np.linalg.norm(wrench[:3]):.2f}N route={progress[-1]:.0f}/{nominal_n} speed={robot.peak_ratio:.2f} wall={time.monotonic() - start:.1f}",
                flush=True,
            )
        if (
            controlled
            and i > 250
            and not (feed.unjam is not None and feed.unjam.elapsed)
            and (
                (feed.unjam is not None and feed.unjam.failed)
                or feed.over_limit >= 45
                or (
                    phase[i] == "peel"
                    and feed.lag > 0.004
                    and feed.progress - progress[-201] <= 20
                    and geom[-201][3] - geom[-1][3] < 0.00035
                )
            )
        ):
            failure = "mechanical feed stalled at the current cutting load"
            print(failure, feed.state(), flush=True)
            break
        if (cleared and not prescribed) or deadline_pause:
            break
    complete = ((cleared and not prescribed) or (not controlled and steps == n)) and failure is None
    pause = (
        stop_step is not None
        and steps == stop_step
        and steps < n
        and failure is None
        and not complete
    )
    if controlled and not complete and not pause and not deadline_pause and failure is None:
        failure = "mechanical feed exceeded allocated command horizon"
    sim.sync()
    done = time.monotonic()
    if complete or deadline_pause:
        end_material(case, sim, steps)
    if steps != ids[-1] and steps:
        ids.append(steps)
        point_frames.append(pos)
        label_frames.append(sim.labels.copy())
    raw = sim.cuts()
    raw = np.where(raw <= steps * native_sub, raw, 0)
    cut = (raw + factor - 1) // factor
    opened = (sim.opened_bonds.to_numpy() > 0) & (cut > 0)
    # Label at the exact recorded tick (the solver repartitions every 64 substeps).
    for k, i in enumerate(ids):
        if i and np.any(
            (raw > (i * native_sub // sim.topology_period) * sim.topology_period)
            & (raw <= i * native_sub)
        ):
            active = edges[(cut == 0) | (cut > i * sub)]
            graph = coo_matrix((np.ones(len(active), bool), active.T), shape=(len(rest), len(rest)))
            label_frames[k] = connected_components(graph, directed=False)[1]
    dynamics = dict(
        time_s=times[: steps + 1],
        q_rad=joint,
        qd_rad_s=vel,
        reference_q_rad=desired,
        interval_end_s=times[1 : steps + 1],
        substep_offsets_s=np.arange(1, 5) * 0.0005,
        commanded_Nm=np.asarray(req),
        applied_Nm=np.asarray(applied),
        measured_projected_Nm=np.asarray(measured),
        wrench_solver_N_Nm=np.asarray(wrenches),
        peak_velocity_ratio=speed,
        effort_limits_Nm=robot.limit,
        velocity_limits_rad_s=robot.vel_lim,
        body_names=robot.names,
        links=poses,
        solver_origin_world_m=robot.origin,
    )
    np.savez_compressed(case / "joint-torques.npz", **dynamics)
    housing = {}
    if sim.mesh.has_housing:
        housing = {
            "housing_substep_particle_contacts": sim.housing_contacts.to_numpy()[:steps],
            "housing_normal_impulse_Ns": sim.housing_normal_impulse.to_numpy()[:steps],
        }
        if parent is not None:
            with np.load(parent / "controls.npz") as previous:
                for key, values in housing.items():
                    values[:resume_step] = previous[key][:resume_step]
    target_quat = robot.rot[: steps + 1].as_quat()
    if prefix_target_quat is not None:
        target_quat[:len(prefix_target_quat)] = prefix_target_quat
    np.savez_compressed(
        case / "controls.npz",
        **housing,
        executed_trace=geom,
        phase=phase[: steps + 1],
        edge_body_pulp_contacts=contacts,
        active_edge_pulp_contacts=edge_contacts,
        planned_xyz_m=robot.target[: steps + 1],
        target_quat_xyzw=target_quat,
        nominal_sample=progress,
        feed_ratio=rates,
        last_torque_usage=loads,
        load_relief_m=relief,
        rake_relief_deg=rake_adjustment,
        vertical_correction_m=offsets,
        interface_penetration_m=depth,
        recent_pulp_bonds=freshness,
        wrenches=wrenches,
        unjam=unjam_log,
        unjam_columns=[
            "active_interval",
            "trial",
            "angle_offset_deg",
            "depth_offset_m",
            "backoff_m",
        ],
    )
    with (case / "rollout.npz").open("wb") as f:
        np.savez_compressed(
            f,
            idx=ids,
            particles=np.asarray(point_frames),
            sample_pieces=np.asarray(label_frames),
            break_tick=cut,
            opened_bonds=opened,
            trace=np.c_[times[1 : steps + 1], np.asarray(wrenches).reshape(-1, 6), js],
        )
    result = dict(
        mpm_backend=mpm_backend,
        status="complete" if complete else ("paused" if deadline_pause and not failure else ("checkpoint" if pause else "partial")),
        failure=failure,
        failure_kind=failure_kind,
        requested_intervals=n,
        completed_intervals=steps,
        blade_clearance_confirmed=cleared,
        requested_sim_s=end,
        valid_sim_s=times[steps],
        particles=len(rest),
        min_J=min(js, default=None),
        peak_force_N=float(np.linalg.norm(wrenches, axis=1).max()) if steps else 0,
        max_bucket=int(sim.bin_peak[None]),
        pulp_entry=entry,
        contact_events=recovery.events,
        max_correction_mm=1000 * max(offsets),
        cut_bonds=int(np.count_nonzero(cut)),
        opened_bonds=int(opened.sum()),
        physics_steps=prefix_steps(case, steps),
        solver_s=prefix_wall + done - start - checkpoint_wall,
        checkpoint_wall_s=checkpoint_wall,
        setup_s=start - init,
        endpoint_error_mm=float(np.linalg.norm(geom[-1][1:4] - robot.target[steps]) * 1000),
        actual_max_joint_speed_ratio=max(speed, default=0.0),
        peak_applied_Nm=np.max(np.abs(applied), axis=(0, 1)).tolist() if steps else [],
    )
    if mode == "compare":
        result["observation_timing"] = {
            k: dict(
                intervals=len(v),
                median_ms=1000 * float(np.median(v[1:])),
                mean_ms_excluding_warmup=1000 * float(np.mean(v[1:])),
            )
            for k, v in observation_times.items()
        }
    if parent is not None:
        result.update(
            prefix_source=os.path.relpath(parent, case),
            prefix_steps=resume_step,
            prefix_solver_s=prefix_wall,
            suffix_native_dt_s=native_dt,
            suffix_solver_s=done - start - checkpoint_wall,
        )
    if steps:
        result["peak_force_N"] = float(np.max(np.linalg.norm(np.asarray(wrenches)[:, :3], axis=1)))
    (case / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "contact_events"}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        run(Path(sys.argv[1]))
    else:
        run(
            Path(sys.argv[1]),
            None if sys.argv[2] == "-" else Path(sys.argv[2]),
            int(sys.argv[3]),
            int(sys.argv[4]),
            int(sys.argv[5]) if len(sys.argv) > 5 else None,
        )
