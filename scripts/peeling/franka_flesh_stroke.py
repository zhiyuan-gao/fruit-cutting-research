"""Run an offline-planned cucumber stroke, or replay the historical gated expert."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation

from peeling_env.flesh_entry import FleshEntry
from peeling_env.franka_contact import CucumberContact
from peeling_env.franka_nominal import NominalStroke
from peeling_env.franka_path import KnifePath, longest_lane, plan_stroke
from peeling_env.fruit import DEFAULT_PROFILE, peeling_material
from peeling_env.physics import ROOT, knife_geometry, patch, surface


def run(
    out,
    hold_entry_depth=False,
    start_mm=None,
    end_mm=None,
    pitch_deg=None,
    tangent_window_mm=None,
    blade_station_mm=None,
    working_depth_mm=None,
    entry_padding_mm=None,
    draw_exit=False,
    end_score=False,
    tip_section=False,
    follow_cross_slope=False,
    instrument=None,
    feedback_entry=False,
    entry_depth_mm=None,
    plan_only=False,
    saved_plan=None,
    wall_limit_s=None,
    window_halfwidth_mm=None,
    grouped_transfer=False,
    spacing_mm=1.0,
    step_us=4.0,
):
    deadline = None
    if wall_limit_s is not None:
        if not np.isfinite(wall_limit_s) or wall_limit_s <= 0:
            raise ValueError("Expected a positive wall time budget")
        launched = float(
            os.environ.get(
                "PEELING_LAUNCH_UPTIME_S", time.clock_gettime(time.CLOCK_BOOTTIME)
            )
        )
        # Reserve time inside the episode budget to archive the last valid material state.
        deadline = launched + wall_limit_s - min(20.0, wall_limit_s * 0.1)
    step = 0.002
    speed = 0.05
    # A 45° entry relative to the local longitudinal surface.
    travel = np.sqrt(0.5) * speed * step
    threshold = 0.001
    if pitch_deg is None:
        pitch_deg = 32.0 if feedback_entry else 20.0
    if blade_station_mm is None:
        blade_station_mm = 0.0 if feedback_entry else -60.0
    if working_depth_mm is None:
        working_depth_mm = 3.8 if feedback_entry else 3.25
    if entry_padding_mm is None:
        entry_padding_mm = 6.0 if feedback_entry else 22.0
    if tangent_window_mm is None:
        tangent_window_mm = 0 if feedback_entry else 6
    if not 0 <= tangent_window_mm <= 10 or not 0 < pitch_deg < 80:
        raise ValueError("Invalid tangent window or blade pitch")
    if feedback_entry:
        if plan_only or entry_depth_mm is not None:
            raise ValueError("Offline planning options require the preplanned expert")
        start_mm = 14.0 if start_mm is None else start_mm
        end_mm = -14.0 if end_mm is None else end_mm
    else:
        if hold_entry_depth or end_score:
            raise ValueError(
                "Historical entry-hold and stop-cut experiments require --feedback-entry"
            )
        entry_depth_mm = (
            max(7.1, working_depth_mm) if entry_depth_mm is None else entry_depth_mm
        )
        if not working_depth_mm <= entry_depth_mm <= 7.5:
            raise ValueError(
                "Planned entry depth must lie between the working depth and 7.5 mm"
            )
        full_surface = surface(
            0.00062, None, front_extent=None, tip_section=tip_section
        )
        start_mm, end_mm = longest_lane(
            full_surface,
            start_mm,
            end_mm,
            entry_depth_mm / 1000,
            tangent_window_mm / 1000,
        )
    start_z, end_z = start_mm / 1000, end_mm / 1000
    if start_z - end_z < 0.024:
        raise ValueError("Expected at least 24 mm of axial travel within the cucumber")
    front_extent = max(0.020, 0.001 * np.ceil((0.006 - end_z) * 1000))
    if not 6 <= entry_padding_mm <= 60:
        raise ValueError("Expected 6 to 60 mm of material behind the entry point")
    back_extent = max(0.020, 0.001 * np.ceil(entry_padding_mm + start_mm))
    patch_args = dict(
        front_extent=front_extent, back_extent=back_extent, tip_section=tip_section
    )
    exit_start = end_z + (0.015 if draw_exit else 0.011)
    if tip_section:
        if draw_exit or end_score or not (end_z <= -0.035 and start_z >= 0.010):
            raise ValueError(
                "The natural exit requires a continuous stroke across the taper"
            )
        exit_start = -0.011
    max_depth = 0.0075
    rind = peeling_material("cucumber", DEFAULT_PROFILE)["outer_layer_mm"] * 0.001
    if not rind * 1000 < working_depth_mm <= max_depth * 1000:
        raise ValueError(
            "Working depth must enter flesh and fit within the entry limit"
        )
    grid = patch(0.00062, 0.0115, **patch_args)[-1]
    plan = NominalStroke(
        grid,
        rind,
        working_depth_mm / 1000 - rind,
        pitch_deg,
    )
    roof = RegularGridInterpolator(grid[:2], grid[2]) if follow_cross_slope else None

    def pose(z, depth, pitch=pitch_deg):
        width = tangent_window_mm * 0.001
        slope = (
            (plan.roof(z + width / 2) - plan.roof(z - width / 2)) / width
            if width
            else plan.slope(z)
        )
        p = np.array([0.0, plan.roof(z) - depth * np.hypot(1, slope), z])
        r = Rotation.from_rotvec([-(np.arctan(slope) + np.deg2rad(pitch)), 0.0, 0.0])
        if roof is not None:
            # Fit the transverse tilt over the working width and a 6 mm axial band.
            offsets = z + np.linspace(-0.003, 0.003, 7)
            plus = roof(np.column_stack([np.full(7, 0.004), offsets]))
            minus = roof(np.column_stack([np.full(7, -0.004), offsets]))
            r = (
                Rotation.from_rotvec(
                    [0.0, 0.0, np.arctan((plus - minus).mean() / 0.008)]
                )
                * r
            )
        return p, r

    score_z = exit_start + 0.002
    score_depth = working_depth_mm / 1000 + 0.002
    score_pitch = 72.0
    air_depth = -0.008
    z, depth = (score_z, -plan.clearance) if end_score else (start_z, -plan.clearance)
    pitch = score_pitch if end_score else pitch_deg
    p, r = pose(z, depth, pitch)
    seconds = (start_z - end_z) / speed + 0.65
    if end_score:
        seconds += (start_z - score_z + 2 * (score_depth - air_depth)) / speed + 0.20
    count = int(np.ceil(seconds / step))
    path = None
    if not feedback_entry:
        path = (
            KnifePath.load(saved_plan)
            if saved_plan is not None
            else plan_stroke(
                pose,
                plan.roof,
                start_z,
                end_z,
                exit_start,
                entry_depth_mm / 1000,
                plan.depth,
                plan.clearance,
                step,
                speed,
                tip_section=tip_section,
                draw_exit=draw_exit,
            )
        )
        if not (
            path.time_s.ndim == 1
            and len(path.time_s) >= 2
            and path.xyz_m.shape == (len(path.time_s), 3)
            and path.quat_xyzw.shape == (len(path.time_s), 4)
            and path.phase.shape == path.depth_m.shape == path.time_s.shape
            and path.time_s[0] == 0
            and np.isfinite(path.depth_m).all()
            and np.isin(path.phase, ["entry", "peel", "exit"]).all()
            and np.allclose(np.linalg.norm(path.quat_xyzw, axis=1), 1)
            and np.isclose(path.xyz_m[0, 2], start_z)
            and np.isclose(path.xyz_m[-1, 2], end_z)
            and np.isfinite(path.xyz_m).all()
            and np.isfinite(path.quat_xyzw).all()
            and np.allclose(np.diff(path.time_s), step, rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "Saved command sequence has incompatible endpoints or timestamps"
            )
        x, axis, upper, lower = full_surface
        center = np.argmin(abs(x))
        present = np.isfinite(upper[center]) & np.isfinite(lower[center])
        path.save(
            out, np.column_stack([axis, upper[center], lower[center]])[present], rind
        )
        timing = {}
        if saved_plan is not None:
            source_cfg = json.loads((saved_plan / "plan-config.json").read_text())
            if "retiming" in source_cfg:
                timing["retiming"] = source_cfg["retiming"]
        (out / "plan-config.json").write_text(
            json.dumps(
                dict(
                    start_mm=start_mm,
                    end_mm=end_mm,
                    pitch_deg=pitch_deg,
                    speed_m_s=speed,
                    entry_depth_mm=entry_depth_mm,
                    working_depth_mm=working_depth_mm,
                    blade_station_mm=blade_station_mm,
                    tangent_window_mm=tangent_window_mm,
                    entry_padding_mm=entry_padding_mm,
                    front_extent_m=front_extent,
                    back_extent_m=back_extent,
                    tip_section=tip_section,
                    draw_exit=draw_exit,
                    follow_cross_slope=follow_cross_slope,
                    step_s=step,
                    **timing,
                ),
                indent=2,
            )
            + "\n"
        )
        print(
            f"Saved {len(path.time_s)} precomputed poses, {start_mm - end_mm:.2f} mm axial travel",
            flush=True,
        )
        if plan_only:
            return
        count = len(path.time_s) - 1
        p, r = path.xyz_m[0], Rotation.from_quat(path.quat_xyzw[0])
    spacing = spacing_mm * 0.001
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Expected a positive material point spacing")
    rest, skin, depths, _, _ = patch(spacing, 0.0115, **patch_args)
    sim = CucumberContact(
        step,
        count,
        p,
        r,
        **patch_args,
        blade_station_m=blade_station_mm / 1000 if blade_station_mm else None,
        instrument=instrument,
        window_halfwidth_m=None
        if window_halfwidth_mm is None
        else window_halfwidth_mm / 1000,
        grouped_transfer=grouped_transfer,
        spacing=spacing,
        requested_step=step_us * 1e-6,
    )
    check = FleshEntry(rest, skin, depths, rind, sim.pieces.graph.edges)
    assert np.array_equal(sim.skin, skin) and np.array_equal(sim.rest, rest)
    phase = "score" if end_score else "entry"
    work_depth = plan.depth
    stop = "time_limit"
    stable = 0
    admitted = None
    exit_pose = None
    frames = []
    measurements = []
    pulp_contacts = []
    snapshots = []
    start = time.monotonic()

    def observe(t, w, j):
        pts = sim.model.p.x.numpy()
        breaks = sim.broken.numpy()
        # Sample the blade impulse on pulp points at the last physical substep.
        reactions = sim.model.p.last_reaction.numpy()
        pulp_contacts.append(
            int(np.count_nonzero(np.any(reactions[~skin] != 0, axis=1)))
        )
        penetration, fresh, plane = check.measure(
            p, pts, breaks, sim.tick, round(0.020 / sim.dt)
        )
        measurements.append(
            (
                t,
                *p,
                *r.as_quat(),
                penetration,
                fresh,
                *plane,
                *w,
                j,
                int(np.count_nonzero(breaks)),
            )
        )
        return pts, penetration, fresh

    def snapshot(idx, pts):
        if frames and frames[-1] == idx:
            return
        frames.append(idx)
        snapshots.append(pts)

    phases = [phase]
    pts, _, _ = observe(0, np.zeros(6), 1.0)
    snapshot(0, pts)
    for i in range(1, count + 1):
        if deadline is not None and time.clock_gettime(time.CLOCK_BOOTTIME) >= deadline:
            stop = "wall_time_budget"
            break
        if path is not None:
            phase = path.phase[i]
            depth = path.depth_m[i]
            next_p, next_r = path.xyz_m[i], Rotation.from_quat(path.quat_xyzw[i])
            z = next_p[2]
        elif phase == "score":
            depth = min(score_depth, depth + speed * step)
        elif phase == "lift_score":
            depth = max(air_depth, depth - speed * step)
        elif phase == "return":
            z = min(start_z, z + speed * step)
            u = (z - score_z) / (start_z - score_z)
            pitch = score_pitch + (pitch_deg - score_pitch) * (u**2 * (3 - 2 * u))
            depth = air_depth + (-plan.clearance - air_depth) * (u**2 * (3 - 2 * u))
        elif phase == "entry":
            z -= travel
            depth += travel
        elif phase == "peel":
            z = max(exit_start, z - speed * step)
            # Round the transition from the diagonal entry to a tangent stroke over 1 mm.
            blend = np.clip((admitted["z_m"] - z) / 0.001, 0, 1)
            depth = admitted["undeformed_depth_m"] + 0.001 * (blend - 0.5 * blend**2)
            if not hold_entry_depth:
                # After the surface yields, recover the nominal working depth gradually.
                # Otherwise the extra entry displacement is carried along the whole cut.
                u = np.clip((admitted["z_m"] - z - 0.001) / 0.006, 0, 1)
                depth += (plan.depth - depth) * u**2 * (3 - 2 * u)
        elif phase == "exit":
            z = max(end_z, z - speed * step)
            u = (exit_start - z) / (exit_start - end_z)
            if draw_exit:
                # Continue slicing forward as the edge crosses the last skin layer.
                depth = work_depth - (work_depth + 0.0035) * u**2
            else:
                depth = work_depth - (work_depth + 0.001) * u**2 * (3 - 2 * u)
        else:
            depth = max(-0.013, depth - speed * step)
        if path is None:
            next_p, next_r = pose(z, depth, pitch)
        if path is None and tip_section and phase in ("exit", "withdraw"):
            # The rind curves down toward the tip. Carry the edge out on the tangent
            # plane instead of turning back into the descending fruit surface.
            exit_p, next_r = exit_pose
            next_p[1] = exit_p[1] if phase == "exit" else p[1] + speed * step
            depth = plan.roof(z) - next_p[1]
        try:
            w, j = sim.advance(
                p, r, next_p, next_r, phase in ("score", "entry", "peel", "exit")
            )
        except FloatingPointError as exc:
            stop = str(exc)
            break
        p, r = next_p, next_r
        pts, penetration, fresh = observe(i * step, w, j)
        phases.append(phase)
        if i % 5 == 0:
            snapshot(i, pts)
        if admitted is None and (phase == "entry" or path is not None):
            stable = stable + 1 if penetration >= threshold and fresh else 0
            if stable == 2:
                admitted = dict(
                    time_s=i * step,
                    z_m=z,
                    undeformed_depth_m=depth,
                    flesh_depth_mm=1000 * penetration,
                    nearby_recent_pulp_bonds=fresh,
                )
                snapshot(i, pts)
                print("Pulp entry confirmed", admitted, flush=True)
        if path is not None:
            if i == count:
                stop = "finished"
                break
        elif phase == "score" and depth >= score_depth:
            phase = "lift_score"
        elif phase == "lift_score" and depth <= air_depth:
            phase = "return"
        elif phase == "return" and z >= start_z:
            phase = "entry"
        elif phase == "entry" and admitted is not None:
            phase = "peel"
        elif phase == "entry" and depth >= max_depth:
            stop = "entry_limit_without_confirmed_pulp"
            break
        elif phase == "peel" and (not np.isfinite(penetration) or penetration <= 0):
            stop = "lost_confirmed_flesh_depth"
            break
        elif phase == "peel" and z <= exit_start:
            phase = "exit"
            work_depth = depth
            exit_pose = (p.copy(), r)
        elif phase == "exit" and z <= end_z:
            phase = "withdraw"
        elif phase == "withdraw" and depth <= -0.013:
            stop = "finished"
            break
        if i % 25 == 0:
            print(
                i * step,
                phase,
                "depth/flesh [mm]",
                round(depth * 1000, 2),
                round(penetration * 1000, 2),
                "recent flesh bonds",
                fresh,
                flush=True,
            )

    snapshot(len(measurements) - 1, pts)
    # A failed interval may have written invalid material data; use the last VALID
    # break timestamps to reconstruct final connectivity from the pre-failure history.
    end_tick = (len(measurements) - 1) * sim.n
    broken = sim.broken.numpy()
    broken = np.where(broken <= end_tick, broken, 0)
    edges = sim.pieces.graph.edges
    labels = [
        sim.pieces.graph.components(edges[(broken == 0) | (broken > i * sim.n)])[1]
        for i in frames
    ]
    _, pieces = sim.pieces.graph.components(edges[broken == 0])
    body = np.bincount(pieces).argmax()
    chunks = []
    for label in np.unique(pieces):
        if label == body:
            continue
        mask = pieces == label
        chunks.append(
            dict(
                skin_points=int(skin[mask].sum()),
                flesh_points=int((~skin[mask]).sum()),
                axial_span_mm=float(1000 * np.ptp(rest[mask, 2]) + spacing_mm),
            )
        )
    trace = np.asarray(measurements)
    flat = np.asarray(phases) == "peel"
    flat_depth = trace[flat, 8]
    out.mkdir(exist_ok=True, parents=True)
    verts, faces, edge = sim.geometry
    np.savez_compressed(
        out / "stroke.npz",
        trace=trace,
        phase=phases,
        contacting_pulp_points=pulp_contacts,
        frame_index=frames,
        particles=snapshots,
        sample_pieces=labels,
        rest=rest,
        skin=skin,
        edges=edges,
        break_tick=broken,
        component_ids=pieces,
        dt=sim.dt,
        blade_station_local_m=knife_geometry(ROOT)[0][0] - verts[0],
        tip_section=tip_section,
        verts=verts,
        faces=faces,
        edge=edge,
    )
    result = dict(
        feedback_entry=feedback_entry,
        entry_depth_mm=entry_depth_mm,
        hold_entry_depth=hold_entry_depth,
        start_mm=start_mm,
        end_mm=end_mm,
        pitch_deg=pitch_deg,
        tangent_window_mm=tangent_window_mm,
        blade_station_mm=blade_station_mm,
        working_depth_mm=working_depth_mm,
        entry_padding_mm=entry_padding_mm,
        draw_exit=draw_exit,
        end_score=end_score,
        tip_section=tip_section,
        follow_cross_slope=follow_cross_slope,
        particle_count=len(rest),
        trace_columns="time_s xyz_m[3] quat_xyzw[4] flesh_depth_m nearby_recent_pulp_bonds interface_plane[3] mpm_force_N[3] mpm_moment_Nm[3] min_J broken_bonds",
        stop=stop,
        valid_duration_s=trace[-1, 0],
        entry=admitted,
        min_entry_flesh_mm=threshold * 1000,
        recent_cut_window_ms=20,
        neighborhood_radius_mm=2,
        cut_bonds=int((broken != 0).sum()),
        detached=chunks,
        peel_flesh_range_mm=[
            float(v * 1000) for v in (np.nanmin(flat_depth), np.nanmax(flat_depth))
        ]
        if np.any(np.isfinite(flat_depth))
        else None,
        missing_peel_depth_samples=int((~np.isfinite(flat_depth)).sum()),
        wall_s=time.monotonic() - start,
    )
    result["grouped_transfer"] = grouped_transfer
    (out / "numerics.json").write_text(
        json.dumps(dict(sim.numerics, particle_spacing_mm=spacing_mm), indent=2) + "\n"
    )
    if sim.window is not None:
        result["window_halfwidth_mm"] = window_halfwidth_mm
        result["active_particle_counts_by_tick"] = sim.window.samples
    if path is not None:
        contacts = np.array(pulp_contacts)
        result.update(
            planned_axial_mm=float(start_mm - end_mm),
            executed_axial_mm=float(1000 * (start_z - trace[-1, 3])),
            reached_endpoint=stop == "finished" and len(trace) == len(path.time_s),
            endpoint_distance_mm=float(
                1000 * np.linalg.norm(trace[-1, 1:4] - path.xyz_m[-1])
            ),
            peel_nonpositive_flesh_depth_samples=int((flat_depth <= 0).sum()),
            peel_no_pulp_impulse_samples=int((contacts[flat] == 0).sum()),
            pulp_contact_sampling="Number of pulp points with nonzero blade impulse on the last MPM substep of each 2 ms sample",
        )
    (out / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--window-halfwidth-mm",
        type=float,
        help="Moving fine material region along the cucumber axis",
    )
    parser.add_argument(
        "--grouped-transfer",
        action="store_true",
        help="Combine particle contributions by reference cell before writing grid nodes",
    )
    parser.add_argument(
        "--spacing-mm", type=float, default=1.0, help="MPM particle spacing in mm"
    )
    parser.add_argument(
        "--step-us",
        type=float,
        default=4.0,
        help="Requested MPM substep in microseconds",
    )
    parser.add_argument(
        "--wall-limit-s",
        type=float,
        help="Wall time budget including startup and archiving the final valid sample",
    )
    parser.add_argument(
        "--hold-entry-depth",
        action="store_true",
        help="Carry the entry displacement through the level stroke for comparison",
    )
    parser.add_argument("--start-mm", type=float)
    parser.add_argument("--end-mm", type=float)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Save the entire command sequence without running MPM",
    )
    parser.add_argument(
        "--entry-depth-mm",
        type=float,
        help="Preplanned depth below the undeformed surface at the end of diagonal entry",
    )
    parser.add_argument(
        "--feedback-entry",
        action="store_true",
        help="Reproduce the earlier entry-gated expert with early stopping",
    )
    parser.add_argument("--pitch-deg", type=float)
    parser.add_argument(
        "--tangent-window-mm",
        type=float,
        help="Length over which to measure the surface tangent for tool orientation",
    )
    parser.add_argument(
        "--blade-station-mm",
        type=float,
        help="Position along the mounted blade used over the cucumber",
    )
    parser.add_argument("--working-depth-mm", type=float)
    parser.add_argument(
        "--entry-padding-mm",
        type=float,
        help="MPM extent behind the start for a shallow blade angle",
    )
    parser.add_argument(
        "--draw-exit",
        action="store_true",
        help="Continue forward and upward through the rind on a 15 mm exit ramp",
    )
    parser.add_argument(
        "--end-score",
        action="store_true",
        help="Make a transverse stop cut with the same blade before the peeling pass",
    )
    parser.add_argument(
        "--tip-section",
        action="store_true",
        help="Turn the cucumber and let the blade cut out across the naturally tapering surface",
    )
    parser.add_argument(
        "--follow-cross-slope",
        action="store_true",
        help="Roll the mounted blade to the transverse slope of the measured exterior",
    )
    parser.add_argument(
        "--from-plan",
        dest="saved_plan",
        type=Path,
        help="Execute the saved poses and geometry settings from this plan directory",
    )
    args = vars(parser.parse_args())
    if args["saved_plan"] is not None:
        cfg = json.loads((args["saved_plan"] / "plan-config.json").read_text())
        if args["feedback_entry"]:
            parser.error("A saved offline plan cannot use feedback entry")
        args.update({k: cfg[k] for k in cfg.keys() & args.keys()})
    run(**args)
