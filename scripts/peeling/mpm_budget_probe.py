"""Time a prescribed 3D TLMPM cucumber cut on a fixed patch."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from episode_budget import clock, run_in_budget

STARTED = float(os.environ.get("PEELING_LAUNCH_UPTIME_S", clock()))


def run(args):
    import numpy as np
    import warp as wp

    if args.cached:
        from avocado_benchmark import load_variant

        load_variant("cached", args.out / "solver")
    from peeling_env.env import control_end_ticks
    from peeling_env.fruit import DEFAULT_FEED_M_S, DEFAULT_PROFILE, peeling_material
    from peeling_env.material_response import time_settings
    from peeling_env.physics import (
        PieceGrid,
        make_cut,
        patch,
        resolve_blade_friction,
        trajectory,
    )

    spacing = args.spacing_mm * 0.001
    material = peeling_material("cucumber", DEFAULT_PROFILE)
    if args.uniform_e_mpa is not None:
        for name in ("Peel", "Pulp"):
            material[name]["E_MPa"] = args.uniform_e_mpa
    grid_m, requested_dt = {
        "reference": (0.001054, 1e-6),
        "coarser-grid": (0.002108, 3e-6),
    }[args.setting]
    default_numerics = time_settings(
        material, spacing, requested_dt, grid_spacing_m=grid_m
    )
    numerics = default_numerics
    if args.step_us is not None:
        if args.setting != "coarser-grid":
            raise ValueError("--step-us is for the fixed 2.108 mm grid experiment")
        # The experiment tests the actual requested step. Keep the production
        # CFL default and reference contact-stiffness rescaling in time_settings.
        requested_dt = args.step_us * 1e-6
        numerics = time_settings(
            material, spacing, requested_dt, grid_spacing_m=grid_m, cfl_factor=0.6
        )
        if numerics["dt_s"] != requested_dt:
            raise ValueError("Requested experimental step was clipped")
    dt = numerics["dt_s"]
    patch_depth = 0.024 if args.press_control == "deeper-support" else 0.0115
    xyz, skin, _, properties, surface = patch(
        spacing, patch_depth, fruit="cucumber", material=material
    )
    # Include the archived incision in X, with margins. Bottom support and
    # margins differ from the reference fixture and must be checked separately.
    keep = (
        (abs(xyz[:, 0] - 0.00155) <= 0.008)
        & (xyz[:, 1] >= -0.0062)
        & ((xyz[:, 2] >= 0) & (xyz[:, 2] <= 0.016))
    )
    if not args.full_stroke:
        xyz, skin, properties = xyz[keep], skin[keep], properties[keep]
    # Prescribe the same physical knife trajectory when resampling the fruit.
    path_surface = (
        surface
        if args.spacing_mm == 0.62
        else patch(0.00062, 0.0115, fruit="cucumber", material=material)[-1]
    )
    pitch = 24.0 if args.press_control == "raised-spine" else 7.0
    origins, rotations, actions, phases, _ = trajectory(
        path_surface, args.depth_mm * 0.001, dt, DEFAULT_FEED_M_S, pitch
    )
    entry_z = origins[0, 2]
    ramp_end_z = 0.76 * entry_z + 0.24 * origins[phases[0], 2]
    shift = 0
    if args.press_control == "end-entry":
        # Approach the free end at working depth along the tangent of the
        # original path, then follow the recorded poses exactly from z=7 mm.
        shift = round(0.010 / (DEFAULT_FEED_M_S * dt))
        join = round(0.007 / (DEFAULT_FEED_M_S * dt))
        delta = origins[join + 1] - origins[join]
        extension = origins[join] + np.arange(-shift - join, 0)[:, None] * delta
        first_rotations = np.repeat(rotations[join][None], len(extension), axis=0)
        first_actions = np.repeat(actions[join][None], len(extension), axis=0)
        first_actions[:, 0] = extension[:, 2]
        origins = np.vstack((extension, origins[join:]))
        rotations = np.vstack((first_rotations, rotations[join:]))
        actions = np.vstack((first_actions, actions[join:]))
        phases = tuple(k + shift for k in phases)
        if origins[0, 2] <= xyz[:, 2].max() + spacing:
            raise ValueError("End-entry diagnostic must start outside the material")
    steps = phases[-1] if args.full_stroke else round(0.2 / dt)
    if args.forward_only:
        steps = phases[0]
    if args.forward_prefix_ms is not None:
        steps = round(args.forward_prefix_ms * 0.001 / dt)
        if not 1 <= steps <= phases[0]:
            raise ValueError("Forward prefix must fit within the forward stroke")
    phase_stops = np.array([end for end in phases if end <= steps], dtype=int)
    m, graph, broken, _ = make_cut(
        "cucumber",
        xyz,
        properties,
        surface,
        spacing,
        dt,
        actions[:steps],
        origins[: steps + 1],
        rotations[: steps + 1],
        numerics=numerics,
        blade_friction=resolve_blade_friction(material),
        bottom_gap_halfwidth_m=0.012 if args.press_control == "side-support" else 0.0,
    )
    pieces = PieceGrid(m, graph, broken)
    if args.press_control:
        m.run.audit_press = 1
        m.run.press_region = wp.zeros(steps, dtype=wp.vec4, device=m.device)
        m.run.press_terms = wp.zeros(steps, dtype=wp.vec4, device=m.device)
        m.run.press_rest_zone = wp.zeros(steps, dtype=wp.vec3, device=m.device)
        m.run.audit_entry_z = float(entry_z)
        m.run.audit_ramp_end_z = float(ramp_end_z)
        if args.press_control == "soft-contact":
            m.run.audit_knife_normal_scale = 0.25 * m.run.normal_scale
        if args.press_control == "precut":
            ref_meta = json.loads(
                args.precut_reference.with_name("result.json").read_text()
            )
            if not np.isclose(ref_meta["dt_s"], dt, rtol=1e-8, atol=0):
                raise ValueError(
                    "The reference cut and replay require matching physical steps"
                )
            with np.load(args.precut_reference) as reference:
                np.testing.assert_array_equal(reference["rest"], xyz)
                np.testing.assert_array_equal(reference["edges"], graph.edges)
                ref_ticks = np.rint(reference["pose_s"] / dt).astype(int)
                if phases[0] not in ref_ticks:
                    raise ValueError(
                        "Precut control requires a completed reference stroke"
                    )
                check_ticks = ref_ticks[ref_ticks <= phases[0]]
                np.testing.assert_allclose(
                    reference["origins"][: len(check_ticks)],
                    origins[check_ticks],
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    reference["rot"][: len(check_ticks)],
                    rotations[check_ticks],
                    atol=1e-10,
                )
                forward = reference["broken"]
                _, tags = graph.components(
                    graph.edges[(forward == 0) | (forward > phases[0])]
                )
            sizes = np.bincount(tags)
            if len(sizes) < 2:
                raise ValueError("Reference has no detached strip")
            main = tags == np.argsort(sizes)[-2]
            boundary = main[graph.edges[:, 0]] != main[graph.edges[:, 1]]
            broken.assign(boundary.astype("i4"))
            pieces.refresh(0)
    initial_broken = int(np.count_nonzero(broken.numpy()))
    end_ticks = control_end_ticks(steps, dt, 10)
    if args.full_stroke:
        end_ticks = np.union1d(end_ticks, phase_stops)
    buckets = np.maximum(
        8, np.ceil(np.ptp(xyz, axis=0) / (2.1 * m.p.radius)).astype(int) + 2
    )
    m.neighbors = wp.HashGrid(*map(int, buckets), device=m.device)
    m.neighbors.build(m.p.x, 2.1 * m.p.radius)
    with wp.ScopedCapture(device=m.device) as cap:
        for _ in range(8):
            m.substep()
    # Poll on absolute physics ticks, independently of action deadlines.
    poll = numerics["topology_poll_ticks"]
    poll_graph = None
    if args.cached:
        with wp.ScopedCapture(device=m.device) as group:
            for _ in range(poll):
                m.substep()
        poll_graph = group.graph
    checks = np.union1d(np.arange(poll, steps + 1, poll), end_ticks)
    sample_ticks = np.empty(0, dtype=int)
    sampled_positions = []
    if args.full_stroke:
        sample_ticks = np.union1d(
            np.arange(round(0.02 / dt), steps, round(0.02 / dt)),
            np.r_[phase_stops, steps],
        )
        checks = np.union1d(checks, sample_ticks)
    # A diagnostic replay can synchronize every step after initial approach
    # to capture the first contact/volume failure before a runaway step.
    fault_start = round(0.1 / dt)
    if args.first_fault:
        checks = np.union1d(checks, np.arange(fault_start, steps + 1))
        with wp.ScopedCapture(device=m.device) as single_cap:
            m.substep()
    tick = 0
    rows = []
    begin = 0
    wp.synchronize_device(m.device)
    start = perf_counter()
    last_checked = 0
    stop_reason = None
    for end in checks.tolist():
        if poll_graph is not None and end - tick == poll:
            wp.capture_launch(poll_graph)
            tick = end
        while tick + 8 <= end:
            wp.capture_launch(cap.graph)
            tick += 8
        while tick < end:
            if args.first_fault and tick >= fault_start:
                wp.capture_launch(single_cap.graph)
            else:
                m.substep()
            tick += 1
        # Supervise the larger steps at topology-poll boundaries, including
        # between control commands. Preserve diagnostics up to the stopped tick.
        if args.step_us is not None:
            jac_slice = m.log.min_j[last_checked:tick].numpy()
            invalid = np.flatnonzero(~np.isfinite(jac_slice) | (jac_slice <= 0))
            if invalid.size:
                stop_reason = dict(
                    kind="material_volume",
                    first_step=last_checked + int(invalid[0]) + 1,
                )
            last_checked = tick
        if args.first_fault and tick >= fault_start and not stop_reason:
            crossings = int(m.log.crossings[tick - 1 : tick].numpy()[0])
            inside = int(m.log.inside[tick - 1 : tick].numpy()[0])
            vmax = float(np.max(np.linalg.norm(m.p.v.numpy(), axis=1)))
            if crossings or inside:
                stop_reason = dict(
                    kind="particle_in_blade",
                    first_step=tick,
                    crossings=crossings,
                    inside=inside,
                )
            elif not np.isfinite(vmax) or vmax * dt >= spacing:
                stop_reason = dict(
                    kind="particle_travel_exceeds_spacing",
                    first_step=tick,
                    max_speed_m_s=vmax if np.isfinite(vmax) else None,
                )
        if tick % poll == 0 or tick == steps or stop_reason:
            pieces.refresh(tick)
        if args.full_stroke and tick in sample_ticks:
            sampled_positions.append(m.p.x.numpy())
        if tick in end_ticks or stop_reason:
            log = m.log
            force = log.force_impulse[begin:tick].numpy() / dt
            torque = log.moment_impulse[begin:tick].numpy() / dt
            work = log.tool_work[begin:tick].numpy()
            jac = log.min_j[begin:tick].numpy()
            entries = log.crossings[begin:tick].numpy()
            inside = log.inside[begin:tick].numpy()
            pos = m.p.x.numpy()
            finite = bool(
                all(np.isfinite(a).all() for a in (force, torque, work, jac, pos))
            )
            minimum = float(jac.min()) if finite else None
            overflow = bool(
                m.history.h.max_count.numpy()[0] > m.history.h.partner.shape[2]
            )
            row = dict(
                physical_s=tick * dt,
                wall_s=perf_counter() - start,
                min_J=minimum,
                finite=finite,
                contact_overflow=overflow,
                entries=int(entries.sum()),
                inside_particle_steps=int(inside.sum()),
                broken_total=int(np.count_nonzero(broken.numpy())),
                components=len(np.unique(pieces.piece)),
            )
            if finite:
                row.update(
                    mean_force_N=force.mean(axis=0, dtype=float).tolist(),
                    mean_torque_Nm=torque.mean(axis=0, dtype=float).tolist(),
                    work_J=float(work.sum(dtype=float)),
                    peak_force_N=float(np.linalg.norm(force, axis=1).max()),
                    contact_steps=int(np.count_nonzero(np.any(force != 0, axis=1))),
                )
            rows.append(row)
            print(row, flush=True)
            if stop_reason or not finite or minimum <= 0 or overflow:
                break
            begin = tick
            start = perf_counter()
    # Common 5 ms force windows; round boundaries to the closest physical
    # tick. Raw impulses are summed before dividing by actual bin duration.
    bin_ticks = np.rint(np.arange(0, tick * dt + dt / 2, 0.005) / dt).astype(int)
    bin_ticks = np.unique(np.r_[bin_ticks[bin_ticks < tick], tick])
    impulses = np.column_stack(
        (m.log.force_impulse[:tick].numpy(), m.log.moment_impulse[:tick].numpy())
    )
    bin_impulse = np.add.reduceat(impulses.astype(float), bin_ticks[:-1], axis=0)
    entries = np.flatnonzero(m.log.crossings[:tick].numpy())
    samples = {}
    press_data = {}
    if args.press_control:
        series = np.column_stack(
            (
                m.run.press_region[:tick].numpy(),
                m.run.press_terms[:tick].numpy(),
                m.log.clamp_impulse[:tick].numpy()[:, 1],
                m.run.press_rest_zone[:tick].numpy(),
            )
        ).astype(float)
        press_data["window_press_N"] = np.add.reduceat(
            series, bin_ticks[:-1], axis=0
        ) / (np.diff(bin_ticks)[:, None] * dt)
    scores = None
    if args.full_stroke:
        from peeling_env.metrics import score_material

        samples = dict(
            sample_s=np.r_[0, sample_ticks[sample_ticks <= tick]] * dt,
            positions=np.array([xyz, *sampled_positions], dtype=np.float32),
            pose_s=bin_ticks * dt,
            origins=origins[bin_ticks],
            rot=rotations[bin_ticks],
        )
        if (
            tick == steps
            and not stop_reason
            and args.forward_prefix_ms is None
            and rows[-1]["finite"]
            and rows[-1]["min_J"] > 0
            and not rows[-1]["contact_overflow"]
        ):
            scores = score_material(xyz, skin, pieces.piece, spacing)
    np.savez_compressed(
        args.out / "trajectory.npz",
        window_end_s=bin_ticks[1:] * dt,
        window_wrench=bin_impulse / (np.diff(bin_ticks)[:, None] * dt),
        rest=xyz,
        skin=skin,
        final_positions=m.p.x.numpy(),
        broken=broken.numpy(),
        edges=graph.edges,
        tip=origins[: tick + 1 : round(0.001 / dt)],
        **samples,
        **press_data,
    )
    scope = "fixed local patch, first two control intervals of archive path"
    if args.full_stroke:
        scope = (
            "full 28 mm forward stroke"
            if args.forward_only
            else "full 28 mm nominal local stroke and withdrawal"
        )
    if args.forward_prefix_ms is not None:
        scope = "initial portion of full-patch 28 mm forward stroke"
    result = dict(
        solver="3D reference-grid TLMPM / MUSL",
        setting=args.setting,
        cached_neighbors_and_poll_graph=args.cached,
        scope=scope,
        nominal_depth_mm=args.depth_mm,
        press_control=args.press_control,
        patch_depth_m=patch_depth,
        pitch_deg=pitch,
        reference_time_offset_s=shift * dt,
        initial_broken=initial_broken,
        normal_scale=float(m.run.normal_scale),
        knife_normal_scale=float(m.run.audit_knife_normal_scale or m.run.normal_scale),
        initial_anchored_nodes=int(np.count_nonzero(pieces.raw_anchor)),
        forward_prefix_ms=args.forward_prefix_ms,
        youngs_moduli_MPa={n: material[n]["E_MPa"] for n in ("Peel", "Pulp")},
        phase_end_s=(np.asarray(phases) * dt).tolist(),
        scores=scores,
        particle_spacing_m=spacing,
        path_surface_spacing_m=0.00062,
        total_material_mass_kg=float(properties[:, 0].sum() * spacing**3),
        tissue_profile=DEFAULT_PROFILE,
        grid_m=grid_m,
        dt_s=dt,
        requested_dt_s=requested_dt,
        default_cfl_limit_s=default_numerics["cfl_limit_s"],
        step_courant=dt * max(numerics["wave_speed_m_s"].values()) / grid_m,
        experimental_cfl_factor=0.6 if args.step_us is not None else 0.2,
        first_fault_replay=args.first_fault,
        first_knife_entry_s=float((entries[0] + 1) * dt) if len(entries) else None,
        stop_reason=stop_reason,
        cfl_limit_s=numerics["cfl_limit_s"],
        particles=len(xyz),
        skin_particles=int(skin.sum()),
        sampled_span_mm=(1000 * np.ptp(xyz, axis=0)).tolist(),
        feed_m_s=DEFAULT_FEED_M_S,
        control_hz=10,
        intervals=rows,
        full_length_episode=False,
    )
    (args.out / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--setting", choices=["reference", "coarser-grid"], required=True)
    p.add_argument(
        "--cached",
        action="store_true",
        help="Use the archived neighbor cache, compact diagnostics and one CUDA graph per topology poll.",
    )
    p.add_argument(
        "--step-us",
        type=int,
        choices=[3, 4, 10],
        help="Fixed-grid experiment with monitored substeps and a separate CFL factor of 0.6",
    )
    p.add_argument(
        "--first-fault",
        action="store_true",
        help="Diagnostic replay: stop on the first invalid contact, inversion or step traversing a particle spacing after 0.1 s.",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--press-control",
        choices=[
            "baseline",
            "soft-contact",
            "side-support",
            "precut",
            "raised-spine",
            "deeper-support",
            "end-entry",
        ],
        help="Replay with vertical load accounting and an optional single change to knife contact, knife pitch, bottom support, or initial topology.",
    )
    p.add_argument(
        "--precut-reference",
        type=Path,
        help="Completed matched trajectory.npz for the diagnostic precut control.",
    )
    p.add_argument(
        "--spacing-mm",
        type=float,
        default=0.62,
        help="Material point spacing on the resampled cucumber.",
    )
    p.add_argument(
        "--depth-mm", type=float, default=1.5, help="Central nominal knife depth in mm."
    )
    p.add_argument(
        "--forward-only",
        action="store_true",
        help="Stop the full-patch experiment at the end of the 28 mm forward stroke.",
    )
    p.add_argument(
        "--full-stroke",
        action="store_true",
        help="Use the full local coupon, complete nominal 28 mm stroke and withdrawal.",
    )
    p.add_argument("--wall-limit-s", type=float, default=150)
    p.add_argument(
        "--uniform-e-mpa",
        type=float,
        help="Use one Young's modulus for both tissues in a diagnostic run.",
    )
    p.add_argument(
        "--forward-prefix-ms",
        type=float,
        help="Time the initial portion of the prescribed forward stroke.",
    )
    p.set_defaults(record_motion=None)
    args = p.parse_args()
    if (args.press_control == "precut") != (args.precut_reference is not None):
        p.error("The precut diagnostic requires --precut-reference")
    if not 0 < args.spacing_mm < float("inf"):
        p.error("--spacing-mm must be positive and finite")
    if not 0 < args.depth_mm < float("inf"):
        p.error("--depth-mm must be a positive finite length")
    if args.forward_only and not args.full_stroke:
        p.error("--forward-only needs --full-stroke")
    if args.forward_prefix_ms is not None and (
        not args.forward_only or not 0 < args.forward_prefix_ms < float("inf")
    ):
        p.error(
            "--forward-prefix-ms needs --forward-only and a positive finite duration"
        )
    if args.uniform_e_mpa is not None and not 0 < args.uniform_e_mpa < float("inf"):
        p.error("--uniform-e-mpa must be positive and finite")
    result = run_in_budget(run, args, STARTED)
    print(json.dumps(result, indent=2))
