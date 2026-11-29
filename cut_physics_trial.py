"""Reproducible straight-knife coupon trial in SI units with substep wrench traces."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from reference_cut import ReferenceCut, knife_geometry  # noqa: E402


def block(spacing, stagger=False, sample_seed=None):
    dims = np.rint(np.array([0.006, 0.012, 0.006]) / spacing).astype(int)
    indices = np.indices(dims).reshape(3, -1).T + 0.5
    if stagger:
        # Stratify within the same physical cells, preserving point count and total mass.
        parity = (np.floor(indices[:, 0]) + np.floor(indices[:, 2])).astype(int) % 2
        indices[:, 1] += 0.25 * (2 * parity - 1)
    if sample_seed is not None:
        # Paired lateral offsets preserve mass and center of mass. Keep the outside
        # columns fixed and move each interior sample within its original cell.
        nx, ny, nz = dims
        if nx % 2:
            raise ValueError("Balanced sample layouts need an even number of X columns")
        rng = np.random.default_rng(sample_seed)
        shifts = rng.uniform(-0.45, 0.45, (nx // 2, nz))
        offsets = np.repeat(shifts, 2, axis=0)
        offsets[1::2] *= -1
        ix, iy, iz = np.floor(indices).astype(int).T
        indices[:, 1] += offsets[ix, iz] * ((iy > 0) & (iy < ny - 1))
    return (indices - [dims[0] / 2, dims[1] / 2, 0]) * spacing


def protocol(case, speed, dt, indent_mm=1.1):
    height = 0.007
    chunks = []
    marks = {}
    steps = 0

    def move(name, target, velocity, anchor=1.0, accel=0.0, duration=None):
        nonlocal steps, height
        if duration is None:
            duration = abs(target - height) / velocity
        n = max(1, round(duration / dt))
        vel = (target - height) / (n * dt)
        chunk = np.tile([height, vel, anchor, accel], (n, 1))
        chunk[:, 0] += np.arange(n) * dt * vel
        height = target
        chunks.append(chunk)
        steps += n
        marks[name] = steps

    target = {
        "air": 0.0068,
        "indent": 0.006 - indent_mm * 0.001,
        "half": 0.003,
        "full": -0.001,
    }[case]
    move("down", target, speed)
    move("withdrawn", 0.007, speed)
    return np.row_stack(chunks), marks


def summaries(
    sim,
    states,
    path,
    dt,
    speed,
    action,
    marks,
    spacing,
    dx,
    case,
    keff,
    friction,
    material,
    xyz,
    wrist,
):
    data = {k: getattr(sim.log, k).numpy() for k in sim.log._cls.__annotations__}
    data["action"] = action
    mass = sim.p.mass
    if not all(np.isfinite(a).all() for a in data.values()) or not all(
        np.isfinite(a).all() for snap in states.values() for a in snap.values()
    ):
        raise FloatingPointError("Nonfinite state or trace")
    np.savez_compressed(path / "substeps.npz", **data)
    np.savez_compressed(
        path / "states.npz",
        rest=xyz,
        **{
            key + "_" + phase: state
            for phase, end in marks.items()
            for key, state in states[end].items()
        },
    )
    n = len(action)
    # Aggregate intervals without straddling command changes.
    starts = np.unique(
        np.r_[np.arange(0, n, max(1, round(0.001 / dt))), list(marks.values()), 0, n]
    )
    rows = []
    for a, b in zip(starts[:-1], starts[1:]):
        elapsed = dt * (b - a)
        f = data["force_impulse"][a:b].sum(0, dtype=np.float64) / elapsed
        m = data["moment_impulse"][a:b].sum(0, dtype=np.float64) / elapsed
        rows.append(
            [
                b * dt,
                (0.006 - action[b - 1, 0] - action[b - 1, 1] * dt) * 1000,
                *f,
                *m,
                data["tool_work"][a:b].sum(dtype=float),
                *data["energy"][b - 1],
                int(data["crossings"][a:b].sum()),
                int(data["inside"][a:b].sum()),
            ]
        )
    with (path / "wrench.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "time_s",
                "depth_mm",
                "Fx_N",
                "Fy_N",
                "Fz_N",
                "Mx_Nm",
                "My_Nm",
                "Mz_Nm",
                "window_work_J",
                "kinetic_J",
                "strain_J",
                "entries",
                "inside_particle_steps",
            ]
        )
        out.writerows(rows)
    down = marks["down"]
    load = np.array([row for row in rows if row[0] <= down * dt + 1.0e-12])
    impulse = data["force_impulse"].sum(0, dtype=float)
    loadwork = data["tool_work"][:down].sum(dtype=float)
    p_external = (
        -impulse
        + data["clamp_impulse"].sum(0, dtype=float)
        + data["load_impulse"].sum(0, dtype=float)
    )
    final = states[n]
    total_momentum = final["v"].sum(0, dtype=float) * mass
    energy = data["energy"][-1].sum()
    residual = data["tool_work"].sum(dtype=float) - energy
    if data["min_j"].min() <= 0.0:
        raise FloatingPointError("Inverted material element")
    summary = dict(
        case=case,
        speed_m_s=speed,
        dt_s=dt,
        spacing_m=spacing,
        grid_spacing_m=dx,
        keff_J_m2=keff,
        knife_friction=friction,
        material=material,
        particles=len(xyz),
        sample_size_m=[0.006, 0.012, 0.006],
        wrist_local_m=list(wrist),
        anchor_abs_y_m=sim.anchor_y,
        gravity_m_s2=0.0,
        elastic_only=True,
        pic_blend_per_step=sim.run.pic,
        normal_impulse_scale=sim.run.normal_scale,
        face_friction=0.2,
        radius_m=sim.p.radius,
        peak_window_Fz_N=float(load[:, 4].max()),
        My_at_Fz_peak_Nm=float(load[np.argmax(load[:, 4]), 6]),
        downstroke_work_mJ=loadwork * 1000,
        cycle_work_mJ=float(data["tool_work"].sum(dtype=float) * 1000),
        cumulative_gate_work_mJ=float(final["work"].sum(dtype=float) * 1000),
        threshold_reached=int(
            np.sum(final["work"] >= keff * spacing**2 * (1 - 1.0e-5))
        ),
        min_J=float(data["min_j"].min()),
        segment_entries=int(data["crossings"].sum()),
        max_inside_particles=int(data["inside"].max()),
        segment_clearance_lower_bound_mm=float(data["min_segment_bound"].min() * 1000),
        minimum_center_clearance_mm=float(data["min_center_gap"].min() * 1000),
        inside_particle_steps=int(data["inside"].sum()),
        max_momentum_error_Ns=float(abs(total_momentum - p_external).max()),
        unallocated_cycle_work_mJ=float(residual * 1000),
        particles_by_side_down=[
            int(v) for v in np.bincount(states[down]["side"], minlength=3)
        ],
        max_down_displacement_mm=float(
            np.linalg.norm(states[down]["x"] - xyz, axis=1).max() * 1000
        ),
        steps=n,
        phase_end_steps=marks,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["air", "indent", "half", "full"])
    parser.add_argument(
        "--repeat-stroke",
        action="store_true",
        help="Repeat the identical path after withdrawal from the same material state",
    )
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument(
        "--indent-mm", type=float, help="Maximum depth below the intact coupon top"
    )
    parser.add_argument("--dt", type=float, default=5.0e-6)
    parser.add_argument("--spacing", type=float, default=0.001)
    parser.add_argument("--keff", type=float, default=80.0)
    parser.add_argument("--friction", type=float, default=0.03)
    parser.add_argument(
        "--lateral-mm",
        type=float,
        default=0.0,
        help="Knife translation across particle rows",
    )
    model = parser.add_mutually_exclusive_group()
    model.add_argument(
        "--blademaster",
        action="store_true",
        help="Single-cut BladeMaster reproduction with MUSL and history-based friction",
    )
    parser.add_argument(
        "--contact-work-audit",
        action="store_true",
        help="Measure signed contact work with accepted material-point displacements",
    )
    parser.add_argument("--gamma-k", type=float, default=0.25)
    parser.add_argument("--gamma-c", type=float, default=0.25)
    parser.add_argument(
        "--static-friction",
        type=float,
        help="Tool static coefficient (default equals kinetic)",
    )
    parser.add_argument("--face-static-friction", type=float, default=0.20)
    model.add_argument(
        "--surface-pitch-mm",
        type=float,
        choices=[0.25, 0.5, 0.75, 1.0],
        help="Integrate pressure over the clipped blade/upper-surface contact patch",
    )
    parser.add_argument(
        "--surface-pressure",
        type=float,
        default=1e13,
        help="Normal traction per metre of overlap (Pa/m)",
    )
    model.add_argument(
        "--contact-spacing-mm",
        type=float,
        choices=[0.5, 0.75, 1.0],
        help="Use an independent intact-material contact quadrature",
    )
    parser.add_argument(
        "--contact-seed",
        type=int,
        help="Perturb only the independent contact quadrature",
    )
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--sample-seed",
        type=int,
        help="Balanced subcell offsets in the lateral direction",
    )
    parser.add_argument(
        "--grid-mm",
        type=float,
        help="Reference grid spacing in mm (default: twice particle spacing)",
    )
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument(
        "--swept-work-gate",
        action="store_true",
        help="Cap forward work by newly swept reference XZ area for this vertical coupon cut",
    )
    gate.add_argument(
        "--no-work-gate",
        action="store_true",
        help="Disable the edge work cap, keeping cut-side updates",
    )
    sampling.add_argument(
        "--stagger",
        action="store_true",
        help="Perturb sampling within cells of the same specimen",
    )
    parser.add_argument(
        "--timeline",
        action="store_true",
        help="Export measured particle and tool samples",
    )
    parser.add_argument(
        "--fixed-contact-stiffness",
        action="store_true",
        help="Hold s_n/dt^2 at its reference value for the timestep sensitivity check",
    )
    parser.add_argument(
        "--contact-samples",
        action="store_true",
        help="Save and re-integrate sampled point reactions",
    )
    parser.add_argument(
        "--anchor-mm",
        type=float,
        default=5.0,
        help="Reference-grid clamp threshold in absolute Y (mm)",
    )
    parser.add_argument("--wrist-x-mm", type=float, default=100.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not all(
        np.isfinite(v) and v > 0 for v in (args.speed, args.dt, args.spacing, args.keff)
    ):
        parser.error("speed, dt, spacing and keff must be finite and positive")
    if (
        args.spacing not in (0.001, 0.00075, 0.0005, 0.00025)
        or not 0 <= args.friction <= 1
    ):
        parser.error(
            "use 1, 0.75, 0.5 or 0.25 mm spacing and a friction coefficient between 0 and 1"
        )
    material = json.loads(
        (ROOT / "examples/cucumber/2026_0000/sample.json").read_text()
    )["materials"]["Pulp"]
    wave = np.sqrt(
        material["E_MPa"]
        * 1.0e6
        * (1 - material["nu"])
        / (material["density_kg_m3"] * (1 + material["nu"]) * (1 - 2 * material["nu"]))
    )
    if args.sample_seed is not None and args.sample_seed < 0:
        parser.error("seed must be nonnegative")
    dx = 2 * args.spacing if args.grid_mm is None else args.grid_mm * 0.001
    if not np.isfinite(dx) or not args.spacing <= dx <= 0.002:
        parser.error("grid spacing must be between the particle spacing and 2 mm")
    if args.dt > 0.2 * dx / wave:
        parser.error("timestep exceeds the coupon CFL limit")
    if args.indent_mm is not None and (
        args.case != "indent" or not 0 < args.indent_mm <= 1.1
    ):
        parser.error("--indent-mm requires the indent case and a depth in (0, 1.1] mm")
    action, marks = protocol(args.case, args.speed, args.dt, args.indent_mm or 1.1)
    if args.repeat_stroke:
        n = len(action)
        action = np.concatenate([action, action])
        marks.update(repeat_down=n + marks["down"], repeat_withdrawn=2 * n)
    xyz = block(args.spacing, args.stagger, args.sample_seed)
    if not np.isfinite(args.anchor_mm) or args.anchor_mm <= 0:
        parser.error("Clamp threshold must be finite and positive")
    if not np.isfinite(args.wrist_x_mm):
        parser.error("wrist coordinates must be finite")
    offset = args.lateral_mm * 0.001
    if not np.isfinite(offset) or abs(offset) > 0.002:
        parser.error("keep the blade within 2 mm of the coupon center")
    mesh = knife_geometry(ROOT)
    mesh[0][:, 1] += offset
    mesh[2][:, 1] += offset
    wrist = [args.wrist_x_mm * 0.001, offset, 0.03]
    if args.swept_work_gate and args.case not in ("half", "full"):
        parser.error("swept work budget requires a half or full cut")
    quadrature = None
    if args.contact_seed is not None and (
        (args.contact_spacing_mm is None and args.surface_pitch_mm is None)
        or args.contact_seed < 0
    ):
        parser.error(
            "contact seed needs an independent contact quadrature and must be nonnegative"
        )
    if args.contact_spacing_mm is not None:
        if args.case not in ("air", "indent"):
            parser.error(
                "independent contact sampling currently supports air and indent only"
            )
        pitch = args.contact_spacing_mm * 0.001
        quadrature = (block(pitch, sample_seed=args.contact_seed), pitch)
    surface = None
    if args.surface_pitch_mm is not None:
        if (
            args.case not in ("air", "indent")
            or not np.isfinite(args.surface_pressure)
            or args.surface_pressure <= 0
        ):
            parser.error(
                "Surface contact supports intact shallow indentation and positive finite pressure stiffness"
            )
        surface = (
            args.surface_pitch_mm * 0.001,
            args.contact_seed,
            args.surface_pressure,
        )
    if args.contact_work_audit and not args.blademaster:
        parser.error("--contact-work-audit requires --blademaster")
    sim = ReferenceCut(
        mesh,
        xyz,
        args.spacing,
        dx,
        material,
        action,
        args.dt,
        args.keff,
        args.friction,
        args.case in ("half", "full"),
        wrist,
        args.anchor_mm * 0.001,
        normal_scale=0.25 * (args.dt / 5.0e-6) ** 2
        if args.fixed_contact_stiffness
        else 0.25,
        gate_enabled=not args.no_work_gate,
        contact_quadrature=quadrature,
        swept_gate=args.swept_work_gate,
        surface_contact=surface,
        blademaster=args.blademaster,
        gamma_k=args.gamma_k,
        gamma_c=args.gamma_c,
        static_friction=args.static_friction,
        face_static_friction=args.face_static_friction,
        contact_work_audit=args.contact_work_audit,
    )
    frame_steps = np.unique(
        np.r_[np.linspace(0, len(action), 65).astype(int), list(marks.values())]
    )
    snapshots = (
        frame_steps[frame_steps > 0]
        if args.timeline or args.contact_samples
        else marks.values()
    )
    states = sim.execute(
        len(action),
        snapshots,
        args.contact_samples,
        history_steps=[marks["withdrawn"]]
        if args.blademaster and args.case in ("half", "full")
        else [],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    report = summaries(
        sim,
        states,
        args.out,
        args.dt,
        args.speed,
        action,
        marks,
        args.spacing,
        dx,
        args.case,
        args.keff,
        args.friction,
        material,
        xyz,
        wrist,
    )
    if sim.history is not None:
        h = sim.history.h
        modes = h.modes.numpy()
        tangential = h.friction_energy.numpy()
        if not np.isfinite(tangential).all():
            raise FloatingPointError("Nonfinite tangential contact energy")
        np.savez_compressed(
            args.out / "friction.npz",
            modes=modes,
            tangential_work_J=tangential[:, :2],
            spring_energy_J=tangential[:, 2:],
        )
        report["blademaster"] = dict(
            gamma_k=h.gamma_k,
            gamma_c=h.gamma_c,
            static_friction=h.mu_static_tool,
            face_static_friction=h.mu_static_pair,
            intact_neighbor_exclusion_mm=h.intact_exclusion * 1000,
            max_concurrent_partners=int(h.max_count.numpy()[0]),
            contact_steps=dict(
                zip(
                    ("tool_stick", "tool_slip", "pair_stick", "pair_slip"),
                    modes.sum(axis=0, dtype=int).tolist(),
                )
            ),
            signed_tangential_work_mJ=(
                tangential[:, :2].sum(0, dtype=float) * 1000
            ).tolist(),
            peak_stored_spring_energy_mJ=(tangential[:, 2:].max(0) * 1000).tolist(),
        )
        if h.audit:
            signed = h.accepted_work.numpy()
            gate = h.gate_work.numpy()
            if not np.isfinite(signed).all() or not np.isfinite(gate).all():
                raise FloatingPointError("Nonfinite displacement-based contact work")
            np.savez_compressed(
                args.out / "contact-work.npz", accepted_work_J=signed, gate_work_J=gate
            )
            report["accepted_contact_work_mJ"] = dict(
                zip(
                    ("tool_tangent", "pair_tangent", "tool_all", "pair_all"),
                    (signed.sum(0, dtype=float) * 1000).tolist(),
                )
            )
            report["accepted_contact_work_mJ"]["gate_component"] = float(
                gate.sum(dtype=float) * 1000
            )
    if sim.surface is not None:
        trace = {
            name: getattr(sim.surface.trace, name).numpy()
            for name in sim.surface.trace._cls.__annotations__
        }
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite surface contact trace")
        if trace["invalid"].any():
            bad = np.flatnonzero(trace["invalid"])
            refusal = dict(
                status="outside_surface_contact_domain",
                spacing_mm=args.spacing * 1000,
                grid_mm=dx * 1000,
                pitch_mm=args.surface_pitch_mm,
                pressure_Pa_m=args.surface_pressure,
                dt_us=args.dt * 1e6,
                first_invalid_time_ms=float(bad[0] * args.dt * 1e3),
                invalid_substeps=len(bad),
                max_folded_faces=int(trace["folded"].max()),
                max_out_of_bounds_faces=int((trace["invalid"] - trace["folded"]).max()),
            )
            (args.out / "surface-domain.json").write_text(
                json.dumps(refusal, indent=2) + "\n"
            )
            print(json.dumps(refusal, indent=2), file=sys.stderr)
            sys.exit(3)
        np.savez_compressed(args.out / "surface.npz", **trace)
        report["surface_contact"] = dict(
            method="clipped_triangle_pressure",
            friction_update="post_normal_grid_mass_limited",
            pitch_mm=args.surface_pitch_mm,
            seed=args.contact_seed,
            pressure_Pa_m=args.surface_pressure,
            max_area_mm2=float(trace["contact_area"].max() * 1e6),
            max_normal_overlap_mm=float(trace["max_gap"].max() * 1000),
        )
    if args.contact_samples:
        selected = np.array(sorted(states))
        pos = np.stack([states[k]["last_surface"] for k in selected])
        reactions = np.stack([states[k]["last_reaction"] for k in selected])
        origins = np.tile(wrist, (len(selected), 1))
        origins[:, 2] += action[selected - 1, 0]
        js = reactions.sum(1, dtype=float)
        ls = np.cross(pos - origins[:, None, :], reactions).sum(1, dtype=float)
        for measured, recorded, contributions, floor, name in [
            (
                js,
                sim.log.force_impulse.numpy()[selected - 1],
                reactions,
                1e-11,
                "force_Ns",
            ),
            (
                ls,
                sim.log.moment_impulse.numpy()[selected - 1],
                np.cross(pos - origins[:, None, :], reactions),
                1e-12,
                "torque_Nms",
            ),
        ]:
            error = np.abs(measured - recorded)
            if sim.surface is None:
                np.testing.assert_allclose(measured, recorded, rtol=2e-5, atol=floor)
            else:
                # Opposing face tractions nearly cancel. Bound float32 sum error
                # with the absolute terms before cancellation, per axis and step.
                tolerance = (
                    floor
                    + 2e-5 * np.abs(recorded)
                    + 8
                    * np.finfo(np.float32).eps
                    * np.abs(contributions).sum(axis=1, dtype=float)
                )
                if np.any(error > tolerance):
                    raise RuntimeError(
                        f"Surface patch impulses do not reproduce the {name} trace"
                    )
            report["max_reintegration_error_" + name] = float(error.max())
        np.savez_compressed(
            args.out / "point_contacts.npz",
            step=selected,
            wrist_m=origins,
            surface_m=pos,
            reaction_Ns=reactions,
        )
        report["reintegration_samples"] = len(selected)
        report["nonzero_point_impulses"] = int(
            np.count_nonzero(np.linalg.norm(reactions, axis=2))
        )
    if args.timeline:
        z = np.r_[action[:, 0], action[-1, 0] + args.dt * action[-1, 1]]
        np.savez_compressed(
            args.out / "timeline.npz",
            time_s=frame_steps * args.dt,
            knife_z=z[frame_steps],
            x=np.stack(
                [xyz.astype("f4") if n == 0 else states[n]["x"] for n in frame_steps]
            ),
            side=np.stack(
                [
                    np.zeros(len(xyz), "i4") if n == 0 else states[n]["side"]
                    for n in frame_steps
                ]
            ),
        )
    if args.swept_work_gate:
        widths, tops = sim.area_strips.T
        for step, state in states.items():
            budget = (
                args.keff
                * widths
                * np.clip(tops - sim.deepest_tip[step - 1], 0, args.spacing)
            )
            if np.any(state["work"] > budget + 1e-10):
                raise RuntimeError(
                    "Particle exceeded its cumulative swept-area work budget"
                )
        report["swept_reference_area_mm2"] = budget.sum() / args.keff * 1e6
        report["allocated_budget_mJ"] = budget.sum() * 1000
        report["threshold_reached"] = int(
            np.sum((budget > 1e-12) & (state["work"] >= budget * (1 - 1e-5)))
        )
    if args.repeat_stroke:
        first = marks["withdrawn"]
        second = marks["repeat_down"]
        report["repeat_additional_gate_work_mJ"] = float(
            np.sum(states[second]["work"] - states[first]["work"], dtype=float) * 1000
        )
        report["repeat_downstroke_external_work_mJ"] = float(
            sim.log.tool_work.numpy()[first:second].sum(dtype=float) * 1000
        )
        if args.swept_work_gate and report["repeat_additional_gate_work_mJ"] != 0:
            raise RuntimeError(
                "Revisiting the same path consumed an additional swept-area budget"
            )
    report["work_gate_model"] = (
        "swept_reference_area" if args.swept_work_gate else "per_particle"
    )
    if not sim.run.gate:
        report["work_gate_model"] = "off"
    report["contact_spacing_mm"] = args.contact_spacing_mm
    report["contact_seed"] = args.contact_seed
    report["work_gate_active"] = bool(sim.run.gate)
    report["sample_seed"] = args.sample_seed
    report["sample_staggered"] = args.stagger
    report["lateral_mm"] = args.lateral_mm
    (args.out / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (args.out / "surface-domain.json").unlink(missing_ok=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
