"""Robot-free single-stroke fruit peel. Run with ./python.sh scripts/peeling/trial.py CASE."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from fruit_setup import PATCHES, sample_dir, stroke_depth
from peeling_env.fruit import (
    DEFAULT_FEED_M_S,
    DEFAULT_PROFILE,
    MATERIAL_PROFILES,
    peeling_material,
)
from peeling_env.material_response import stress_exposure, time_settings
from serial import join_strokes
import warp as wp
from peeling_env.physics import (
    resolve_blade_friction,
    ROOT,
    PieceGrid,
    knife_geometry as knife_geometry,
    make_cut,
    mesh_points as mesh_points,
    patch,
    sample_frames,
    surface as surface,
    trajectory,
)

SAMPLE = sample_dir("cucumber")
CASES = {"air": -0.003, "shallow": 0.0015, "deep": 0.0038}
CENTER = np.array(PATCHES["cucumber"][0])


def simulate(args):
    wp.init()
    spacing = args.spacing
    fruit = getattr(args, "fruit", "cucumber")
    material = peeling_material(fruit, args.material_profile)
    blade_friction = resolve_blade_friction(material, args.blade_friction)
    numerics = time_settings(material, spacing, args.dt)
    dt, dx = numerics["dt_s"], numerics["grid_m"]
    xyz, skin, depth, materials, grid = patch(
        spacing, args.base_depth, args.back_extent, fruit, material
    )
    serial = args.case == "serial"
    if serial and fruit != "cucumber":
        raise ValueError("The two-stroke fixture is registered on the cucumber only")
    if args.case == "middle" and fruit == "cucumber":
        raise ValueError("The intermediate preset is defined for apple and avocado")
    case = "shallow" if serial else args.case
    nominal_depth = CASES[case] if fruit == "cucumber" else stroke_depth(fruit, case)
    if getattr(args, "depth_mm", None) is not None:
        if serial or not np.isfinite(args.depth_mm):
            raise ValueError("A finite depth override requires a single stroke")
        nominal_depth = args.depth_mm * 0.001
    first = trajectory(grid, nominal_depth, dt, args.speed, args.pitch)
    origins, rot, action, phases, waypoints = first
    if serial:
        if not args.private_grid:
            raise ValueError(
                "Serial strokes need independent reference grids for detached pieces"
            )
        second = trajectory(
            grid, CASES["shallow"], dt, args.speed, args.pitch, lane=0.009
        )
        origins, rot, action, stroke_phases, stroke_starts, serial_frames, waypoints = (
            join_strokes(first, second, dt, args.speed)
        )
        phases = stroke_phases[-1]
    else:
        stroke_phases = np.array([phases])
        stroke_starts = np.array([0])
    model, graph, broken, (verts, faces, edge) = make_cut(
        fruit,
        xyz,
        materials,
        grid,
        spacing,
        dt,
        action,
        origins,
        rot,
        serial=serial,
        private_grid=args.private_grid,
        gravity=args.gravity,
        numerics=numerics,
        blade_friction=blade_friction,
        blade_damping_ratio=args.blade_damping_ratio,
    )
    frames = serial_frames if serial else sample_frames(phases)
    pieces = PieceGrid(model, graph, broken, args.private_grid, serial)
    states = []
    banks = []
    done = 0
    with wp.ScopedCapture(device=model.device) as cap:
        for _ in range(8):
            model.substep()
    poll = numerics["topology_poll_ticks"]
    polls = np.arange(poll, phases[0] + 1, poll) if args.private_grid else []
    stops = np.union1d(frames, polls).astype(int)
    probe_rows = []
    stress_samples = []
    stress_seen = np.zeros(len(xyz), dtype=bool)
    refs = material.get("mechanical_tests", {}).get("stress_references")
    if args.probe_ms is not None:
        limit = min(phases[-1], max(1, round(args.probe_ms * 0.001 / dt)))
        stops = np.union1d(stops[stops <= limit], [limit])
    for end in stops:
        while done + 8 <= end:
            wp.capture_launch(cap.graph)
            done += 8
        while done < end:
            model.substep()
            done += 1
        if args.private_grid and end <= phases[0]:
            pieces.refresh(end)
        if serial and end == stroke_phases[0, -1]:
            severed = broken.numpy() > 0
            i, j = graph.edges[severed].T
            print(
                "first stroke",
                sorted(np.bincount(pieces.piece), reverse=True)[:8],
                "internal severed bonds",
                int((pieces.piece[i] == pieces.piece[j]).sum()),
                flush=True,
            )
            model.history.h.prior_side.assign(model.p.side.numpy())
            model.history.h.two_strokes = 1
            model.p.history = model.history.h
            model.g.fields = model.fields = 9
            # Save both cut-bank digits, including any partially cut tissue connected
            # around an old crack tip. Keep the particle work cap across both strokes.
            model.p.side.zero_()
            model.run.last_engaged.zero_()
            with wp.ScopedCapture(device=model.device) as cap:
                for _ in range(8):
                    model.substep()
        sample_stress = refs and (end in frames or args.probe_ms is not None)
        if sample_stress or args.probe_ms is not None:
            deformation = model.p.F.numpy()
        if sample_stress:
            stress_samples.append(
                dict(
                    time_s=float(end * dt),
                    tissues=stress_exposure(deformation, skin, material, stress_seen),
                )
            )
        if args.probe_ms is not None:
            determinant = np.linalg.det(deformation)
            worst = determinant.argmin()
            position = model.p.x.numpy()[worst]
            local = Rotation.from_quat(rot[end]).inv().apply(position - origins[end])
            edge_height = np.interp(local[0], edge[:, 0], edge[:, 2])
            probe_rows.append(
                dict(
                    time_ms=round(float(end * dt * 1000), 5),
                    min_J=float(determinant[worst]),
                    inverted_particles=int((determinant <= 0).sum()),
                    particle_id=int(worst),
                    tissue="skin" if skin[worst] else "pulp",
                    connected_components=len(np.unique(pieces.piece)),
                    rest_depth_mm=float(depth[worst] * 1000),
                    edge_offset_mm=[
                        float(local[1] * 1000),
                        float((local[2] - edge_height) * 1000),
                    ],
                )
            )
            if sample_stress:
                probe_rows[-1]["stress_exposure"] = stress_samples[-1]["tissues"]
            continue
        if end not in frames:
            continue
        states.append(model.p.x.numpy())
        banks.append(model.p.side.numpy())
        if not np.isfinite(states[-1]).all():
            raise ValueError(f"Nonfinite frame at {end}")
    if args.probe_ms is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.case}-deformation.json").write_text(
            json.dumps(probe_rows, indent=2) + "\n"
        )
        return
    if model.history.h.max_count.numpy()[0] > model.history.h.partner.shape[2]:
        raise RuntimeError("Pair contact buffer overflow")
    logs = {
        k: getattr(model.log, k).numpy()
        for k in (
            "force_impulse",
            "moment_impulse",
            "tool_work",
            "min_j",
            "crossings",
            "inside",
            "min_center_gap",
            "energy",
            "friction_loss",
            "blade_dashpot_work",
        )
    }
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / f"{args.case}.npz",
        fruit=fruit,
        material_profile=args.material_profile,
        blade_friction=blade_friction,
        blade_damping_ratio=args.blade_damping_ratio,
        material_json=json.dumps(material),
        command_depth_m=nominal_depth,
        x=np.array(states),
        side=np.array(banks),
        skin=skin,
        depth=depth,
        edges=graph.edges,
        break_step=broken.numpy(),
        frames=frames,
        final_index=model.p.index.numpy(),
        previous_bank=model.history.h.prior_side.numpy()
        if serial
        else np.empty(0, dtype=np.int32),
        final_anchor=model.g.anchor.numpy(),
        split_updates=np.asarray(pieces.split_steps),
        private_grid=args.private_grid,
        origins=origins[frames],
        rot=rot[frames],
        phases=phases,
        stroke_phases=stroke_phases,
        stroke_starts=stroke_starts,
        dt=dt,
        numerics_json=json.dumps(numerics),
        stress_samples_json=json.dumps(stress_samples, allow_nan=False),
        spacing=spacing,
        dx=dx,
        speed=args.speed,
        base_depth=args.base_depth,
        back_extent=args.back_extent,
        gravity=args.gravity,
        pitch=args.pitch,
        waypoints=waypoints,
        verts=verts,
        faces=faces,
        edge=edge,
        **logs,
    )
    cut = broken.numpy() > 0
    _, lab = graph.components(graph.edges[~cut])
    print(
        args.case,
        len(xyz),
        len(action),
        "breaks",
        cut.sum(),
        "components",
        sorted(np.bincount(lab), reverse=True)[:16],
        "min J",
        logs["min_j"].min(),
        "entries",
        logs["crossings"].sum(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, "middle", "serial"])
    parser.add_argument("--fruit", choices=PATCHES, default="cucumber")
    parser.add_argument(
        "--blade-friction",
        nargs=2,
        type=float,
        metavar=("STATIC", "SLIDING"),
        help="Static and sliding blade contact coefficients",
    )
    parser.add_argument(
        "--blade-damping-ratio",
        type=float,
        default=0.0,
        help="Additional normal damping at blade contact (0 disables it)",
    )
    parser.add_argument(
        "--material-profile", choices=MATERIAL_PROFILES, default=DEFAULT_PROFILE
    )
    parser.add_argument(
        "--depth-mm", type=float, help="Single-stroke command depth in millimetres"
    )
    parser.add_argument("--spacing", type=float, default=0.00062)
    parser.add_argument(
        "--dt",
        type=float,
        help="Requested physics step in seconds (v2 applies the CFL limit)",
    )
    parser.add_argument(
        "--base-depth",
        type=float,
        default=0.0115,
        help="Depth of the cropped base below the fixed sample origin, in metres",
    )
    parser.add_argument(
        "--back-extent",
        type=float,
        default=None,
        help="Axial extent on the blade-spine side of the active volume (metres)",
    )
    parser.add_argument("--speed", type=float, default=DEFAULT_FEED_M_S)
    parser.add_argument(
        "--private-grid", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--probe-ms",
        type=float,
        help="Replay only the initial time window, sampling the most compressed particle at each grid poll",
    )
    parser.add_argument("--pitch", type=float)
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--out", type=Path)
    settings = parser.parse_args()
    if settings.pitch is None:
        settings.pitch = 7.0 if settings.fruit == "cucumber" else 18.0
    if settings.back_extent is None:
        settings.back_extent = 0.020 if settings.fruit == "cucumber" else 0.028
    if not np.isfinite(
        [
            settings.spacing,
            settings.speed,
            settings.base_depth,
            settings.pitch,
            settings.gravity,
        ]
    ).all():
        parser.error("All trial parameters must be finite")
    if (
        min(settings.spacing, settings.speed, settings.base_depth) <= 0
        or (
            settings.dt is not None
            and (not np.isfinite(settings.dt) or settings.dt <= 0)
        )
        or settings.gravity < 0
    ):
        parser.error(
            "Spacing, time step, speed and crop depth must be positive; gravity must be nonnegative"
        )
    if settings.out is None:
        settings.out = ROOT / "outputs/peeling"
        if settings.material_profile == DEFAULT_PROFILE:
            settings.out = settings.out / DEFAULT_PROFILE / settings.fruit
        elif settings.fruit != "cucumber":
            settings.out /= settings.fruit
    if settings.fruit == "cucumber" and settings.base_depth > 0.012:
        parser.error(
            "Deeper samples intersect the seed chamber and require its material map"
        )
    simulate(settings)
