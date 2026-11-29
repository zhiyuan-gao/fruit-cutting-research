"""Run a budgeted feasibility trial of the longitudinal cucumber peeling model."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from episode_budget import clock, run_in_budget

STARTED = float(os.environ.get("PEELING_LAUNCH_UPTIME_S", clock()))


def run(args):
    import numpy as np
    from peeling_env.reduced import ReducedCfg, ReducedPeel, Section
    from whole_path import exterior

    cfg = ReducedCfg(dt=0.001 * args.step_ms)
    sec = Section(exterior("cucumber"))
    result = dict(
        model="planar-ribbon-v1",
        scenario=args.scenario,
        fruit="cucumber",
        path_m=sec.s[-1],
        feed_m_s=cfg.speed,
        control_hz=1 / cfg.control_period,
        physics_step_s=cfg.dt,
        width_m=cfg.width,
        k_eff_J_m2=cfg.k_eff,
    )
    if args.scenario == "screen":
        times = {}
        for name, warm_length in [("stable_cut", 0.030), ("long_strip", 0.320)]:
            sim = ReducedPeel(sec, cfg=cfg)
            cells = int(warm_length / sec.ds)
            for cell in range(cells):
                sim.add_cell(cell, sim.depth - sim.critical)
            sim.s = sec.s[cells]
            sim.tip, _, _, sim.back, _ = sim.frame_tool(sim.s, sim.depth, sim.pitch)
            sim.step(0.0015, 7.0)
            elapsed = []
            for _ in range(3):
                t0 = perf_counter()
                wrench = sim.step(0.0015, 7.0)
                elapsed.append(perf_counter() - t0)
            if not sim.strips or sim.pin < 0 or np.linalg.norm(wrench[:3]) <= 0:
                raise RuntimeError(
                    "Timing window did not exercise a loaded growing strip"
                )
            times[name] = dict(
                initial_strip_m=sec.s[cells],
                cycles_wall_s=elapsed,
                worst=sim.worst,
                final_nodes=sim.n,
                max_segment_strain=sim.max_strain,
            )
        result.update(
            timing=times,
            passed=all(max(t["cycles_wall_s"]) < 6 for t in times.values()),
        )
        np.savez(
            args.out / "trajectory.npz",
            **{k: v["cycles_wall_s"] for k, v in times.items()}
        )
    else:
        sim = ReducedPeel(sec, depth=0.001 * args.depth_mm, cfg=cfg)
        frames, links, lengths, commands, wrenches, tips, times, wall = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        progress, skin_volume, pulp_volume, cut_work, friction_work = [], [], [], [], []

        blade_back = []

        def snapshot():
            frames.append(sim.x.copy())
            links.append(sim.edges.copy())
            lengths.append(sim.n)
            tips.append(sim.tip.copy())
            blade_back.append(sim.back.copy())
            times.append(sim.time)
            progress.append(sim.s)
            skin_volume.append(sum(q["skin_m3"] for q in sim.strips if q["released"]))
            pulp_volume.append(sum(q["pulp_m3"] for q in sim.strips if q["released"]))
            cut_work.append(sim.fracture_work)
            friction_work.append(sim.sliding_work)

        snapshot()
        while sim.end - sim.s > 1e-10:
            depth = args.depth_mm * 0.001
            pitch = 7.0
            if args.scenario == "lift_deeper":
                if 0.115 <= sim.s < 0.155:
                    depth = -0.001
                elif sim.s >= 0.155:
                    depth, pitch = 0.0038, 12.0
            t0 = perf_counter()
            wrenches.append(sim.step(depth, pitch, exit_ramp=True))
            commands.append([depth, pitch])
            snapshot()
            wall.append(perf_counter() - t0)
        wrenches = np.array(wrenches)
        result.update(
            physical_s=sim.time,
            steps=len(commands),
            worst_strain_location=sim.worst,
            detachments=sum(q["released"] for q in sim.strips),
            strips=sim.strips,
            detached_skin_mm3=skin_volume[-1] * 1e9,
            detached_pulp_mm3=pulp_volume[-1] * 1e9,
            critical_depth_mm=sim.critical * 1000,
            fracture_J=sim.fracture_work,
            blade_sliding_J=sim.sliding_work,
            strip_tool_work_J=sim.strip_tool_work,
            tool_work_J=sim.tool_work,
            foundation_delta_J=sim.elastic_J - sim.initial_elastic_J,
            max_segment_strain=sim.max_strain,
            max_speed_at_control_end_m_s=sim.max_speed,
            max_control_s=max(wall),
            peak_control_mean_force_N=np.linalg.norm(wrenches[:, :3], axis=1).max(),
            peak_control_mean_moment_at_edge_Nm=np.linalg.norm(
                wrenches[:, 3:], axis=1
            ).max(),
        )
        np.savez_compressed(
            args.out / "trajectory.npz",
            time_s=times,
            path_s_m=progress,
            action_depth_m_pitch_deg=commands,
            mean_wrench_at_edge=wrenches,
            cycle_wall_s=wall,
            tip_zy_m=tips,
            strip_zy_m=np.array(frames)[:, : sim.n],
            links=np.array(links)[:, : sim.n],
            node_count=lengths,
            surface_zy_m=sec.points,
            body_outline_zy_m=sec.outline,
            blade_back_zy=blade_back,
            section_cut_thickness_m=sim.removed,
            detached_skin_m3=skin_volume,
            detached_pulp_m3=pulp_volume,
            fracture_J=cut_work,
            blade_sliding_J=friction_work,
        )
    (args.out / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scenario", choices=["screen", "nominal", "lift_deeper"], required=True
    )
    p.add_argument("--depth-mm", type=float, default=1.5)
    p.add_argument("--step-ms", type=float, choices=[1.0, 0.5, 0.25], default=1.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wall-limit-s", type=float, default=600)
    p.set_defaults(record_motion=None)
    result = run_in_budget(run, p.parse_args(), STARTED)
    print(json.dumps(result, indent=2))
