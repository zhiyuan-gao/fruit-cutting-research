"""Run one Gymnasium peeling episode and optionally compare the archived physical trial."""

import argparse
import json
import os
from pathlib import Path

from episode_budget import MAX_WALL_SECONDS, clock, run_in_budget
from peeling_env.fruit import (
    DEFAULT_FEED_M_S,
    DEFAULT_PROFILE,
    MATERIAL_PROFILES,
    PATCHES,
)

LAUNCHED = float(os.environ.get("PEELING_LAUNCH_UPTIME_S", clock()))


class MotionRecorder:
    """Capture solved particle positions and the actual commanded knife pose for video."""

    def __init__(self, stroke):
        self.stroke = stroke
        self.frames = [0]
        self.positions = [stroke.model.p.x.numpy()]
        self.origins = [stroke.origin.copy()]
        self.rotations = [stroke.quat.copy()]
        stroke.record_frame = self.capture

    def capture(self, tick):
        s = self.stroke
        self.frames.append(tick)
        self.positions.append(s.model.p.x.numpy())
        self.origins.append(s.model.run.origins[tick : tick + 1].numpy()[0])
        self.rotations.append(s.model.run.rotations[tick : tick + 1].numpy()[0])

    def save(self, file, control_hz):
        import numpy as np

        s = self.stroke
        if self.frames[-1] != s.tick:
            self.capture(s.tick)
        file.parent.mkdir(parents=True, exist_ok=True)
        verts, faces, _ = s.tool_mesh
        np.savez(
            file,
            frames=self.frames,
            x=self.positions,
            origins=self.origins,
            rot=self.rotations,
            skin=s.skin,
            spacing=s.spacing,
            dt=s.dt,
            feed_m_s=s.feed_m_s,
            control_hz=control_hz,
            lane=s.lane,
            phases=s.phases,
            verts=verts,
            faces=faces,
            break_step=s.broken.numpy(),
            edges=s.graph.edges,
            material_profile=s.material_profile,
            blade_friction=s.blade_friction,
            blade_damping_ratio=s.blade_damping_ratio,
            material_json=json.dumps(s.material),
            numerics_json=json.dumps(s.numerics),
        )
        s.record_frame = None


def run(args):
    import gymnasium as gym
    import numpy as np
    from peeling_env.env import DEFAULT_CONTROL_HZ, PeelingEnvCfg
    from peeling_env.physics import LEGACY_BLADE_FRICTION

    profile = args.material_profile
    requested_dt = args.dt
    blade_friction = args.blade_friction
    damping = args.blade_damping_ratio
    feed = args.speed if args.speed is not None else DEFAULT_FEED_M_S
    control_hz = args.control_hz
    if args.reference:
        with np.load(args.reference) as ref:
            ref_profile = str(ref.get("material_profile", "asset-v1"))
            # Old trial archives store the feed under 'speed'.
            ref_feed = float(ref["feed_m_s"] if "feed_m_s" in ref else ref["speed"])
            if args.speed is not None and not np.isclose(args.speed, ref_feed):
                raise ValueError(
                    f"Reference feed is {ref_feed} m/s, requested {args.speed}"
                )
            feed = ref_feed
            if control_hz is None:
                # Legacy reference runs divided the entire forward stroke into 28.
                duration = int(ref["phases"][0]) * float(ref["dt"])
                control_hz = float(ref.get("control_hz", 28 / duration))
            if requested_dt is None:
                requested_dt = float(ref["dt"])
            if blade_friction is None:
                blade_friction = ref.get("blade_friction", LEGACY_BLADE_FRICTION)
            if damping is None:
                damping = float(ref.get("blade_damping_ratio", 0.0))
        if profile is not None and profile != ref_profile:
            raise ValueError(f"Reference uses {ref_profile}, requested {profile}")
        profile = ref_profile
    cfg = PeelingEnvCfg(
        fruit=args.fruit,
        feed_m_s=feed,
        control_hz=DEFAULT_CONTROL_HZ if control_hz is None else control_hz,
        force_feedback=not args.no_force,
        material_profile=profile or DEFAULT_PROFILE,
        requested_step_s=requested_dt,
        blade_friction=None if blade_friction is None else tuple(blade_friction),
        blade_damping_ratio=0.0 if damping is None else damping,
    )
    env = gym.make("FruitPeeling-v0", cfg=cfg)
    actions, wrenches, rewards = [], [], []
    stress_samples = []
    obs, reset = env.reset(
        seed=args.seed, options={"randomize_start": args.randomize_start}
    )
    recorder = MotionRecorder(env.unwrapped.stroke) if args.record_motion else None
    observations = {key: [value] for key, value in obs.items()}
    min_j, entries, inside, max_motion = 1.0, 0, 0, 0.0
    try:
        while True:
            action = np.zeros(2, dtype=np.float32)
            if args.policy == "recover":
                # Return toward the reference path from a perturbed start.
                action[:] = np.clip(
                    -obs["knife"][-2:] / [cfg.height_step_mm, cfg.pitch_step_deg], -1, 1
                )
            obs, reward, terminated, truncated, info = env.step(action)
            if "stress_exposure" in info:
                stress_samples.append(
                    dict(time_s=info["time_s"], tissues=info["stress_exposure"])
                )
            actions.append(action)
            if len(actions) % 4 == 0:
                print(
                    f"{args.fruit}: segment {len(actions)}/{reset['planned_actions']}, "
                    f"t={info['time_s']:.3f} s",
                    flush=True,
                )
            rewards.append(reward)
            for key, value in obs.items():
                observations[key].append(value)
            s = env.unwrapped.stroke
            wrenches.append(info["stroke_wrench"])
            min_j = min(min_j, info["min_J"])
            entries += info["knife_entries"]
            inside += info["inside_particle_steps"]
            max_motion = max(max_motion, info["max_displacement_mm"])
            if terminated or truncated:
                break
        result = dict(
            seed=args.seed,
            force_feedback=cfg.force_feedback,
            reset=reset,
            material=s.material,
            stress_samples=stress_samples,
            policy=args.policy,
            steps=len(actions),
            terminated=terminated,
            truncated=truncated,
            min_J=min_j,
            knife_entries=entries,
            inside_particle_steps=inside,
            max_displacement_mm=max_motion,
            reward=float(sum(rewards)),
            scores=info.get("scores"),
            elapsed_sim_s=info["time_s"],
            diagnostics=info["diagnostics"],
        )
        if args.reference:
            from report import labels
            from peeling_env.metrics import score_material

            if args.randomize_start or args.policy != "fixed":
                raise ValueError(
                    "The archive comparison requires the nominal fixed trajectory"
                )
            with np.load(args.reference) as ref:
                if (
                    not np.array_equal(ref["phases"], s.phases)
                    or not np.allclose(ref["x"][0], s.rest, rtol=0, atol=1e-8)
                    or not np.array_equal(ref["skin"], s.skin)
                ):
                    raise ValueError("Reference patch or motion schedule differs")
                ticks = np.r_[0, env.unwrapped.ends[: len(actions)]]

                def averages(key):
                    return np.array(
                        [
                            ref[key][a:b].sum(axis=0, dtype=float) / ((b - a) * s.dt)
                            for a, b in zip(ticks[:-1], ticks[1:])
                        ]
                    )

                def relative_error(actual, baseline):
                    return float(
                        np.linalg.norm(actual - baseline)
                        / max(np.linalg.norm(baseline), 1e-12)
                    )

                actual = np.array(wrenches)
                baseline_scores = score_material(
                    ref["x"][0], s.skin, labels(ref, ref["frames"][-1]), s.spacing
                )
                result["reference"] = dict(
                    path=str(args.reference),
                    scores=baseline_scores,
                    mean_segment_force_relative_l2=relative_error(
                        actual[:, :3], averages("force_impulse")
                    ),
                    mean_segment_torque_relative_l2=relative_error(
                        actual[:, 3:], averages("moment_impulse")
                    ),
                    min_J=float(ref["min_j"].min()),
                    cut_bonds=int(np.count_nonzero(ref["break_step"])),
                    current_cut_bonds=int(np.count_nonzero(s.broken.numpy())),
                )
        # Keep a failed trajectory inspectable even if a diagnostic was nonfinite.
        for section in (result, result["diagnostics"], result.get("reference", {})):
            for key, value in section.items():
                if isinstance(value, float) and not np.isfinite(value):
                    section[key] = None
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        np.savez_compressed(
            args.out / "trajectory.npz",
            **observations,
            material_profile=cfg.material_profile,
            feed_m_s=s.feed_m_s,
            control_hz=cfg.control_hz,
            stroke_end_ticks=env.unwrapped.ends[: len(actions)],
            blade_friction=s.blade_friction,
            blade_damping_ratio=s.blade_damping_ratio,
            dt=s.dt,
            actions=actions,
            rewards=rewards,
            measured_wrench=wrenches,
            terminated=terminated,
            truncated=truncated,
        )
        if recorder is not None:
            recorder.save(args.record_motion, cfg.control_hz)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wall-limit-s", type=float, default=MAX_WALL_SECONDS,
        help="End an unfinished collection without publishing it (maximum 600 real seconds).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        help="Requested physics step in seconds (v2 applies the CFL limit)",
    )
    parser.add_argument("--fruit", choices=PATCHES, default="cucumber")
    parser.add_argument(
        "--control-hz", type=float,
        help="Target pose command frequency in Hz (default 10, or from --reference)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        help="Axial feed in m/s (default 0.050, or from --reference)",
    )
    parser.add_argument(
        "--blade-friction",
        nargs=2,
        type=float,
        metavar=("STATIC", "SLIDING"),
        help="Static and sliding coefficients, default from the material or archive",
    )
    parser.add_argument(
        "--blade-damping-ratio",
        type=float,
        help="Additional normal damping at blade contact (0 disables it)",
    )
    parser.add_argument(
        "--material-profile",
        choices=MATERIAL_PROFILES,
        help=f"Defaults to {DEFAULT_PROFILE}, or the material used by --reference",
    )
    parser.add_argument("--policy", choices=["fixed", "recover"], default="fixed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize-start", action="store_true")
    parser.add_argument("--no-force", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--record-motion",
        type=Path,
        help="Save live material and knife frames as an NPZ",
    )
    parser.add_argument("--out", type=Path, required=True)
    result = run_in_budget(run, parser.parse_args(), LAUNCHED)
    print(json.dumps(result, indent=2), flush=True)
