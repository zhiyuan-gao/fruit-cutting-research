"""Check Gymnasium's contract and an in-contact action against the nominal cucumber stroke."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
from peeling_env.env import DEFAULT_CONTROL_HZ, PeelingEnvCfg, control_end_ticks
from peeling_env.physics import LEGACY_BLADE_FRICTION


def check(trajectory):
    # The same 28 mm stroke at 50 and 25 mm/s shares every 100 ms deadline.
    ends = control_end_ticks(560_000, 1e-6, DEFAULT_CONTROL_HZ)
    slower = control_end_ticks(1_120_000, 1e-6, DEFAULT_CONTROL_HZ)
    np.testing.assert_array_equal(ends, [100_000, 200_000, 300_000, 400_000, 500_000, 560_000])
    np.testing.assert_array_equal(slower[:5], ends[:5])
    assert slower[-1] == 1_120_000 and len(slower) == 12
    np.testing.assert_array_equal(control_end_ticks(20, 0.03, 10), [3, 7, 10, 13, 17, 20])
    env = gym.make(
        "FruitPeeling-v0", cfg=PeelingEnvCfg(force_feedback=False, randomize_start=True)
    )
    try:
        check_env(env.unwrapped, skip_render_check=True)
        obs, start = env.reset(seed=51)
        repeat, repeat_start = env.reset(seed=51)
        assert start == repeat_start and set(obs) == {"knife"}
        np.testing.assert_array_equal(obs["knife"], repeat["knife"])
    finally:
        env.close()

    with np.load(trajectory) as data:
        dt = float(data["dt"]) if "dt" in data else None
        # Recordings predating feed metadata all used a 0.35 m/s stroke.
        feed = float(data.get("feed_m_s", 0.35))
        # Older trajectories used one action per millimetre of nominal feed.
        control_hz = float(data.get("control_hz", feed / 0.001))
    env = gym.make(
        "FruitPeeling-v0",
        cfg=PeelingEnvCfg(requested_step_s=dt, feed_m_s=feed, control_hz=control_hz),
    )
    try:
        # The recorded nominal stroke is in sustained contact at its midpoint.
        with np.load(trajectory) as data:
            env.reset(
                options={
                    "material_profile": str(data.get("material_profile", "asset-v1")),
                    "blade_friction": data.get("blade_friction", LEGACY_BLADE_FRICTION),
                    "blade_damping_ratio": float(data.get("blade_damping_ratio", 0.0)),
                }
            )
            assert not data["actions"].any()
            assert len(data["actions"]) == len(env.unwrapped.ends)
            n = len(data["actions"]) // 2
            nominal = data["wrench"][n + 1, -1]
            nominal_pose = data["knife"][n + 1]
        for _ in range(n):
            env.step([0.0, 0.0])
        obs, _, terminated, truncated, _ = env.step([1.0, 0.0])
        assert not (terminated or truncated) and env.observation_space.contains(obs)
        np.testing.assert_allclose(obs["knife"][1] - nominal_pose[1], 0.15, atol=1e-5)
        assert (
            np.linalg.norm(nominal[:3]) > 0
            and np.linalg.norm(obs["wrench"][-1, :3]) > 0
        )
        print(
            json.dumps(
                dict(
                    segment=n + 1,
                    lift_mm=float(obs["knife"][1] - nominal_pose[1]),
                    nominal_force_N=nominal[:3].tolist(),
                    lifted_force_N=obs["wrench"][-1, :3].tolist(),
                ),
                indent=2,
            )
        )

        # Inject an inversion in the trace to exercise the same failure gate as the solver.
        stroke = env.unwrapped.stroke
        stroke.model.log.min_j[stroke.tick : stroke.tick + 1].fill_(-1.0)
        _, reward, terminated, truncated, info = env.step([0.0, 0.0])
        assert truncated and not terminated and reward == 0 and "scores" not in info
        try:
            env.step([0.0, 0.0])
        except gym.error.ResetNeeded:
            pass
        else:
            raise AssertionError("A truncated episode accepted another action")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    check(parser.parse_args().trajectory)
