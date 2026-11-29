"""Gymnasium environment for a single knife stroke on a fixed fruit."""

from dataclasses import dataclass

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.spatial.transform import Rotation
from .fruit import (
    DEFAULT_CONTROL_HZ,
    DEFAULT_FEED_M_S,
    DEFAULT_PROFILE,
    PATCHES,
    stroke_depth,
)
from .physics import SingleStroke
from .metrics import terminal_reward


def control_end_ticks(stroke_ticks, dt, control_hz):
    """Clock policy commands in simulation time, rounding absolute deadlines to ticks."""
    if not np.isfinite(control_hz) or not 0 < control_hz <= 1.0 / dt:
        raise ValueError(
            "control_hz must be positive and at most the physics frequency"
        )
    count = int(np.floor(stroke_ticks * dt * control_hz))
    ends = np.rint(np.arange(1, count + 1) / (dt * control_hz)).astype(np.int64)
    if not len(ends) or ends[-1] < stroke_ticks:
        ends = np.append(ends, stroke_ticks)
    return ends


@dataclass(frozen=True)
class PeelingEnvCfg:
    fruit: str = "cucumber"
    force_feedback: bool = True
    randomize_start: bool = False
    # Physical units for a unit action. Total correction is bounded around the fixture path.
    height_step_mm: float = 0.15
    pitch_step_deg: float = 0.5
    material_profile: str = DEFAULT_PROFILE
    requested_step_s: float | None = None
    blade_friction: tuple[float, float] | None = None
    blade_damping_ratio: float = 0.0
    feed_m_s: float = DEFAULT_FEED_M_S
    control_hz: float = DEFAULT_CONTROL_HZ


class PeelingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: PeelingEnvCfg = PeelingEnvCfg()):
        super().__init__()
        if cfg.fruit not in PATCHES:
            raise ValueError(f"Unknown fruit {cfg.fruit!r}")
        if not np.isfinite(cfg.control_hz) or cfg.control_hz <= 0:
            raise ValueError("control_hz must be finite and positive")
        if (
            not np.isfinite([cfg.height_step_mm, cfg.pitch_step_deg]).all()
            or min(cfg.height_step_mm, cfg.pitch_step_deg) <= 0
        ):
            raise ValueError("Action increments must be finite and positive")
        self.cfg = cfg
        self.action_space = spaces.Box(-1, 1, (2,), dtype=np.float32)
        fields = {"knife": spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)}
        if cfg.force_feedback:
            fields["wrench"] = spaces.Box(-np.inf, np.inf, (4, 6), dtype=np.float32)
        self.observation_space = spaces.Dict(fields)
        self.stroke = None
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = dict(options or {})
        fruit = options.pop("fruit", self.cfg.fruit)
        if fruit not in PATCHES:
            raise ValueError(f"Unknown fruit {fruit!r}")
        randomized = options.pop("randomize_start", self.cfg.randomize_start)
        material_profile = options.pop("material_profile", self.cfg.material_profile)
        blade_friction = options.pop("blade_friction", self.cfg.blade_friction)
        blade_damping = options.pop("blade_damping_ratio", self.cfg.blade_damping_ratio)

        def initial(name, bound):
            if name in options:
                value = float(options.pop(name))
            else:
                value = self.np_random.uniform(-bound, bound) if randomized else 0.0
            if not np.isfinite(value) or abs(value) > bound:
                raise ValueError(f"{name} must be in [{-bound}, {bound}]")
            return value

        lane = initial("lane_mm", 0.6)
        height = initial("height_offset_mm", 0.4)
        tilt = initial("pitch_offset_deg", 2.0)
        if options:
            raise ValueError(f"Unknown reset options: {list(options)}")
        self.close()
        self.fruit = fruit
        self.stroke = SingleStroke(
            fruit,
            lane,
            stroke_depth(fruit, "shallow"),
            7.0 if fruit == "cucumber" else 18.0,
            material_profile,
            requested_step=self.cfg.requested_step_s,
            blade_friction=blade_friction,
            blade_damping_ratio=blade_damping,
            feed_m_s=self.cfg.feed_m_s,
        )
        self.offset = np.array([height, tilt])
        self.stroke.origin[1] += height * 0.001
        self.stroke.quat = (
            Rotation.from_quat(self.stroke.quat)
            * Rotation.from_rotvec([-np.deg2rad(tilt), 0.0, 0.0])
        ).as_quat()
        self.ends = control_end_ticks(
            self.stroke.phases[0], self.stroke.dt, self.cfg.control_hz
        )
        self.segment = 0
        self.episode_entries = self.episode_inside = 0
        self.episode_min_j = float("inf")
        self.peak_force = self.signed_work = self.dashpot_work = 0.0
        self.history = np.zeros((4, 6), dtype=np.float32)
        self.finished = False
        return self._observation(), dict(
            fruit=fruit,
            feed_m_s=self.stroke.feed_m_s,
            control_hz=self.cfg.control_hz,
            planned_actions=len(self.ends),
            lane_mm=lane,
            height_offset_mm=height,
            pitch_offset_deg=tilt,
            material_profile=material_profile,
            blade_friction=self.stroke.blade_friction,
            blade_damping_ratio=self.stroke.blade_damping_ratio,
            numerics=self.stroke.numerics,
        )

    def _observation(self):
        s = self.stroke
        x, y, z = s.origin
        h, ahead = s.height([[x, z], [x, z - 0.001]])
        spine = Rotation.from_quat(s.quat).apply([0.0, 0.0, 1.0])
        knife = [
            x * 1000,
            (y - h) * 1000,
            z * 1000,
            np.rad2deg(np.arcsin(np.clip(spine[1], -1, 1))),
            (ahead - h) / 0.001,
            min(s.tick, s.phases[0]) / s.phases[0],
            *self.offset,
        ]
        obs = {"knife": np.asarray(knife, dtype=np.float32)}
        if self.cfg.force_feedback:
            obs["wrench"] = self.history.copy()
        return obs

    def step(self, action):
        if self.finished:
            raise gym.error.ResetNeeded("Call reset before starting another stroke")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Expected two finite actions in [-1, 1]")
        s = self.stroke
        start = s.tick
        cut_end = int(self.ends[self.segment])
        last = self.segment + 1 == len(self.ends)
        end = s.phases[-1] if last else cut_end
        # A shortened final interval executes the corresponding part of the command.
        fraction = 1.0
        if last:
            fraction = min(1.0, cut_end * s.dt * self.cfg.control_hz - self.segment)
        target = np.clip(
            self.offset
            + fraction * action * [self.cfg.height_step_mm, self.cfg.pitch_step_deg],
            [-0.6, -3.0],
            [0.6, 3.0],
        )
        s.command(end, self.offset, target)
        s.advance(end)
        self.offset = target
        self.segment += 1
        info = s.measure(start, cut_end, end)
        info["fruit"] = self.fruit
        valid = info["numerical_valid"]
        wrench = info["stroke_wrench"]
        self.history[:-1] = self.history[1:]
        self.history[-1] = wrench if np.isfinite(wrench).all() else 0
        self.finished = last or not valid
        self.episode_entries += info["knife_entries"]
        self.episode_inside += info["inside_particle_steps"]
        self.episode_min_j = min(info["min_J"], self.episode_min_j)
        self.peak_force = max(info["peak_force_N"], self.peak_force)
        self.signed_work += info["signed_tool_work_J"]
        self.dashpot_work += info["blade_dashpot_predictor_work_J"]
        reward = 0.0
        if self.finished:
            info["diagnostics"] = dict(
                min_J=self.episode_min_j,
                knife_entries=self.episode_entries,
                inside_particle_steps=self.episode_inside,
                peak_force_N=self.peak_force,
                signed_tool_work_J=self.signed_work,
                blade_dashpot_predictor_work_J=self.dashpot_work,
            )
        if last and valid:
            scores = s.scores()
            info["scores"] = scores
            reward = terminal_reward(scores)
        return self._observation(), float(reward), last and valid, not valid, info

    def close(self):
        if self.stroke is not None:
            self.stroke.close()
            self.stroke = None
        self.finished = True
