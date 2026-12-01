"""Smooth control-clock path progression with measured torque and tracking feedback."""

import numpy as np
from scipy.spatial.transform import Rotation


class Feed:
    def __init__(self, robot, phases, n):
        self.q, self.x, self.r, self.phase = (
            robot.ref.copy(),
            robot.target.copy(),
            robot.rot.as_quat(),
            phases.copy(),
        )
        self.progress = 0.0
        self.rate = 0.85
        self.over_limit = 0
        self.relief = 0.0
        self.backoff = 0.0
        self.last_off = 0.0
        self.lag = 0.0
        robot.ref = np.tile(self.q[0], (n + 1, 1))
        robot.target = np.tile(self.x[0], (n + 1, 1))
        robot.rot = Rotation.from_quat(np.tile(self.r[0], (n + 1, 1)))

    def target(self, i, robot, p0, wrench):
        dt = 0.002
        goal = robot.target[i - 1].copy()
        goal[1] -= self.last_off
        self.lag = float(np.linalg.norm(p0 - goal))
        usage = (
            float(np.max(np.abs(robot.sub_applied) / robot.limit))
            if hasattr(robot, "sub_applied")
            else 0.0
        )
        axial_lag = max(0.0, float(p0[2] - goal[2]))
        desired = np.clip((0.0065 - axial_lag) / 0.004, 0.35, 1.0)
        if usage > 0.95:
            desired = min(desired, 0.65)
        if self.lag > 0.010 or axial_lag > 0.0075:
            desired = 0.07
        self.over_limit = self.over_limit + 1 if self.lag > 0.010 else 0
        limit = dt / (0.014 if desired < self.rate else 0.075)
        self.rate += np.clip(desired - self.rate, -limit, limit)
        self.progress = min(len(self.q) - 1, self.progress + max(0.0, self.rate))
        j = int(self.progress)
        k = min(j + 1, len(self.q) - 1)
        w = self.progress - j
        robot.ref[i] = (1 - w) * self.q[j] + w * self.q[k]
        robot.target[i] = (1 - w) * self.x[j] + w * self.x[k]
        other = self.r[k] if self.r[j] @ self.r[k] > 0 else -self.r[k]
        robot.rot[i] = Rotation.from_quat((1 - w) * self.r[j] + w * other)
        ph = self.phase[int(np.ceil(self.progress))]
        if ph != "exit":
            if (usage > 0.91 or self.lag > 0.0013) and wrench[2] > 30.0:
                self.backoff = min(0.0045, self.backoff + 0.009 * dt)
            elif usage < 0.78 and wrench[2] < 30.0:
                self.backoff = max(0.0, self.backoff - 0.0035 * dt)
            if (usage > 0.93 or self.lag > 0.0017) and wrench[1] > -8.0:
                self.relief = min(0.00165, self.relief + 0.009 * dt)
            elif usage < 0.72 and self.lag < 0.001:
                self.relief = max(0.0, self.relief - 0.0018 * dt)
        else:
            self.relief = max(0.0, self.relief - 0.003 * dt)
            self.backoff = max(0.0, self.backoff - 0.012 * dt)
        robot.target[i, 2] += self.backoff
        return ph, usage

    def state(self):
        return {
            k: float(getattr(self, k))
            for k in ("progress", "rate", "relief", "backoff", "last_off", "lag", "over_limit")
        }
