"""Bounded local pose corrections using only previous measured control intervals."""

import numpy as np


class Unjam:
    def __init__(self):
        self.suspect = 0
        self.elapsed = 0
        self.trials = 0
        self.direction = 0
        self.depth = 0.0
        self.angle = 0.0
        self.backoff = 0.0
        self.start_z = 0.0
        self.rebound = 0.0
        self.done_z = None
        self.failed = False

    def update(self, phase, z, lag, travel, usage, contacts, normal):
        dt = 0.002
        # A short positional lag at high torque is normal while the arm is advancing.
        suspect = phase == "peel" and contacts and usage >= 0.93 and lag > 0.002 and travel < 0.0004
        self.suspect = self.suspect + 1 if suspect else 0
        if self.done_z is not None and self.done_z - z > 0.004:
            self.trials = 0
            self.done_z = None
        if not self.elapsed and self.suspect >= 12 and self.trials < 2:
            self.trials += 1
            self.elapsed = 1
            self.start_z = z
            self.rebound = min(0.009, max(0.0015, lag + 0.001))
            self.direction = 1 if normal < 0 and self.trials == 1 else -1
        active = self.elapsed > 0 and phase == "peel"
        target_depth = target_angle = target_backoff = 0.0
        if active:
            if normal > 25:
                self.direction = -1
            target_depth = 0.0008 * self.direction
            target_angle = np.deg2rad(10 if self.direction == 1 else -5)
            # Unload the wrist first, then make forward progress at the adjusted angle.
            target_backoff = self.rebound if self.elapsed <= 80 else 0.0
            recovered = self.elapsed > 80 and self.start_z - z > 0.001 and usage < 0.92
            if recovered or self.elapsed >= 325:
                self.done_z = z
                self.failed = not recovered and self.trials >= 2
                self.elapsed = 0
                self.suspect = 0
            else:
                self.elapsed += 1
        elif phase != "peel":
            self.elapsed = 0
        self.depth += float(np.clip(target_depth - self.depth, -0.005 * dt, 0.005 * dt))
        self.angle += float(
            np.clip(target_angle - self.angle, -np.deg2rad(50) * dt, np.deg2rad(50) * dt)
        )
        rate = 0.050 if target_backoff > self.backoff else 0.022
        self.backoff += float(np.clip(target_backoff - self.backoff, -rate * dt, rate * dt))
