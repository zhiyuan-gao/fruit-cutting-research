"""Smooth control-clock path progression with measured torque and tracking feedback."""

import numpy as np
from scipy.spatial.transform import Rotation


class Feed:
    def __init__(
        self,
        robot,
        phases,
        n,
        flat_relief_rad=0.0,
        balance_rake=False,
        tangent_exit=False,
        lift_start=None,
        withdrawal_rate_factor=1.0,
        online_unjam=False,
    ):
        self.q, self.x, self.r, self.phase = (
            robot.ref.copy(),
            robot.target.copy(),
            robot.rot.as_quat(),
            phases.copy(),
        )
        self.flat_relief_rad = flat_relief_rad
        self.balance_rake = balance_rake
        self.tangent_exit = tangent_exit
        self.lift_profile = (
            None if lift_start is None else self.x[lift_start:, 1] - self.x[lift_start, 1]
        )
        self.withdrawal_rate_factor = withdrawal_rate_factor
        self.lift_tick = 0
        self.exit_latched = False
        self.exit_y = self.exit_z = self.exit_pitch = self.exit_start_pitch = 0.0
        from unjam import Unjam

        self.unjam = Unjam() if online_unjam else None
        self.normal_load = 0.0
        self.rake_offset = 0.0
        self.flattening = False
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

    def target(self, i, robot, p0, wrench, travel=np.inf, contacts=0):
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
        advance = max(0.0, self.rate)
        if self.phase[min(len(self.q) - 1, int(np.ceil(self.progress + advance)))] == "exit":
            advance *= self.withdrawal_rate_factor
        if self.unjam is not None:
            current_phase = self.phase[int(np.ceil(self.progress))]
            self.unjam.update(
                current_phase, float(p0[2]), axial_lag, travel, usage, contacts, self.normal_load
            )
            if self.unjam.elapsed:
                advance *= 0.0 if self.unjam.elapsed <= 80 else 0.55
        self.progress = min(len(self.q) - 1, self.progress + advance)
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
        # Downward material reaction on the blade rises when the long flap is
        # lifted too steeply. Roll about the cutting edge to follow the tangent.
        if self.balance_rake:
            # A flap pressing down calls for a flatter blade. Positive reaction
            # from the body calls for lifting the spine off the flesh again.
            self.normal_load += (-np.expm1(-dt / 0.020)) * (wrench[1] - self.normal_load)
            if ph == "peel":
                rate_deg = 0.4 * (
                    max(-self.normal_load - 25.0, 0) - max(self.normal_load - 32.0, 0)
                )
                change = np.deg2rad(np.clip(rate_deg, -28, 28)) * dt
                self.rake_offset = float(
                    np.clip(self.rake_offset + change, 0, self.flat_relief_rad)
                )
        else:
            if ph == "peel" and wrench[1] < -28.0 and (usage > 0.82 or self.lag > 0.0015):
                self.flattening = True
            target_rake = self.flat_relief_rad if self.flattening and ph == "peel" else 0.0
            self.rake_offset += float(
                np.clip(target_rake - self.rake_offset, -np.deg2rad(28) * dt, np.deg2rad(28) * dt)
            )
        angle = self.rake_offset
        if self.unjam is not None:
            angle = np.clip(angle + self.unjam.angle, -np.deg2rad(5), self.flat_relief_rad)
            robot.target[i, 2] += self.unjam.backoff
        self.applied_rake = float(angle)
        if angle:
            robot.rot[i] = robot.rot[i] * Rotation.from_rotvec([angle, 0.0, 0.0])
        if self.tangent_exit and ph == "exit":
            # At the rounded cap the surface turns down while the flap lies on
            # the spine. Slide out on a rising line instead of following that
            # increasing curvature with the entire width of the blade.
            angles = robot.rot[i].as_euler("xyz")
            if not self.exit_latched:
                self.exit_latched = True
                self.exit_z = float(robot.target[i, 2])
                self.exit_y = float(robot.target[i, 1])
                self.exit_pitch = self.exit_start_pitch = float(angles[0])
            advance = max(0.0, self.exit_z - robot.target[i, 2])
            rise = 0.35 * advance * -np.expm1(-advance / 0.003)
            if self.lift_profile is not None:
                # The checked lift at the end of the plan has its own physical clock.
                # A wrist lag may slow axial travel but should not also arrest withdrawal.
                self.lift_tick = min(
                    self.lift_tick + self.withdrawal_rate_factor, len(self.lift_profile) - 1
                )
                k = int(self.lift_tick)
                w = self.lift_tick - k
                lift = (1 - w) * self.lift_profile[k] + w * self.lift_profile[
                    min(k + 1, len(self.lift_profile) - 1)
                ]
                rise = max(rise, lift)
            robot.target[i, 1] = max(robot.target[i, 1], self.exit_y + rise)
            turn = np.clip(
                0.4 * (max(-self.normal_load - 25.0, 0) - max(self.normal_load - 32.0, 0)), -28, 28
            )
            self.exit_pitch = float(
                np.clip(
                    self.exit_pitch + np.deg2rad(turn) * dt,
                    min(self.exit_start_pitch, 0.0),
                    max(self.exit_start_pitch, 0.0),
                )
            )
            angles[0] = self.exit_pitch
            robot.rot[i] = Rotation.from_euler("xyz", angles)
        robot.target[i, 2] += self.backoff
        return ph, usage

    def state(self):
        return {
            k: float(getattr(self, k))
            for k in (
                "progress",
                "rate",
                "relief",
                "backoff",
                "last_off",
                "lag",
                "over_limit",
                "rake_offset",
                "flattening",
                "normal_load",
                "exit_latched",
                "exit_z",
                "exit_y",
                "exit_pitch",
                "exit_start_pitch",
                "lift_tick",
            )
        }
