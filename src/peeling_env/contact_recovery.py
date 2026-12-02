"""Depth corrections for the prescribed MPM cucumber stroke (MPM Y is up)."""

import numpy as np


class PeelContactRecovery:
    radius_m = 0.006
    speed_m_s = 0.015
    limit_m = 0.002
    confirm_samples = 2

    def __init__(self):
        self.offset = 0.0
        self.missing = self.touching = 0
        self.seeking = False
        self.events = []

    def contacting_points(self, tip, positions, reactions, skin, pieces):
        body = np.bincount(pieces).argmax()
        candidates = (~skin) & (pieces == body) & np.any(reactions != 0, axis=1)
        distances = np.linalg.norm(positions[candidates] - tip, axis=1)
        return int(np.count_nonzero(distances <= self.radius_m))

    def observe(self, t, count):
        if count:
            self.missing = 0
            self.touching += 1
            if self.seeking and self.touching >= self.confirm_samples:
                self.events[-1]["restored_s"] = t
                self.seeking = False
        else:
            self.touching = 0
            self.missing += 1
            if not self.seeking and self.missing >= self.confirm_samples:
                self.events.append(dict(detected_s=t, restored_s=None))
                self.seeking = True

    def command(self, phase, dt, exit_fraction):
        """Use only prior observations. Return vertical offset or a stop reason."""
        if phase == "peel" and self.seeking and self.missing:
            if self.offset >= self.limit_m:
                return self.offset, "contact_recovery_depth_limit"
            self.offset = min(self.limit_m, self.offset + self.speed_m_s * dt)
        if phase == "exit":
            if self.seeking:
                return self.offset, "unresolved_contact_at_exit"
            # Release the held offset smoothly and meet the original 3-D endpoint.
            u = exit_fraction
            return self.offset * (1.0 - u * u * (3.0 - 2.0 * u)), None
        return self.offset, None
