import numpy as np
from peeling_env.contact_recovery import PeelContactRecovery


class BoundedRecovery(PeelContactRecovery):
    def __init__(self):
        super().__init__()
        self.limited = []

    def command(self, phase, dt, exit_fraction):
        depth, reason = super().command(phase, dt, exit_fraction)
        self.limited.append(reason)
        if reason == "contact_recovery_depth_limit":
            # At maximum correction the edge can regain contact by advancing along the fruit.
            return self.limit_m, None
        if reason == "unresolved_contact_at_exit":
            # Finish the same smooth withdrawal, retaining the unmet event in the record.
            u = np.clip(exit_fraction, 0.0, 1.0)
            return self.offset * (1 - u * u * (3 - 2 * u)), None
        return depth, reason
