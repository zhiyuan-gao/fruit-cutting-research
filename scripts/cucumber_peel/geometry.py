"""Contact and planned crossing distances in the longitudinal fruit frame."""
import numpy as np

def blade_contact_span_mm(controls):
    """Axial distance from the first observed edge/pulp contact to the furthest contact."""
    if "active_edge_pulp_contacts" not in controls:
        return None
    z = controls["executed_trace"][controls["active_edge_pulp_contacts"] > 0, 3]
    return 1000 * float(z[0] - z.min()) if len(z) else None


def planned_crossings(case):
    """Nominal skin entry and exit z coordinates in the longitudinal solver frame."""
    with np.load(case / "plan.npz") as plan:
        z, depth = plan["xyz_m"][:, 2], plan["depth_m"]
        inside = depth > 0
        crossings = []
        for i in np.flatnonzero(inside[1:] != inside[:-1]):
            fraction = -depth[i] / (depth[i + 1] - depth[i])
            crossings.append(z[i] + fraction * (z[i + 1] - z[i]))
        if len(crossings) < 2:
            raise ValueError("The nominal peel has no measurable entry-to-exit surface span")
        return max(crossings), min(crossings)


def planned_cut_span_mm(case):
    entry, exit_z = planned_crossings(case)
    return 1000 * (entry - exit_z)
