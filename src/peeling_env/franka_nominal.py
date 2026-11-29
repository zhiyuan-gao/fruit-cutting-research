"""Single unperturbed, longitudinal cucumber stroke in solver coordinates (metres)."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


class NominalStroke:
    start_z = 0.014
    end_z = -0.014
    speed = 0.050
    clearance = 0.003

    def __init__(self, grid, rind_m, flesh_m, pitch_deg, *, legacy_lookahead=False):
        x, z, heights = grid
        self.roof = PchipInterpolator(z, heights[np.argmin(abs(x))])
        self.slope = self.roof.derivative()
        self.depth = rind_m + flesh_m
        self.pitch_deg = pitch_deg
        self.legacy_lookahead = legacy_lookahead
        self.reach_m = 0.0007
        self.reach_rad = np.deg2rad(4.0)
        self.waypoint_index = 0
        self.geometric_target = None
        self.retract_windows = 0
        self.phase = "entry"
        self.last_surface_displacement = np.zeros(3)
        self.last_goal_z = self.start_z
        self.plateau_bounds = (self.start_z - 0.007, self.end_z + 0.007)
        first, last = self.plateau_bounds
        self.waypoints = np.r_[
            np.linspace(self.start_z, first, 5),
            np.linspace(first, last, 12)[1:],
            np.linspace(last, self.end_z, 5)[1:],
        ]

    def reference(self, z):
        ramp = np.clip(min(self.start_z - z, z - self.end_z) / 0.007, 0, 1)
        ramp = ramp**2 * (3 - 2 * ramp)
        slope = self.slope(z)
        height = self.roof(z) + np.sqrt(1 + slope**2) * (
            self.clearance * (1 - ramp) - self.depth * ramp
        )
        pitch = np.arctan(slope) + np.deg2rad(self.pitch_deg)
        return np.array([0.0, height, z]), Rotation.from_rotvec([-pitch, 0, 0])

    def align_lane(self, surface):
        # The policy commands fore/aft, normal displacement and pitch. Hold
        # the other coordinates against a fixed, known fixture plane.
        surface.translation[0] = -surface.start[0]
        end = surface.target(1.0)[1]
        pitch = np.arctan2(end.as_matrix()[2, 1], end.as_matrix()[1, 1])
        surface.rotvec = (
            Rotation.from_rotvec([pitch, 0, 0]) * surface.rotation.inv()
        ).as_rotvec()

    def action(
        self,
        surface,
        p,
        rot,
        rest,
        skin,
        positions,
        pieces,
        interval,
        *,
        hold_lane=False,
        finish=False,
    ):
        # Positions and piece labels are sampled before this 100 ms command.
        body_rind = (
            skin
            & (pieces == np.argmax(np.bincount(pieces)))
            & (abs(rest[:, 0]) < 0.0025)
        )

        def locate(z):
            point, attitude = self.reference(z)
            ahead = body_rind & (rest[:, 2] <= z - 0.001) & (rest[:, 2] >= z - 0.004)
            if not ahead.any():
                raise RuntimeError(
                    "Missing intact surface points ahead of nominal knife target"
                )
            displacement = np.median(positions[ahead] - rest[ahead], axis=0)
            return point + displacement, attitude, displacement

        if self.legacy_lookahead:
            material_z = p[2] - self.last_surface_displacement[2]
            lead = interval * self.speed
            if hold_lane and material_z > self.plateau_bounds[0]:
                lead *= 0.55
            z = np.clip(material_z - lead, self.end_z, self.start_z)
            withdraw = material_z < self.end_z + 0.001 or finish
            target, attitude, displacement = locate(z)
        else:
            # Keep the same material waypoint through controller lag. In
            # particular, looking ahead cannot skip the last flesh waypoint.
            z = self.waypoints[self.waypoint_index]
            target, attitude, displacement = locate(z)
            reached = (
                np.linalg.norm(p - target) <= self.reach_m
                and (attitude * rot.inv()).magnitude() <= self.reach_rad
            )
            withdraw = reached and self.waypoint_index == len(self.waypoints) - 1
            if reached and self.waypoint_index < len(self.waypoints) - 1:
                self.waypoint_index += 1
                z = self.waypoints[self.waypoint_index]
                target, attitude, displacement = locate(z)
        self.last_surface_displacement = displacement
        self.last_goal_z = z
        if self.retract_windows or withdraw:
            self.phase = "withdraw"
            self.retract_windows += 1
            target[1] += 0.012
        else:
            self.phase = (
                "entry"
                if z > self.plateau_bounds[0]
                else "exit"
                if z < self.plateau_bounds[1]
                else "peel"
            )
        self.geometric_target = target.copy()
        tangent, normal = surface.axes(p)
        delta = target - p
        pitch = -np.rad2deg(
            np.dot((attitude * rot.inv()).as_rotvec(), np.cross(tangent, normal))
        )
        return np.array(
            [
                np.clip(delta @ tangent * 1000, -5, 5),
                np.clip(-delta @ normal * 1000, -5, 5),
                np.clip(pitch, -4, 4),
            ]
        )
