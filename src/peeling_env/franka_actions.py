"""Measured-pose increments on a fixed fruit. Coordinates and lengths use the MPM frame."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation


class SurfaceDelta:
    """Interpolate one blade target from the pose measured at the policy boundary."""

    def __init__(self, grid):
        x, z, heights = grid
        slopes = np.stack(np.gradient(heights, x, z), axis=-1)
        self.slopes = RegularGridInterpolator((x, z), slopes)

    def axes(self, position):
        hx, hz = self.slopes(position[[0, 2]][None, :])[0]
        normal = np.array([-hx, 1.0, -hz])
        normal /= np.linalg.norm(normal)
        # Follow the longitudinal surface profile towards decreasing local Z.
        tangent = np.array([0.0, -hz, -1.0])
        tangent /= np.linalg.norm(tangent)
        return tangent, normal

    def begin(self, position, rotation, action):
        delta = np.asarray(action, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError(
                "Expected three finite increments: feed mm, press mm, pitch deg"
            )
        tangent, normal = self.axes(position)
        self.start = position.copy()
        self.rotation = rotation
        self.translation = 0.001 * (delta[0] * tangent - delta[1] * normal)
        self.rotvec = -np.deg2rad(delta[2]) * np.cross(tangent, normal)

    def target(self, fraction):
        return (
            self.start + fraction * self.translation,
            Rotation.from_rotvec(fraction * self.rotvec) * self.rotation,
        )
