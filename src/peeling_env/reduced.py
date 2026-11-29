"""Reduced single-pass cucumber model in the longitudinal centre section (SI units)."""

from dataclasses import dataclass
import math

import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy.spatial import cKDTree

from .fruit import DEFAULT_PROFILE, peeling_material
from .ribbon import advance_strip


def resample(points, resolution):
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.linspace(0.0, distance[-1], math.ceil(distance[-1] / resolution) + 1)
    return s, np.column_stack([np.interp(s, distance, coord) for coord in points.T])


class Section:
    def __init__(self, mesh, cell_m=0.001):
        lines = mesh.section(plane_origin=[0, 0, 0], plane_normal=[1, 0, 0]).discrete
        ring = max(lines, key=lambda a: np.ptp(a[:, 2]))[:, [2, 1]]
        self.outline = ring
        lo, hi = sorted((np.argmin(ring[:-1, 0]), np.argmax(ring[:-1, 0])))
        arcs = [ring[lo : hi + 1], np.concatenate([ring[hi:-1], ring[: lo + 1]])]
        arc = min(arcs, key=lambda a: abs(a[np.argmin(abs(a[:, 0])), 1]))
        if arc[0, 0] < arc[-1, 0]:
            arc = arc[::-1]
        self.s, self.points = resample(arc, cell_m)
        self.ds = self.s[1]
        tangent = np.gradient(self.points, axis=0)
        self.tangent = tangent / np.linalg.norm(tangent, axis=1)[:, None]
        self.normal = np.column_stack([self.tangent[:, 1], -self.tangent[:, 0]])
        # Obtain a fine signed distance field from the actual central outline.
        self.dx = 0.0005
        self.origin = ring.min(axis=0) - 0.004
        size = (
            np.ceil((ring.max(axis=0) + 0.004 - self.origin) / self.dx).astype(int) + 1
        )
        coords = (
            np.moveaxis(np.indices(size), 0, -1).reshape(-1, 2) * self.dx + self.origin
        )
        _, boundary = resample(ring, 0.00012)
        distances, ids = cKDTree(boundary).query(coords)
        distances[PolygonPath(ring).contains_points(coords)] *= -1
        arc_distance, arc_id = cKDTree(self.points).query(boundary)
        arc_id[arc_distance > self.ds * 0.55] = -1
        self.sdf = np.stack([distances, arc_id[ids]], axis=1).reshape(*size, 2)
        self.floor = ring[:, 1].min() - 0.001

    def frame(self, s):
        i = min(int(s / self.ds), len(self.s) - 2)
        w = np.clip(s / self.ds - i, 0.0, 1.0)
        p = self.points[i] * (1 - w) + self.points[i + 1] * w
        t = self.tangent[i] * (1 - w) + self.tangent[i + 1] * w
        t /= np.linalg.norm(t)
        return p, t, np.array([t[1], -t[0]])


@dataclass(frozen=True)
class ReducedCfg:
    width: float = 0.006
    support_depth: float = 0.0115
    k_eff: float = 80.0
    face_length: float = 0.020
    dt: float = 0.001
    iterations: int = 4
    speed: float = 0.050
    control_period: float = 0.100


class ReducedPeel:
    """step takes an absolute edge-depth (m) and pitch (deg), interpolated over 100 ms."""

    def __init__(
        self, section, depth=0.0015, pitch=7.0, cfg=ReducedCfg(), s0=0.0, end=None
    ):
        self.section, self.cfg = section, cfg
        self.s, self.end = s0, section.s[-1] if end is None else end
        self.depth, self.pitch = depth, pitch
        mat = peeling_material("cucumber", DEFAULT_PROFILE)
        self.skin = mat["outer_layer_mm"] * 0.001
        self.E = np.array([mat[t]["E_MPa"] * 1e6 for t in ("Peel", "Pulp")])
        self.rho = np.array([mat[t]["density_kg_m3"] for t in ("Peel", "Pulp")])
        self.mu = np.array(mat["mechanical_tests"]["blade_friction"])
        self.foundation = 1 / (
            self.skin / self.E[0] + (cfg.support_depth - self.skin) / self.E[1]
        )
        self.critical = math.sqrt(2 * cfg.k_eff / self.foundation)
        capacity = 2 * len(section.s) + 8
        self.x = np.zeros((capacity, 2))
        self.rest = self.x.copy()
        self.v = self.x.copy()
        self.mass = np.zeros(capacity)
        self.thickness = np.zeros(capacity)
        self.edges = np.zeros(capacity, dtype=bool)
        self.length = np.zeros(capacity)
        self.stretch = np.zeros(capacity)
        self.bend = np.zeros(capacity)
        self.rigidity = np.zeros(capacity)
        self.angle = np.zeros(capacity)
        self.removed = np.zeros(len(section.s))
        self.n = 0
        self.pin = -1
        self.strips = []
        self.fracture_work = self.sliding_work = self.tool_work = 0.0
        self.max_strain = self.max_speed = 0.0
        self.time = 0.0
        self.strip_tool_work = 0.0
        self.worst = {}
        self.elastic_J = self.foundation_energy(depth, math.sin(math.radians(pitch)))
        self.initial_elastic_J = self.elastic_J
        self.tip, _, _, self.back, _ = self.frame_tool(s0, depth, pitch)

    def foundation_energy(self, depth, slope):
        """Potential of a compressed surface layer under the finite blade face."""

        def integral(q):
            return (max(0.0, q) ** 3 - max(0.0, q - self.critical) ** 3) / 6

        return (
            self.cfg.width
            * self.foundation
            / slope
            * (integral(depth) - integral(depth - self.cfg.face_length * slope))
        )

    def frame_tool(self, s, depth, pitch):
        p, t, n = self.section.frame(s)
        a = np.deg2rad(pitch)
        back = -t * np.cos(a) + n * np.sin(a)
        upper = t * np.sin(a) + n * np.cos(a)
        return p - depth * n, t, n, back, upper

    def release(self):
        if self.pin >= 0:
            self.strips[-1]["released"] = True
            self.pin = -1

    def add_cell(self, cell, h):
        """Each reference cell can be swept once per episode, in increasing arc length."""
        if h <= 0:
            self.release()
            return
        sec, cfg = self.section, self.cfg
        material_depth = np.array([min(h, self.skin), max(0.0, h - self.skin)])
        # Composite section properties about the stiffness-weighted neutral axis.
        centroid = np.cumsum(material_depth) - material_depth / 2
        axial = cfg.width * (self.E @ material_depth)
        neutral = (self.E * material_depth) @ centroid / (self.E @ material_depth)
        EI = cfg.width * (
            self.E
            @ (material_depth**3 / 12 + material_depth * (centroid - neutral) ** 2)
        )
        if self.pin < 0:
            self.strips.append(
                dict(
                    start_m=float(sec.s[cell]),
                    length_m=0.0,
                    skin_m3=0.0,
                    pulp_m3=0.0,
                    released=False,
                )
            )
            self.x[self.n] = sec.points[cell] - 0.5 * h * sec.normal[cell]
            self.rest[self.n] = self.x[self.n]
            self.thickness[self.n] = h
            self.n += 1
        i = self.n - 1
        self.x[i + 1] = sec.points[cell + 1] - 0.5 * h * sec.normal[cell + 1]
        self.rest[i + 1] = self.x[i + 1]
        self.thickness[i + 1] = h
        self.edges[i] = True
        edge = self.rest[i + 1] - self.rest[i]
        self.length[i] = np.linalg.norm(edge)
        self.stretch[i] = axial / self.length[i]
        self.rigidity[i] = EI
        if i > 0 and self.edges[i - 1]:
            prev = self.rest[i] - self.rest[i - 1]
            self.angle[i] = math.atan2(
                prev[0] * edge[1] - prev[1] * edge[0], prev @ edge
            )
            self.bend[i] = 2 / (
                self.length[i - 1] / self.rigidity[i - 1] + self.length[i] / EI
            )
        area = sec.ds * cfg.width
        half_mass = area * (self.rho @ material_depth) * 0.5
        self.mass[i : i + 2] += half_mass
        self.removed[cell : cell + 2] = np.maximum(self.removed[cell : cell + 2], h)
        self.pin = i + 1
        self.n += 1
        strip = self.strips[-1]
        strip["length_m"] += sec.ds
        strip["skin_m3"] += area * material_depth[0]
        strip["pulp_m3"] += area * material_depth[1]

    def step(
        self,
        target_depth,
        target_pitch,
        duration=None,
        exit_ramp=False,
        advance_to=None,
    ):
        if (
            not np.isfinite([target_depth, target_pitch]).all()
            or not 0 < target_pitch < 85
        ):
            raise ValueError(
                "Expected finite depth and forward cutting pitch in (0,85) degrees"
            )
        sec, cfg = self.section, self.cfg
        duration = cfg.control_period if duration is None else duration
        if advance_to is None:
            duration = min(duration, (self.end - self.s) / cfg.speed)
            advance_to = min(self.end, self.s + cfg.speed * duration)
        elif not self.s < advance_to <= self.end + 1.0e-10:
            raise ValueError("Requested arc position outside forward stroke")
        if duration <= 0:
            raise ValueError("Episode has ended")
        steps = math.ceil(duration / cfg.dt - 1e-9)
        dt = duration / steps
        summed = np.zeros(6)
        start = self.s
        initial_depth, initial_pitch = self.depth, self.pitch
        for tick in range(1, steps + 1):
            f = tick / steps
            depth = initial_depth + (target_depth - initial_depth) * f
            pitch = initial_pitch + (target_pitch - initial_pitch) * f
            s = start + (advance_to - start) * f
            if exit_ramp:
                # The scripted nominal knife lifts into air over its final 5 mm.
                depth -= (1 - np.clip((self.end - s) / 0.005, 0.0, 1.0)) * 0.006
            tip, t, n, back, upper = self.frame_tool(s, depth, pitch)
            vtool = (tip - self.tip) / dt
            penetration = max(depth, 0.0)
            h = max(0.0, penetration - self.critical)
            old_cell = int(np.floor(self.s / sec.ds + 1e-9))
            new_cell = int(np.floor(s / sec.ds + 1e-9))
            for cell in range(old_cell, min(new_cell, len(sec.s) - 1)):
                self.add_cell(cell, h)
            if h == 0 and self.pin >= 0:
                self.release()
            # Analytic pressure integral over the inclined lower face. Normal
            # compression saturates once the foundation can supply K_eff per area.
            slope = math.sin(math.radians(pitch))
            contact = min(cfg.face_length, penetration / slope)
            plateau = np.clip((penetration - self.critical) / slope, 0.0, contact)
            normal_force = (
                cfg.width
                * self.foundation
                * (
                    self.critical * plateau
                    + (contact - plateau)
                    * (penetration - 0.5 * slope * (contact + plateau))
                )
            )
            pressure_moment = (
                cfg.width
                * self.foundation
                * (
                    0.5 * self.critical * plateau**2
                    + 0.5 * penetration * (contact**2 - plateau**2)
                    - slope * (contact**3 - plateau**3) / 3
                )
            )
            slide = vtool @ back
            friction = -np.sign(slide) * self.mu[1] * normal_force
            self.sliding_work += abs(friction * slide) * dt
            spin = (
                math.atan2(
                    self.back[0] * back[1] - self.back[1] * back[0], self.back @ back
                )
                / dt
            )
            # The compressive load is normal to the fruit. Entering and leaving
            # a loaded inclined face must both contribute to reversible work.
            # Use a discrete gradient along the prescribed forward coordinate.
            potential = self.foundation_energy(depth, slope)
            moment = -math.cos(math.radians(pitch)) * pressure_moment * dt
            forward = float((tip - self.tip) @ t)
            if forward <= 1e-12:
                raise ValueError(
                    "Offset tool trajectory folds or stops on this surface"
                )
            cut_J = cfg.k_eff * cfg.width * (s - self.s) if h > 0 else 0.0
            tangential = (
                -potential
                + self.elastic_J
                - normal_force * ((tip - self.tip) @ n)
                + moment * spin
                - cut_J
            ) / forward
            impulse = (normal_force * n + tangential * t + friction * back) * dt
            self.fracture_work += cut_J
            self.elastic_J = potential
            if self.n:
                j, m, strain, worst = advance_strip(
                    self.x[: self.n],
                    self.v[: self.n],
                    self.mass[: self.n],
                    self.thickness,
                    self.edges,
                    self.length,
                    self.stretch,
                    self.bend,
                    self.angle,
                    self.pin,
                    dt,
                    tip,
                    back,
                    upper,
                    vtool,
                    spin,
                    self.mu,
                    cfg.face_length,
                    sec.sdf,
                    sec.origin,
                    sec.dx,
                    self.removed,
                    sec.floor,
                    cfg.iterations,
                    self.foundation * cfg.width * sec.ds,
                )
                self.strip_tool_work -= j @ vtool - m * spin
                impulse += j
                moment += m
                if strain > self.max_strain:
                    self.max_strain = strain
                    self.worst = dict(
                        s=float(s),
                        index=int(worst),
                        n=self.n,
                        pinned=self.pin,
                        xyz=self.x[worst : worst + 2].tolist(),
                        rest=self.rest[worst : worst + 2].tolist(),
                        tip=tip.tolist(),
                        back=back.tolist(),
                    )
            self.tool_work -= impulse @ vtool - moment * spin
            summed += np.array([0.0, impulse[1], impulse[0], moment, 0.0, 0.0])
            self.tip, self.s, self.back = tip, s, back
        self.time += duration
        self.depth, self.pitch = target_depth, target_pitch
        if self.n:
            self.max_speed = max(
                self.max_speed, np.linalg.norm(self.v[: self.n], axis=1).max()
            )
        if not np.isfinite(summed).all() or not np.isfinite(self.x[: self.n]).all():
            raise FloatingPointError("Non-finite reduced peel state")
        return summed / duration
