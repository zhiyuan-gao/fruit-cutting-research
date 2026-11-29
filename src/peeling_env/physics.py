"""Shared Warp setup and material connectivity for the scripted and interactive cuts."""

from pathlib import Path
import sys

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom
from scipy.interpolate import RegularGridInterpolator, PchipInterpolator
from scipy.spatial.transform import Rotation
from .metrics import score_material
from .fruit import (
    DEFAULT_FEED_M_S,
    DEFAULT_PROFILE,
    local_points,
    cucumber_tip_points,
    sample_dir,
    peeling_material,
)
from .material_response import time_settings, stress_exposure

ROOT = Path(__file__).resolve().parents[2]
# The reference solver and its sibling kernels use the original flat imports.
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from reference_cut import ReferenceCut, knife_geometry  # noqa: E402
from peel_connectivity import swept_bonds  # noqa: E402
from pieces import SingleCutPieces  # noqa: E402
from blade_geometry import register  # noqa: E402


LEGACY_BLADE_FRICTION = (0.03, 0.03)


def check_blade_friction(values):
    coefficients = np.asarray(values, dtype=float)
    if coefficients.shape != (2,) or not np.isfinite(coefficients).all():
        raise ValueError(
            "Expected two finite blade friction coefficients (static, sliding)"
        )
    static, sliding = map(float, coefficients)
    if not 0 <= sliding <= static <= 1:
        raise ValueError("The contact solver requires 0 <= sliding <= static <= 1")
    return static, sliding


def resolve_blade_friction(material, override=None):
    values = material.get("mechanical_tests", {}).get(
        "blade_friction", LEGACY_BLADE_FRICTION
    )
    return check_blade_friction(values if override is None else override)


def mesh_points(mesh, transforms, fruit):
    transform = np.asarray(transforms.GetLocalToWorldTransform(mesh.GetPrim()))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    return local_points(points @ transform[:3, :3] + transform[3, :3], fruit)


def surface(
    pitch,
    back_extent,
    fruit="cucumber",
    base_depth=0.0115,
    *,
    front_extent=0.020,
    tip_section=False,
):
    """Rasterize the actual outer USD triangles by vertical ray, retaining the upper hit."""
    stage = Usd.Stage.Open(str(sample_dir(fruit) / "fruit.usdz"))
    transforms = UsdGeom.XformCache()
    mesh = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Peel")
    vertices = mesh_points(mesh, transforms, fruit)
    if tip_section:
        if fruit != "cucumber":
            raise ValueError("The tip section is registered on the cucumber")
        vertices = cucumber_tip_points(vertices)
    if back_extent is None:
        back_extent = max(0.0, vertices[:, 2].max()) + pitch
    if front_extent is None:
        front_extent = max(0.0, -vertices[:, 2].min()) + pitch
    triangles = vertices[
        np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    ]
    half_width = 0.021 if fruit == "cucumber" else 0.030
    if fruit != "cucumber":
        # A two-tissue patch is only meaningful away from the core, pit, seeds and stem.
        low = np.array([-half_width, -base_depth - pitch, -front_extent])
        high = np.array([half_width, 0.002 + pitch, back_extent])
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh) or prim.GetName() in ("Peel", "Pulp"):
                continue
            points = mesh_points(UsdGeom.Mesh(prim), transforms, fruit)
            if np.all(points.max(0) >= low) and np.all(points.min(0) <= high):
                raise ValueError(
                    f"{fruit} surface patch overlaps bounds of {prim.GetPath()}"
                )
    nx = int(half_width / pitch)
    x = np.arange(-nx, nx + 1) * pitch
    z = np.arange(-int(front_extent / pitch), int(back_extent / pitch) + 1) * pitch
    y = np.full((len(x), len(z)), -np.inf)
    low_y = np.full_like(y, np.inf)
    for a, b, c in triangles[
        (triangles[:, :, 0].min(1) < x[-1])
        & (triangles[:, :, 0].max(1) > x[0])
        & (triangles[:, :, 2].min(1) < z[-1])
        & (triangles[:, :, 2].max(1) > z[0])
    ]:
        bounds = np.array([a, b, c])
        i, j = (
            x.searchsorted(bounds[:, 0].min()),
            x.searchsorted(bounds[:, 0].max(), side="right"),
        )
        k, last = (
            z.searchsorted(bounds[:, 2].min()),
            z.searchsorted(bounds[:, 2].max(), side="right"),
        )
        if i == j or k == last:
            continue
        u, v = b - a, c - a
        det = u[0] * v[2] - u[2] * v[0]
        if abs(det) < 1e-14:
            continue
        xx, zz = x[i:j, None] - a[0], z[None, k:last] - a[2]
        s, t = (xx * v[2] - zz * v[0]) / det, (zz * u[0] - xx * u[2]) / det
        hit = np.where(
            (s >= 0) & (t >= 0) & (s + t <= 1), a[1] + s * u[1] + t * v[1], -np.inf
        )
        y[i:j, k:last] = np.maximum(y[i:j, k:last], hit)
        low_y[i:j, k:last] = np.minimum(
            low_y[i:j, k:last], np.where(np.isfinite(hit), hit, np.inf)
        )
    return x, z, y, low_y


def patch(
    spacing,
    base_depth,
    back_extent=0.020,
    fruit="cucumber",
    material=None,
    *,
    front_extent=0.020,
    tip_section=False,
):
    from scipy.ndimage import distance_transform_edt

    x, z, h, lower = surface(
        spacing,
        back_extent,
        fruit,
        base_depth,
        front_extent=front_extent,
        tip_section=tip_section,
    )
    valid = np.isfinite(h)
    if not valid.all():
        nearest = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        h = h[tuple(nearest)]
    top_layer = round(0.002 / spacing)
    if fruit == "cucumber" and (front_extent > 0.020 or tip_section):
        # A long patch follows the curved whole-fruit surface up to its highest column.
        top_layer = max(top_layer, int(np.ceil(h.max() / spacing)))
    y = (
        np.arange(-round(base_depth / spacing), top_layer + 1) * spacing
        + 0.173 * spacing
    )
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    gx, gz = np.gradient(h, spacing)
    # Local tangent distance to the upper surface. Valid in this shallow, low-curvature patch.
    depth = (h[:, None, :] - Y) / np.sqrt(1 + gx[:, None, :] ** 2 + gz[:, None, :] ** 2)
    keep = (depth >= 0) & valid[:, None, :] & (Y >= lower[:, None, :])
    xyz = np.column_stack([c[keep] for c in (X, Y, Z)])
    if material is None:
        material = peeling_material(fruit, DEFAULT_PROFILE)
    rind = material["outer_layer_mm"] * 0.001
    skin = depth[keep] <= rind
    mat = np.array(
        [
            [v["density_kg_m3"], 1e6 * v["E_MPa"], v["nu"]]
            for v in (material["Pulp"], material["Peel"])
        ]
    )
    return xyz, skin, depth[keep], mat[skin.astype(int)], (x, z, h)


def trajectory(
    grid,
    depth,
    dt,
    speed,
    pitch,
    lane=0.0,
    dwell_s=0.004,
    *,
    stroke_z=(0.014, -0.014),
    lift_m=0.013,
):
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Axial feed speed must be finite and positive")
    x, z, h = grid
    height = RegularGridInterpolator((x, z), h)
    marks = np.linspace(0.014, -0.014, 20)
    sample = height(np.column_stack([np.full(20, lane), marks]))
    slope = np.gradient(sample, marks)
    # Smooth entry and exit through the natural outer surface, inside the crop.
    u = np.linspace(0, 1, 20)
    ramp = np.clip(np.minimum(u, 1 - u) / 0.24, 0, 1)
    ramp = ramp**2 * (3 - 2 * ramp)
    tilt = np.arctan(slope) + np.deg2rad(
        pitch
    )  # raise blade spine behind the advancing edge
    top = sample + 0.003 * (1 - ramp) - depth * ramp
    start, finish = stroke_z
    if (
        not marks[-1] <= finish < start <= marks[0]
        or not np.isfinite(lift_m)
        or lift_m <= 0
    ):
        raise ValueError(
            "Expected a forward interval on the reference stroke and a positive lift"
        )
    travel = start - finish
    tour = int(np.ceil(travel / speed / dt))
    retract = int(np.ceil(lift_m / speed / dt))
    if not np.isfinite(dwell_s) or dwell_s < 0:
        raise ValueError("Post-withdrawal duration must be finite and nonnegative")
    dwell = max(64, int(dwell_s / dt))
    k = np.arange(tour + retract + dwell + 1)
    progress = np.minimum(k / tour, 1)
    fraction = (marks[0] - start) / 0.028 + (travel / 0.028) * progress
    lift = np.clip((k - tour) / retract, 0, 1)
    origins = np.c_[
        np.zeros(len(k)),
        PchipInterpolator(u, top)(fraction) + lift_m * lift,
        start - travel * progress,
    ]
    # Rotation around +X sends the local spine (+Z) toward +Y for negative pitch.
    rot = Rotation.from_rotvec(
        np.c_[-np.interp(fraction, u, tilt), np.zeros((len(k), 2))]
    )
    if lane:
        side_slope = np.gradient(h, x, axis=0)
        transverse = RegularGridInterpolator((x, z), side_slope)(
            np.c_[np.full(20, lane), marks]
        )
        roll = np.arctan(np.interp(fraction, u, transverse))
        rot = Rotation.from_rotvec(np.c_[np.zeros((len(k), 2)), roll]) * rot
        origins[:, 0] = lane
    dz = rot[:-1].inv().apply(np.diff(origins, axis=0) / dt)[:, 2]
    action = np.c_[
        origins[:-1, 2],
        np.where(k[:-1] < tour, np.minimum(dz, 0), 0),
        np.ones((len(dz), 1)),
        np.zeros((len(dz), 1)),
    ]
    return (
        origins,
        rot.as_quat(),
        action,
        (tour, tour + retract, len(action)),
        np.c_[marks, top, tilt],
    )


def make_cut(
    fruit,
    xyz,
    materials,
    surface_grid,
    spacing,
    dt,
    action,
    origins,
    rot,
    *,
    serial=False,
    private_grid=True,
    gravity=9.81,
    numerics,
    blade_friction=LEGACY_BLADE_FRICTION,
    blade_damping_ratio=0.0,
    bottom_gap_halfwidth_m=0.0,
    blade_station_m=None,
):
    static, sliding = check_blade_friction(blade_friction)
    dx = numerics["grid_m"]
    tool = knife_geometry(ROOT)
    if blade_station_m is not None:
        tool, _ = register(tool, blade_station_m)
    elif serial or fruit != "cucumber":
        tool, _ = register(tool, -0.060)
    verts, faces, edge = tool
    # Limit fracture detection to the straight sharp edge, excluding the handle transition.
    if blade_station_m is None and not serial and fruit == "cucumber":
        edge = edge[(abs(edge[:, 1]) < 1.0e-7) & (edge[:, 0] < 0.017)]
    graph = SingleCutPieces(xyz, spacing)
    model = ReferenceCut(
        (verts, faces, edge),
        xyz,
        spacing,
        dx,
        {"density_kg_m3": 1000, "E_MPa": 1, "nu": 0.3},
        action,
        dt,
        80.0,
        sliding,
        True,
        [0.0, 0.0, 0.04],
        1.0,
        blademaster=True,
        static_friction=static,
        blade_damping_ratio=blade_damping_ratio,
        normal_scale=numerics["normal_scale"],
        gamma_k=numerics["gamma_k"],
        particle_material=materials,
        motion=(origins, rot),
        two_strokes=serial,
        spare_nodes=len(xyz) // 2 if private_grid else 0,
        anchor_mask=lambda q: (
            (q[:, 1] <= xyz[:, 1].min() + dx * 0.5)
            & (np.abs(q[:, 0]) >= bottom_gap_halfwidth_m)
        )
        | (
            serial
            & (
                (np.abs(q[:, 0]) >= surface_grid[0][-1] - 0.5 * dx)
                | (
                    (q[:, 2] <= surface_grid[1][0] + 0.5 * dx)
                    | (q[:, 2] >= surface_grid[1][-1] - 0.5 * dx)
                )
            )
        ),
    )
    edges = wp.array(graph.edges.astype("i4"), dtype=wp.vec2i, device=model.device)
    broken = wp.zeros(len(graph.edges), dtype=int, device=model.device)
    model.run.gravity = wp.vec3(0.0, -gravity, 0.0)
    model.run.last_engaged = wp.zeros(len(edge), dtype=int, device=model.device)
    model.run.track_links = 1
    model.run.before = wp.empty(len(xyz), dtype=wp.vec3, device=model.device)
    model.run.after = wp.empty_like(model.run.before)
    model.link_pass = lambda: wp.launch(
        swept_bonds,
        len(edges),
        [
            edges,
            broken,
            model.run.before,
            model.run.after,
            model.tool.edge,
            model.tool.xmin,
            model.tool.edge_dx,
            model.run.last_engaged,
            int(np.ceil(2 * dx / model.tool.edge_dx)),
            model.run.step,
            model.run.action,
            model.p.active,
        ],
        device=model.device,
    )
    return model, graph, broken, (verts, faces, edge)


class PieceGrid:
    """Keep each detached component on private reference nodes."""

    def __init__(self, model, graph, broken, private_grid=True, serial=False):
        self.model, self.graph, self.broken = model, graph, broken
        self.raw_index = model.p.index.numpy()
        self.raw_anchor = model.g.anchor.numpy()
        # Split only grid support shared by pieces that have actually disconnected.
        self.original_nodes = int(self.raw_index.max()) + 1
        self.piece = np.zeros(len(graph.ids), dtype=np.int32)
        if private_grid:
            model.history.h.piece_contacts = 1
            model.history.h.piece = wp.array(self.piece, dtype=int, device=model.device)
            model.p.history = model.history.h
        if serial:
            model.history.h.prior_side = wp.zeros(
                len(graph.ids), dtype=int, device=model.device
            )
            model.p.history = model.history.h
        self.split_steps = []

    def refresh(self, end, intact=None):
        model, graph = self.model, self.graph
        if intact is None:
            intact = self.broken.numpy() == 0
        _, piece = graph.components(graph.edges[intact])
        if np.array_equal(self.piece, piece):
            return
        minor = piece != np.bincount(piece).argmax()
        grid = self.raw_index.copy()
        keys = piece[minor, None].astype(np.int64) * self.original_nodes + grid[minor]
        unique, inverse = np.unique(keys, return_inverse=True)
        if self.original_nodes + len(unique) > model.nodes:
            raise RuntimeError(
                "More private grid nodes required by measured components"
            )
        grid[minor] = self.original_nodes + inverse.reshape(grid[minor].shape)
        anchor = self.raw_anchor.copy()
        anchor[self.original_nodes : self.original_nodes + len(unique)] = (
            self.raw_anchor[unique % self.original_nodes]
        )
        model.g.anchor.assign(anchor)
        model.p.index.assign(grid)
        model.history.h.piece.assign(piece.astype(np.int32))
        self.piece = piece
        self.split_steps.append(end)


def sample_frames(phases):
    return np.unique(
        np.r_[
            0,
            np.linspace(0, phases[0], 58, dtype=int),
            np.linspace(phases[0], phases[1], 18, dtype=int),
            np.linspace(phases[1], phases[2], 10, dtype=int),
        ]
    )


class SingleStroke:
    """Advance one live Warp state between successive knife commands."""

    spacing = 0.00062

    def __init__(
        self,
        fruit,
        lane_mm,
        depth_m,
        pitch_deg,
        material_profile=DEFAULT_PROFILE,
        requested_step=None,
        blade_friction=None,
        blade_damping_ratio=0.0,
        dwell_s=0.004,
        feed_m_s=DEFAULT_FEED_M_S,
    ):
        wp.init()
        self.material_profile = material_profile
        self.material = peeling_material(fruit, material_profile)
        self.blade_friction = resolve_blade_friction(self.material, blade_friction)
        self.blade_damping_ratio = float(blade_damping_ratio)
        self.numerics = time_settings(self.material, self.spacing, requested_step)
        self.dt = self.numerics["dt_s"]
        self.rest, self.skin, _, materials, grid = patch(
            self.spacing,
            0.0115,
            0.020 if fruit == "cucumber" else 0.028,
            fruit,
            self.material,
        )
        self.stress_seen = np.zeros(len(self.rest), dtype=bool)
        self.lane = lane_mm * 0.001
        self.height = RegularGridInterpolator(grid[:2], grid[2])
        self.feed_m_s = feed_m_s
        self.origins, self.quats, actions, self.phases, _ = trajectory(
            grid, depth_m, self.dt, self.feed_m_s, pitch_deg, self.lane, dwell_s
        )
        self.model, self.graph, self.broken, self.tool_mesh = make_cut(
            fruit,
            self.rest,
            materials,
            grid,
            self.spacing,
            self.dt,
            actions,
            self.origins,
            self.quats,
            numerics=self.numerics,
            blade_friction=self.blade_friction,
            blade_damping_ratio=self.blade_damping_ratio,
        )
        self.pieces = PieceGrid(self.model, self.graph, self.broken)
        # Match historical topology update times, regardless of policy step boundaries.
        tour = self.phases[0]
        self.frame_ticks = sample_frames(self.phases)
        poll = self.numerics["topology_poll_ticks"]
        self.polls = np.union1d(np.arange(poll, tour + 1, poll), self.frame_ticks)
        self.polls = self.polls[(self.polls > 0) & (self.polls <= tour)]
        self.record_frame = None
        self.tick = 0
        self.origin = self.origins[0].copy()
        self.quat = self.quats[0].copy()
        with wp.ScopedCapture(device=self.model.device) as cap:
            for _ in range(8):
                self.model.substep()
        self.batch = cap.graph

    def command(self, end, previous, target):
        """Offsets from the nominal path: height in mm and pitch in degrees."""
        start = self.tick
        tour = self.phases[0]
        # Hold the final residual through programmed withdrawal and settling.
        u = np.minimum(np.arange(start, end + 1) - start, tour - start)
        u = u / (min(tour, end) - start)
        offsets = previous + u[:, None] * (target - previous)
        origins = self.origins[start : end + 1].copy()
        origins[:, 1] += offsets[:, 0] * 0.001
        base = Rotation.from_quat(self.quats[start : end + 1])
        rotvec = np.zeros_like(origins)
        rotvec[:, 0] = -np.deg2rad(offsets[:, 1])
        rot = base * Rotation.from_rotvec(rotvec)
        quats = rot.as_quat()
        if np.any(offsets):
            vel = rot[:-1].inv().apply(np.diff(origins, axis=0) / self.dt)
            action = np.zeros((end - start, 4))
            action[:, 0] = origins[:-1, 2]
            action[:, 1] = np.where(
                np.arange(start, end) < tour, np.minimum(vel[:, 2], 0), 0
            )
            action[:, 2] = 1
            omega = (rot[1:] * rot[:-1].inv()).as_rotvec() / self.dt
            r = self.model.run
            r.origins[start : end + 1].assign(origins)
            r.rotations[start : end + 1].assign(quats)
            r.omega[start:end].assign(omega)
            r.action[start:end].assign(action)
        # The current start pose is the previous segment endpoint. Future device slots
        # are still nominal until a command writes them.
        self.origin, self.quat = origins[-1].copy(), quats[-1].copy()

    def advance(self, end):
        scheduled = self.polls
        if self.record_frame is not None:
            scheduled = np.union1d(scheduled, self.frame_ticks)
        stops = np.union1d(
            scheduled[(scheduled > self.tick) & (scheduled <= end)], [end]
        )
        for stop in stops:
            while self.tick + 8 <= stop:
                wp.capture_launch(self.batch)
                self.tick += 8
            while self.tick < stop:
                self.model.substep()
                self.tick += 1
            if stop in self.polls and stop != 0:
                self.pieces.refresh(stop)
            if self.record_frame is not None and stop in self.frame_ticks:
                self.record_frame(int(stop))

    def measure(self, start, cut_end, end):
        """Average the actual impulses over each interval and check the integrated state."""
        log = self.model.log
        force = log.force_impulse[start:end].numpy()
        torque = log.moment_impulse[start:end].numpy()
        impulses = np.column_stack((force, torque))
        cut_count = cut_end - start
        wrench = impulses[:cut_count].mean(axis=0, dtype=float) / self.dt
        j = float(log.min_j[start:end].numpy().min())
        position = self.model.p.x.numpy()
        history = self.model.history.h
        overflow = bool(history.max_count.numpy()[0] > history.partner.shape[2])
        work = float(log.tool_work[start:end].numpy().sum(dtype=float))
        dashpot_work = float(log.blade_dashpot_work[start:end].numpy().sum(dtype=float))
        valid = bool(
            j > 0
            and np.isfinite(j)
            and np.isfinite(work)
            and np.isfinite(dashpot_work)
            and np.isfinite(impulses).all()
            and np.isfinite(position).all()
            and not overflow
        )
        values = dict(
            time_s=end * self.dt,
            stroke_time_s=cut_end * self.dt,
            min_J=j,
            stroke_wrench=wrench,
            numerical_valid=valid,
            contact_buffer_overflow=overflow,
            knife_entries=int(log.crossings[start:end].numpy().sum()),
            inside_particle_steps=int(log.inside[start:end].numpy().sum()),
            max_displacement_mm=float(
                1000 * np.linalg.norm(position - self.rest, axis=1).max()
            ),
            peak_force_N=float(np.linalg.norm(force, axis=1).max() / self.dt),
            signed_tool_work_J=work,
            blade_dashpot_predictor_work_J=dashpot_work,
        )
        tests = self.material.get("mechanical_tests", {})
        if tests.get("stress_references"):
            values["stress_exposure"] = stress_exposure(
                self.model.p.F.numpy(), self.skin, self.material, self.stress_seen
            )
        if cut_end < end:
            values["withdrawal_wrench"] = (
                impulses[cut_count:].mean(axis=0, dtype=float) / self.dt
            )
        return values

    def scores(self):
        _, labels = self.graph.components(self.graph.edges[self.broken.numpy() == 0])
        return score_material(self.rest, self.skin, labels, self.spacing, self.lane)

    def close(self):
        # The cut-bond launch hook captures the model. Release it on every reset.
        self.model.link_pass = None
        self.record_frame = None
