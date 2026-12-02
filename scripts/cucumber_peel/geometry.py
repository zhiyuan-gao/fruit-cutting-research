"""First-stroke centreline, calibrated shape and reference lattice geometry."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from peeling_env.fruit import local_points, sample_dir, cucumber_tip_points
from peeling_env.contact_recovery import PeelContactRecovery
from peeling_env.franka_path import plan_stroke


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
    asset_path=None,
    half_width=None,
):
    """Rasterize the actual outer USD triangles by vertical ray, retaining the upper hit."""
    stage = Usd.Stage.Open(str(asset_path or sample_dir(fruit) / "fruit.usdz"))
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
    triangles = vertices[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    if half_width is None:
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
                raise ValueError(f"{fruit} surface patch overlaps bounds of {prim.GetPath()}")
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
        hit = np.where((s >= 0) & (t >= 0) & (s + t <= 1), a[1] + s * u[1] + t * v[1], -np.inf)
        y[i:j, k:last] = np.maximum(y[i:j, k:last], hit)
        low_y[i:j, k:last] = np.minimum(low_y[i:j, k:last], np.where(np.isfinite(hit), hit, np.inf))
    return x, z, y, low_y


def cucumber_bounds(asset):
    stage = Usd.Stage.Open(str(asset))
    mesh = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/Peel")
    p = mesh_points(mesh, UsdGeom.XformCache(), "cucumber")
    return np.array([p.min(0), p.max(0)])


def plan_from_geometry(asset, margin, work_depth):
    """Margin is axial distance from each physical tip to the edge centre's surface crossing."""
    bounds = cucumber_bounds(asset)
    x, z, upper, lower = surface(0.00062, None, front_extent=None, asset_path=asset)
    mid = np.argmin(abs(x))
    inside = np.isfinite(upper[mid]) & np.isfinite(lower[mid])
    ids = np.flatnonzero(inside)
    if len(ids) < 2 or (np.diff(ids) != 1).any():
        raise ValueError("Expected a single continuous cucumber centre section")
    section = np.column_stack([z[ids], upper[mid, ids], lower[mid, ids]])
    roof = PchipInterpolator(section[:, 0], section[:, 1], extrapolate=False)
    bottom = PchipInterpolator(section[:, 0], section[:, 2], extrapolate=False)
    clearance, withdrawal, half_tangent = 0.003, 0.012, 0.003
    entry_cross = bounds[1, 2] - margin
    exit_cross = bounds[0, 2] + margin
    u = brentq(lambda u: (3 - 2 * u) * u * u - work_depth / (work_depth + clearance), 0, 1)
    start = entry_cross + clearance
    leave = exit_cross + u * withdrawal
    end = leave - withdrawal
    if not section[0, 0] <= end - half_tangent < start + half_tangent <= section[-1, 0]:
        raise ValueError("Contact margin leaves too little surface for approach, exit and tangent")

    def pose(z, depth):
        slope = (roof(z + half_tangent) - roof(z - half_tangent)) / (2 * half_tangent)
        rotation = Rotation.from_rotvec([-(np.arctan(slope) + np.deg2rad(20)), 0, 0])
        return np.array([0.0, roof(z) - depth * np.hypot(1, slope), z]), rotation

    path = plan_stroke(pose, roof, start, end, leave, 0.0071, work_depth, clearance, 0.002, 0.050)
    contact = path.depth_m >= 0
    cz = path.xyz_m[contact, 2]
    if np.any(path.xyz_m[contact, 1] - PeelContactRecovery.limit_m <= bottom(cz)):
        raise ValueError("Planned cut or feedback correction reaches the underside of the cucumber")
    return path, section, bounds
