"""Finite-area contact between a deforming coupon top and a vertically translating knife."""

import numpy as np
import warp as wp

# Intersecting a triangle with four half-planes produces at most seven vertices.
Polygon = wp.types.matrix(shape=(7, 3), dtype=wp.float32)


@wp.func
def clip(poly: Polygon, count: int, signed: wp.vec3):
    result = Polygon()
    size = int(0)
    if count > 0:
        prev = poly[count - 1]
        a = wp.dot(prev, signed)
        for i in range(count):
            curr = poly[i]
            b = wp.dot(curr, signed)
            if (a < 0.0 and b > 0.0) or (a > 0.0 and b < 0.0):
                result[size] = wp.lerp(prev, curr, a / (a - b))
                size += 1
            if b >= 0.0:
                result[size] = curr
                size += 1
            prev = curr
            a = b
    return result, size


@wp.func
def cross_xy(a: wp.vec3, b: wp.vec3):
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def integrated_patch(
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    k0: wp.vec3,
    k1: wp.vec3,
    k2: wp.vec3,
    normal: wp.vec3,
):
    # Clip in barycentric coordinates of the material triangle. Projected knife
    # triangles have clockwise winding. The fourth plane is zero penetration.
    depth = wp.vec3(
        wp.dot(k0 - a, normal), wp.dot(k0 - b, normal), wp.dot(k0 - c, normal)
    )
    integral = wp.vec3()
    area = float(0.0)
    squared = float(0.0)
    max_gap = float(0.0)
    if wp.max(depth[0], wp.max(depth[1], depth[2])) > 0.0:
        poly = Polygon()
        poly[0] = wp.vec3(1.0, 0.0, 0.0)
        poly[1] = wp.vec3(0.0, 1.0, 0.0)
        poly[2] = wp.vec3(0.0, 0.0, 1.0)
        count = int(3)
        for side in range(3):
            u = k0
            v = k1
            if side == 1:
                u = k1
                v = k2
            elif side == 2:
                u = k2
                v = k0
            edge = u - v
            signed = wp.vec3(
                cross_xy(edge, a - u), cross_xy(edge, b - u), cross_xy(edge, c - u)
            )
            poly, count = clip(poly, count, signed)
        poly, count = clip(poly, count, depth)
        scale = 0.5 * cross_xy(b - a, c - a) / (-normal[2])
        s = poly[0]
        ds = wp.dot(s, depth)
        for j in range(1, count - 1):
            t = poly[j]
            u = poly[j + 1]
            patch = scale * wp.abs(cross_xy(t - s, u - s))
            dt = wp.dot(t, depth)
            du = wp.dot(u, depth)
            # Analytic integral of the linear pressure times each linear shape function.
            integral += (
                patch / 12.0 * ((ds + dt + du) * (s + t + u) + ds * s + dt * t + du * u)
            )
            squared += (
                patch
                / 6.0
                * (ds * ds + dt * dt + du * du + ds * dt + dt * du + du * ds)
            )
            area += patch
            max_gap = wp.max(max_gap, wp.max(ds, wp.max(dt, du)))
    return integral, area, squared, max_gap


@wp.struct
class Surface:
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    index: wp.array2d(dtype=int)
    weight: wp.array2d(dtype=float)
    triangles: wp.array(dtype=wp.vec3i)
    blade: wp.array(dtype=wp.vec3)
    normals: wp.array(dtype=wp.vec3)
    reaction: wp.array(dtype=wp.vec3)
    patch_weights: wp.array(dtype=wp.vec3)
    patch_shift: wp.array(dtype=float)
    patch_tangent: wp.array(dtype=wp.vec3)
    vertex_load: wp.array(dtype=float)
    vertex_scale: wp.array(dtype=float)
    grid_load: wp.array(dtype=float)
    grid_tangent: wp.array(dtype=wp.vec3)
    pair_x: wp.array(dtype=wp.vec3)
    pair_j: wp.array(dtype=wp.vec3)
    pressure: float
    xy_bound: float
    z_bound: float


@wp.struct
class SurfaceTrace:
    contact_area: wp.array(dtype=float)
    max_gap: wp.array(dtype=float)
    penalty_energy: wp.array(dtype=float)
    invalid: wp.array(dtype=int)
    folded: wp.array(dtype=int)
    moment_shift: wp.array(dtype=wp.vec3)
    friction_split_loss: wp.array(dtype=float)


@wp.kernel
def loads(
    s: Surface,
    trace: SurfaceTrace,
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
    dt: float,
    wrist: wp.vec3,
    moment: wp.array(dtype=wp.vec3),
    axial: wp.array(dtype=wp.vec4),
):
    tri = s.triangles[wp.tid()]
    step = step_ids[0]
    action = actions[step]
    shift = wp.vec3(0.0, 0.0, action[0])
    a = s.x[tri[0]] - shift
    b = s.x[tri[1]] - shift
    c = s.x[tri[2]] - shift
    if cross_xy(b - a, c - a) <= 0.0:
        wp.atomic_add(trace.invalid, step, 1)
        wp.atomic_add(trace.folded, step, 1)
        return
    low = wp.min(a, wp.min(b, c))
    high = wp.max(a, wp.max(b, c))
    if (
        low[0] < -s.xy_bound
        or high[0] > s.xy_bound
        or low[1] < -s.xy_bound
        or high[1] > s.xy_bound
        or high[2] > s.z_bound
    ):
        wp.atomic_add(trace.invalid, step, 1)
        return
    for k in range(s.normals.shape[0]):
        p = s.blade[3 * k]
        q = s.blade[3 * k + 1]
        r = s.blade[3 * k + 2]
        mins = wp.min(p, wp.min(q, r))
        maxs = wp.max(p, wp.max(q, r))
        if (
            mins[0] > high[0]
            or maxs[0] < low[0]
            or mins[1] > high[1]
            or maxs[1] < low[1]
            or mins[2] > high[2]
        ):
            continue
        n = s.normals[k]
        weights, area, squared, gap = integrated_patch(a, b, c, p, q, r, n)
        total = weights[0] + weights[1] + weights[2]
        if total > 0.0:
            j = s.pressure * dt * total
            reaction = -j * n
            center = (weights[0] * a + weights[1] * b + weights[2] * c) / total
            # XY projection maps the clipped patch onto the finite knife triangle.
            shift_z = wp.dot(p - center, n) / n[2]
            blade_center = center + wp.vec3(0.0, 0.0, shift_z)
            wp.atomic_add(moment, step, wp.cross(blade_center - wrist, reaction))
            wp.atomic_add(
                trace.moment_shift, step, wp.cross(wp.vec3(0.0, 0.0, shift_z), reaction)
            )
            pair = wp.tid() * s.normals.shape[0] + k
            s.pair_x[pair] = blade_center + shift
            s.pair_j[pair] = reaction
            s.patch_weights[pair] = weights * (s.pressure * dt)
            s.patch_shift[pair] = shift_z
            for i in range(3):
                value = s.pressure * dt * weights[i]
                wp.atomic_add(s.reaction, tri[i], -value * n)
                wp.atomic_add(s.vertex_load, tri[i], value)
            wp.atomic_add(trace.contact_area, step, area)
            wp.atomic_max(trace.max_gap, step, gap)
            wp.atomic_add(trace.penalty_energy, step, 0.5 * s.pressure * squared)
            wp.atomic_add(axial, step, wp.vec4(0.0, -j * n[2], 0.0, 0.0))


@wp.kernel
def deposit(
    s: Surface,
    grid_j: wp.array(dtype=wp.vec3),
    normal_pass: int,
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
    force: wp.array(dtype=wp.vec3),
    work: wp.array(dtype=float),
):
    i = wp.tid()
    step = step_ids[0]
    j = s.reaction[i]
    if s.vertex_load[i] > 0.0:
        for b in range(27):
            node = s.index[i, b]
            w = s.weight[i, b]
            wp.atomic_add(grid_j, 3 * node, -w * j)
            if normal_pass == 1:
                wp.atomic_add(s.grid_load, node, w * s.vertex_load[i])
        wp.atomic_add(force, step, j)
        wp.atomic_add(work, step, -j[2] * actions[step][1])


@wp.kernel
def free_velocity(
    s: Surface,
    vel: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    anchor: wp.array(dtype=int),
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
):
    i = wp.tid()
    s.reaction[i] = wp.vec3()
    if s.vertex_load[i] > 0.0:
        v = wp.vec3()
        scale = float(0.0)
        for b in range(27):
            node = s.index[i, b]
            w = s.weight[i, b]
            v += w * vel[3 * node]
            if (anchor[node] == 0 or actions[step_ids[0]][2] <= 0.0) and mass[
                3 * node
            ] > 0.0:
                scale += w * s.grid_load[node] / mass[3 * node]
        s.v[i] = v
        s.vertex_scale[i] = scale


@wp.kernel
def friction_patches(
    s: Surface,
    trace: SurfaceTrace,
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
    mu: float,
    wrist: wp.vec3,
    moment: wp.array(dtype=wp.vec3),
    axial: wp.array(dtype=wp.vec4),
    loss: wp.array(dtype=float),
):
    pair = wp.tid()
    w = s.patch_weights[pair]
    jn = w[0] + w[1] + w[2]
    if jn > 0.0:
        step = step_ids[0]
        a = actions[step]
        tri = s.triangles[pair // s.normals.shape[0]]
        n = s.normals[pair % s.normals.shape[0]]
        v = wp.vec3()
        scale = float(0.0)
        for i in range(3):
            v += w[i] * s.v[tri[i]] / jn
            scale += w[i] * s.vertex_scale[tri[i]] / jn
        rel = v - wp.vec3(0.0, 0.0, a[1])
        slip = rel - wp.dot(rel, n) * n
        # Split each free node's mass among patches in proportion to their
        # normal impulse there. This bound accounts for simultaneous contacts.
        factor = mu
        if scale > 0:
            factor = wp.min(mu, wp.length(slip) / scale)
        direction = -factor * wp.normalize(slip)
        jt = jn * direction
        s.patch_tangent[pair] = jt
        for i in range(3):
            wp.atomic_add(s.reaction, tri[i], -w[i] * direction)
        s.pair_j[pair] -= jt
        wp.atomic_add(
            moment,
            step,
            wp.cross(s.pair_x[pair] - wp.vec3(0.0, 0.0, a[0]) - wrist, -jt),
        )
        wp.atomic_add(
            trace.moment_shift,
            step,
            wp.cross(wp.vec3(0.0, 0.0, s.patch_shift[pair]), -jt),
        )
        wp.atomic_add(axial, step, wp.vec4(0.0, 0.0, -jt[2], 0.0))
        wp.atomic_add(loss, step, -wp.dot(jt, rel))


@wp.kernel
def apply_tangent(
    s: Surface,
    vel: wp.array(dtype=wp.vec3),
    delta: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    anchor: wp.array(dtype=int),
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
    clamp: wp.array(dtype=wp.vec3),
    loss: wp.array(dtype=float),
):
    node = wp.tid()
    idx = 3 * node
    j = s.grid_tangent[idx]
    if mass[idx] > 0 and wp.length_sq(j) > 0:
        if anchor[node] != 0 and actions[step_ids[0]][2] > 0.0:
            wp.atomic_add(clamp, step_ids[0], -j)
        else:
            dv = j / mass[idx]
            vel[idx] += dv
            delta[idx] += dv
            # Exact quadratic kinetic-energy term for the combined grid impulse.
            wp.atomic_add(loss, step_ids[0], -0.5 * wp.dot(j, dv))


@wp.kernel
def advect(s: Surface, grid_v: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    v = wp.vec3()
    for b in range(27):
        v += s.weight[i, b] * grid_v[3 * s.index[i, b]]
    s.x[i] += dt * v
    s.v[i] = v


@wp.kernel
def accepted_slip(
    s: Surface,
    step_ids: wp.array(dtype=int),
    actions: wp.array(dtype=wp.vec4),
    loss: wp.array(dtype=float),
):
    pair = wp.tid()
    w = s.patch_weights[pair]
    jn = w[0] + w[1] + w[2]
    if jn > 0.0:
        ids = s.triangles[pair // s.normals.shape[0]]
        material_v = (w[0] * s.v[ids[0]] + w[1] * s.v[ids[1]] + w[2] * s.v[ids[2]]) / jn
        step = step_ids[0]
        wp.atomic_add(
            loss,
            step,
            -wp.dot(
                s.patch_tangent[pair], material_v - wp.vec3(0.0, 0.0, actions[step][1])
            ),
        )


def coupon_top(pitch, seed):
    nx, ny = np.rint(np.array([0.006, 0.012]) / pitch).astype(int)
    x, y = np.meshgrid(
        np.linspace(-0.003, 0.003, nx + 1),
        np.linspace(-0.006, 0.006, ny + 1),
        indexing="ij",
    )
    xy = np.stack([x, y], axis=-1)
    if seed is not None:
        rng = np.random.default_rng(seed)
        xy[1:-1, 1:-1] += rng.uniform(-0.24, 0.24, (nx - 1, ny - 1, 2)) * pitch
    xyz = np.column_stack([xy.reshape(-1, 2), np.full(x.size, 0.006)])
    ids = np.arange(x.size).reshape(x.shape)
    a, b, c, e = (ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:])
    tris = np.concatenate(
        [
            np.stack([a, b, c], axis=-1).reshape(-1, 3),
            np.stack([a, c, e], axis=-1).reshape(-1, 3),
        ]
    )
    return xyz, tris


class SurfaceContact:
    def __init__(
        self, points, faces, indices, weights, mesh, stiffness, steps, nodes, device
    ):
        self.device = device
        s = self.s = Surface()
        vertices, triangles, _ = mesh
        blade = vertices[triangles]
        normals = np.cross(blade[:, 1] - blade[:, 0], blade[:, 2] - blade[:, 0])
        norm = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(norm[:, None], 1e-32)
        s.xy_bound, s.z_bound = 0.008, 0.004
        low, high = blade.min(1), blade.max(1)
        keep = (
            (normals[:, 2] < -1e-6)
            & (low[:, 2] <= s.z_bound)
            & (low[:, :2] <= s.xy_bound).all(1)
            & (high[:, :2] >= -s.xy_bound).all(1)
        )

        def arr(data, dtype):
            return wp.array(np.ascontiguousarray(data), dtype=dtype, device=device)

        s.x, s.v = (
            arr(points, wp.vec3),
            wp.zeros(len(points), dtype=wp.vec3, device=device),
        )
        s.index, s.weight = arr(indices, int), arr(weights, float)
        s.triangles = arr(faces, wp.vec3i)
        s.blade, s.normals = (
            arr(blade[keep].reshape(-1, 3), wp.vec3),
            arr(normals[keep], wp.vec3),
        )
        s.pressure = stiffness
        s.reaction = wp.zeros_like(s.x)
        count = len(faces) * len(s.normals)
        s.pair_x = wp.zeros(count, dtype=wp.vec3, device=device)
        s.pair_j = wp.zeros_like(s.pair_x)
        s.patch_weights = wp.zeros_like(s.pair_x)
        s.patch_tangent = wp.zeros_like(s.pair_x)
        s.patch_shift = wp.zeros(count, dtype=float, device=device)
        s.vertex_load = wp.zeros(len(points), dtype=float, device=device)
        s.vertex_scale = wp.zeros_like(s.vertex_load)
        s.grid_load = wp.zeros(nodes, dtype=float, device=device)
        s.grid_tangent = wp.zeros(3 * nodes, dtype=wp.vec3, device=device)
        self.last_surface, self.last_reaction = s.pair_x, s.pair_j
        self.trace = SurfaceTrace()
        for name, dtype in self.trace._cls.__annotations__.items():
            setattr(self.trace, name, wp.zeros(steps, dtype=dtype.dtype, device=device))

    def apply(self, g, t, r, log):
        s = self.s
        for buf in (s.vertex_load, s.reaction, s.patch_weights, s.pair_j, s.grid_load):
            buf.zero_()
        wp.launch(
            loads,
            len(s.triangles),
            [
                s,
                self.trace,
                r.step,
                r.action,
                r.dt,
                t.wrist,
                log.moment_impulse,
                log.axial_parts,
            ],
            device=self.device,
        )
        wp.launch(
            deposit,
            len(s.x),
            [s, g.impulse, 1, r.step, r.action, log.force_impulse, log.tool_work],
            device=self.device,
        )

    def friction(self, g, t, r, log):
        s = self.s
        s.grid_tangent.zero_()
        wp.launch(
            free_velocity,
            len(s.x),
            [s, g.vel, g.mass, g.anchor, r.step, r.action],
            device=self.device,
        )
        wp.launch(
            friction_patches,
            len(s.patch_weights),
            [
                s,
                self.trace,
                r.step,
                r.action,
                t.friction,
                t.wrist,
                log.moment_impulse,
                log.axial_parts,
                self.trace.friction_split_loss,
            ],
            device=self.device,
        )
        wp.launch(
            deposit,
            len(s.x),
            [s, s.grid_tangent, 0, r.step, r.action, log.force_impulse, log.tool_work],
            device=self.device,
        )
        wp.launch(
            apply_tangent,
            len(s.grid_load),
            [
                s,
                g.vel,
                g.delta,
                g.mass,
                g.anchor,
                r.step,
                r.action,
                log.clamp_impulse,
                self.trace.friction_split_loss,
            ],
            device=self.device,
        )

    def move(self, g, r, t, log):
        wp.launch(advect, len(self.s.x), [self.s, g.vel, r.dt], device=self.device)
        if t.friction > 0:
            wp.launch(
                accepted_slip,
                len(self.s.patch_weights),
                [self.s, r.step, r.action, log.friction_loss],
                device=self.device,
            )
