"""Warp CUDA kernels for the bond-stencil, direct-neighbor TLMPM/MUSL solver."""

import warp as wp

wp.set_module_options({"enable_backward": False, "fast_math": False})


@wp.struct
class Material:
    x: wp.array(dtype=wp.vec3)
    rest: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    F: wp.array(dtype=wp.mat33)
    stress: wp.array(dtype=wp.mat33)
    net: wp.array(dtype=wp.vec3)
    prop: wp.array(dtype=wp.vec3)
    side: wp.array(dtype=int)
    piece: wp.array(dtype=int)
    reference_index: wp.array2d(dtype=int)
    index: wp.array2d(dtype=int)
    split_near: wp.array(dtype=int)
    weight: wp.array2d(dtype=float)
    grad: wp.array2d(dtype=wp.vec3)
    tool_u: wp.array(dtype=wp.vec3)
    tool_n: wp.array(dtype=wp.vec3)
    work: wp.array(dtype=float)
    position_remainder: wp.array(dtype=wp.vec3)
    before: wp.array(dtype=wp.vec3)
    after: wp.array(dtype=wp.vec3)


@wp.struct
class Neighbors:
    dims: wp.vec3i
    head: wp.array(dtype=int)
    members: wp.array2d(dtype=int)
    bin_peak: wp.array(dtype=int)
    max_v: wp.array(dtype=float)
    max_count: wp.array(dtype=int)
    jpair: wp.array(dtype=wp.vec3)
    pcount: wp.array2d(dtype=int)
    partner: wp.array3d(dtype=int)
    pair_n: wp.array3d(dtype=wp.vec3)
    pair_u: wp.array3d(dtype=wp.vec3)


@wp.struct
class Grid:
    offset: wp.array(dtype=int)
    ids: wp.array(dtype=int)
    anchor: wp.array(dtype=int)
    bankmass: wp.array(dtype=float)
    mom: wp.array(dtype=wp.vec3)
    imp: wp.array(dtype=wp.vec3)
    gv: wp.array(dtype=wp.vec3)
    gd: wp.array(dtype=wp.vec3)


@wp.struct
class Tool:
    mesh: wp.uint64
    blade_faces: int
    bbox_lo: wp.vec3
    bbox_hi: wp.vec3
    blade: wp.array(dtype=wp.vec2)
    xmin: float
    pitch: float
    half_band: float
    wrist: wp.vec3
    pose: wp.array(dtype=wp.vec3)
    q: wp.array(dtype=wp.quat)
    omega: wp.array(dtype=wp.vec3)
    forward: wp.array(dtype=float)


@wp.struct
class Run:
    counter: wp.array(dtype=int)
    substeps: int
    dt: float
    pic: float
    radius: float
    volume: float
    keff: float
    exclusion: float
    friction: float
    static_pair: float
    static_tool: float
    gamma_k: float
    gamma_c: float
    normal_scale: float
    gravity: wp.vec3
    primary: wp.array(dtype=int)
    heights: wp.array2d(dtype=float)
    origin: wp.vec2
    support_pitch: float
    floor_y: float
    compensated: int


@wp.struct
class Trace:
    force: wp.array(dtype=wp.vec3)
    moment: wp.array(dtype=wp.vec3)
    minimum: wp.array(dtype=float)
    clamp: wp.array(dtype=wp.vec3)
    energy: wp.array(dtype=wp.vec2)
    parts: wp.array(dtype=wp.vec4)
    stick: wp.array2d(dtype=int)
    fr_energy: wp.array2d(dtype=float)
    pair_sum: wp.array(dtype=float)
    tool_work: wp.array(dtype=float)
    friction_loss: wp.array(dtype=float)
    inside: wp.array(dtype=int)
    crossings: wp.array(dtype=int)
    center_gap: wp.array(dtype=float)
    segment_gap: wp.array(dtype=float)
    housing_contacts: wp.array(dtype=int)
    housing_normal_impulse: wp.array(dtype=float)
    inversion_tick: wp.array(dtype=int)
    inversion_J: wp.array(dtype=float)
    inversion_x: wp.array(dtype=wp.vec3)
    inversion_tool_normal: wp.array(dtype=wp.vec3)
    inversion_piece: wp.array(dtype=int)
    trace_inversions: int


@wp.struct
class Bonds:
    edges: wp.array(dtype=wp.vec2i)
    broken: wp.array(dtype=int)
    engaged: wp.array(dtype=int)
    blade_cut_endpoint: wp.array(dtype=int)
    spread: int


@wp.func
def cell_coords(x: wp.vec3):
    return wp.vec3i(int(wp.floor(x[0])), int(wp.floor(x[1])), int(wp.floor(x[2])))


@wp.func
def bucket(cell: wp.vec3i, dims: wp.vec3i):
    # CUDA's remainder is signed. Wrap negative positions into periodic bins.
    a = (cell[0] % dims[0] + dims[0]) % dims[0]
    b = (cell[1] % dims[1] + dims[1]) % dims[1]
    c = (cell[2] % dims[2] + dims[2]) % dims[2]
    return (a * dims[1] + b) * dims[2] + c


@wp.kernel
def register(p: Material, h: Neighbors, r: Run):
    i = wp.tid()
    cell = cell_coords(p.x[i] / (2.1 * r.radius))
    idx = bucket(cell, h.dims)
    slot = wp.atomic_add(h.head, idx, 1)
    wp.atomic_max(h.bin_peak, 0, slot + 1)
    if slot < 128:
        h.members[idx, slot] = i
    h.jpair[i] = wp.vec3()
    wp.atomic_max(h.max_v, 0, wp.length(p.v[i]))


@wp.func
def separate(p: Material, i: int, k: int):
    if p.split_near[i] != 0 or p.split_near[k] != 0:
        a = int(0)
        b = int(0)
        while a < 27 and b < 27:
            n = p.reference_index[i, a]
            m = p.reference_index[k, b]
            if n == m and p.index[i, a] != p.index[k, b]:
                return True
            if n <= m:
                a += 1
            if m <= n:
                b += 1
    return False


@wp.func
def tangent(
    u: wp.vec3,
    old: wp.vec3,
    n: wp.vec3,
    rel: wp.vec3,
    jn: float,
    mass: float,
    static_mu: float,
    sliding_mu: float,
    r: Run,
):
    vt = rel - wp.dot(rel, n) * n
    axis = wp.cross(old, n)
    cosine = wp.dot(old, n)
    carried = wp.vec3()
    if cosine > -0.999999:
        carried = (
            u + wp.cross(axis, u) + wp.cross(axis, wp.cross(axis, u)) / (1.0 + cosine)
        )
        carried -= wp.dot(carried, n) * n
    spring = r.gamma_k * mass / r.dt
    drag = 2.0 * r.gamma_c * wp.sqrt(r.gamma_k) * mass
    jt = -spring * carried - drag * vt
    mode = int(0)
    if wp.length(jt) <= static_mu * jn:
        carried += r.dt * vt
    else:
        direction = wp.normalize(jt)
        if wp.length_sq(vt) > 0.0:
            direction = -wp.normalize(vt)
        jt = sliding_mu * jn * direction
        carried = -(jt + drag * vt) / spring
        mode = 1
    if static_mu == 0.0:
        jt = wp.vec3()
        carried = wp.vec3()
    return jt, carried, mode


@wp.func
def contact_pair(
    p: Material, h: Neighbors, r: Run, log: Trace, i: int, k: int, step: int, count: int
):
    delta = p.x[i] - p.x[k]
    n = wp.normalize(delta)
    rel = p.v[i] - p.v[k]
    overlap = 2.0 * r.radius - wp.length(delta) - r.dt * wp.min(0.0, wp.dot(rel, n))
    if overlap <= 0.0:
        return count
    if p.piece[i] == p.piece[k] and wp.length(p.rest[i] - p.rest[k]) <= r.exclusion:
        if not separate(p, i, k):
            return count
    if count < 32:
        old = step % 2
        new = 1 - old
        u = wp.vec3()
        prev = wp.vec3()
        if wp.length_sq(n) == 0.0:
            n = wp.normalize(p.rest[i] - p.rest[k])
        for j in range(h.pcount[old, i]):
            if h.partner[old, i, j] == k:
                u = h.pair_u[old, i, j]
                prev = h.pair_n[old, i, j]
                break
        m1 = p.prop[i][0]
        m2 = p.prop[k][0]
        mass = m1 * m2 / (m1 + m2)
        jn = r.normal_scale * mass * overlap / r.dt
        jt, carried, mode = tangent(u, prev, n, rel, jn, mass, r.static_pair, 0.20, r)
        h.partner[new, i, count] = k
        h.pair_u[new, i, count] = carried
        h.pair_n[new, i, count] = n
        wp.atomic_add(h.jpair, i, jn * n + jt)
        wp.atomic_sub(h.jpair, k, jn * n + jt)
        wp.atomic_add(log.pair_sum, step, jn)
        wp.atomic_add(log.stick, step, 2 + mode, 1)
        wp.atomic_add(log.fr_energy, step, 1, -wp.dot(jt, rel))
        wp.atomic_add(
            log.fr_energy,
            step,
            3,
            0.5 * r.gamma_k * mass * wp.length_sq(carried) / (r.dt * r.dt),
        )
    return count + 1


@wp.kernel
def contacts(p: Material, h: Neighbors, r: Run, log: Trace):
    i = wp.tid()
    step = r.counter[0]
    reach = 2.0 * r.radius + r.dt * (wp.length(p.v[i]) + h.max_v[0])
    width = 2.1 * r.radius
    lo = cell_coords((p.x[i] - wp.vec3(reach)) / width)
    hi = cell_coords((p.x[i] + wp.vec3(reach)) / width)
    count = int(0)
    for a in range(lo[0], wp.min(hi[0] + 1, lo[0] + h.dims[0])):
        for b in range(lo[1], wp.min(hi[1] + 1, lo[1] + h.dims[1])):
            for c in range(lo[2], wp.min(hi[2] + 1, lo[2] + h.dims[2])):
                idx = bucket(wp.vec3i(a, b, c), h.dims)
                for j in range(wp.min(h.head[idx], 128)):
                    k = h.members[idx, j]
                    if k > i:
                        count = contact_pair(p, h, r, log, i, k, step, count)
    h.pcount[1 - step % 2, i] = wp.min(count, 32)
    wp.atomic_max(h.max_count, 0, count)


@wp.func
def edge_at(tool: Tool, x: float):
    col = (x - tool.xmin) / tool.pitch
    i = wp.clamp(int(wp.floor(col)), 0, tool.blade.shape[0] - 2)
    return wp.lerp(tool.blade[i], tool.blade[i + 1], wp.clamp(col - float(i), 0.0, 1.0))


@wp.func
def surface(tool: Tool, local: wp.vec3, reach: float):
    nearest = wp.mesh_query_point_no_sign(tool.mesh, local, reach)
    sign = float(1.0)
    if nearest.result:
        if wp.min(wp.min(local - tool.bbox_lo), wp.min(tool.bbox_hi - local)) >= 0.0:
            votes = int(0)
            for axis in range(3):
                ray = wp.vec3()
                ray[axis] = 1.0
                hit = wp.mesh_query_ray(tool.mesh, local, ray, 1.0e20)
                if hit.result and hit.sign < 0.0:
                    votes += 1
            if votes >= 2:
                sign = -1.0
        near = wp.mesh_eval_position(tool.mesh, nearest.face, nearest.u, nearest.v)
        return nearest.face, near, sign
    return -1, wp.vec3(), sign


@wp.func
def support_height(r: Run, x: wp.vec3):
    i = int(wp.floor((x[0] - r.origin[0]) / r.support_pitch + 0.5))
    j = int(wp.floor((x[2] - r.origin[1]) / r.support_pitch + 0.5))
    height = r.floor_y
    if i >= 0 and i < r.heights.shape[0] and j >= 0 and j < r.heights.shape[1]:
        height = r.heights[i, j]
    return height + r.radius


@wp.func
def rotation(F: wp.mat33):
    u, sigma, v = wp.svd3(F)
    return u * wp.transpose(v)


@wp.kernel
def prepare(p: Material, h: Neighbors, tool: Tool, r: Run, log: Trace):
    i = wp.tid()
    step = r.counter[0]
    k = step % r.substeps
    q = tool.q[k]
    center = tool.pose[k]
    x = p.x[i]
    v = p.v[i]
    mass = p.prop[i][0]
    local = wp.quat_rotate_inv(q, x - center)
    axis = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
    vel = (tool.pose[k + 1] - center) / r.dt
    omega = tool.omega[k]
    reach = 3.0 * r.radius + r.dt * wp.length(v - vel - wp.cross(omega, x - center))
    face, surf, sign = surface(tool, local, reach)
    jtool = wp.vec3()
    active = bool(False)
    if face >= 0:
        delta = local - surf
        distance = wp.length(delta)
        normal = wp.normalize(delta) * sign
        if distance < 1e-9:
            normal = wp.mesh_eval_face_normal(tool.mesh, face)
        n = wp.quat_rotate(q, normal)
        arm = wp.quat_rotate(q, surf)
        kv = vel + wp.cross(omega, arm)
        rel = v - kv
        predicted = distance * sign - r.radius + r.dt * wp.min(0.0, wp.dot(rel, n))
        jn = r.normal_scale * mass * wp.max(-predicted, 0.0) / r.dt
        if jn > 0.0:
            active = True
            jt, u, mode = tangent(
                p.tool_u[i], p.tool_n[i], n, rel, jn, mass, r.static_tool, r.friction, r
            )
            p.tool_u[i] = u
            p.tool_n[i] = n
            wp.atomic_add(log.stick, step, mode, 1)
            wp.atomic_add(log.fr_energy, step, 0, -wp.dot(jt, rel))
            wp.atomic_add(
                log.fr_energy,
                step,
                2,
                0.5 * r.gamma_k * mass * wp.length_sq(u) / (r.dt * r.dt),
            )
            jtool = jn * n + jt
            e = edge_at(tool, local[0])
            front = e[1] - local[2]
            at_edge = (
                front >= 0.0
                and front < 2.0 * r.radius
                and wp.abs(local[1] - e[0]) < tool.half_band
                and face < tool.blade_faces
                and local[0] >= tool.xmin
                and local[0] <= tool.xmin + tool.pitch * float(tool.blade.shape[0] - 1)
            )
            if face >= tool.blade_faces:
                wp.atomic_add(log.housing_contacts, step // r.substeps, 1)
                wp.atomic_add(log.housing_normal_impulse, step // r.substeps, jn)
            raw = wp.dot(jtool, axis)
            speed = wp.dot(rel, axis)
            if tool.forward[k] < 0.0 and speed > 0.0 and at_edge:
                j = wp.max(0.0, -raw)
                allowed = wp.min(
                    j,
                    wp.max(0.0, r.keff * wp.pow(r.volume, 2.0 / 3.0) - p.work[i])
                    / speed,
                )
                jtool += (j - allowed) * axis
                p.work[i] += allowed * speed
            normal_force = -jn * wp.dot(n, axis)
            ef = wp.where(at_edge, normal_force, 0.0)
            wp.atomic_add(
                log.parts,
                step,
                wp.vec4(
                    ef, normal_force - ef, -wp.dot(jt, axis), raw - wp.dot(jtool, axis)
                ),
            )
            wp.atomic_sub(log.force, step, jtool)
            wp.atomic_add(
                log.moment, step, wp.cross(arm - wp.quat_rotate(q, tool.wrist), -jtool)
            )
            wp.atomic_add(log.tool_work, step, wp.dot(jtool, kv))
            wp.atomic_add(log.friction_loss, step, -wp.dot(jt, rel))
    if not active:
        p.tool_n[i] = wp.vec3()
        p.tool_u[i] = wp.vec3()
    net = jtool + h.jpair[i] + mass * r.dt * r.gravity
    if p.piece[i] != r.primary[0]:
        gap = x[1] - support_height(r, x)
        if gap + r.dt * v[1] <= 0.0:
            normal_impulse = mass * wp.max(
                0.0, -v[1] + wp.min(0.25, wp.max(-gap, 0.0) / r.dt)
            )
            vt = wp.vec3(v[0], 0.0, v[2])
            impulse = -wp.normalize(vt) * wp.min(
                mass * wp.length(vt), 0.30 * normal_impulse
            )
            impulse[1] = normal_impulse
            net += impulse
    p.net[i] = net
    F = p.F[i]
    ft = wp.transpose(F)
    cof = wp.matrix_from_cols(
        wp.cross(ft[1], ft[2]), wp.cross(ft[2], ft[0]), wp.cross(ft[0], ft[1])
    )
    p.stress[i] = (
        2.0 * p.prop[i][1] * (F - rotation(F))
        + p.prop[i][2] * (wp.determinant(F) - 1.0) * cof
    )


@wp.kernel
def scatter(p: Material, g: Grid, r: Run, momentum_only: int):
    lane = wp.tid()
    cell = lane // 32
    b = lane % 32
    if b >= 27:
        return
    prev = int(-1)
    mass = float(0.0)
    mom = wp.vec3()
    impulse = wp.vec3()
    for j in range(g.offset[cell], g.offset[cell + 1]):
        i = g.ids[j]
        node = 3 * p.index[i, b] + p.side[i]
        if node != prev and prev >= 0:
            wp.atomic_add(g.mom, prev, mom)
            mom = wp.vec3()
            if momentum_only == 0:
                wp.atomic_add(g.bankmass, prev, mass)
                wp.atomic_add(g.imp, prev, impulse)
                mass = 0.0
                impulse = wp.vec3()
        prev = node
        w = p.weight[i, b]
        wm = w * p.prop[i][0]
        mom += wm * p.v[i]
        if momentum_only == 0:
            mass += wm
            impulse += w * p.net[i] - r.dt * r.volume * (p.stress[i] * p.grad[i, b])
    if prev >= 0:
        wp.atomic_add(g.mom, prev, mom)
        if momentum_only == 0:
            wp.atomic_add(g.bankmass, prev, mass)
            wp.atomic_add(g.imp, prev, impulse)


@wp.func
def compatible(g: Grid, arr: wp.array(dtype=wp.vec3), start: int, c: int, total: float):
    value = arr[start + c]
    m = g.bankmass[start + c]
    for b in range(3):
        if b != c and (b == 0 or c == 0):
            value += (
                m * arr[start + b] - g.bankmass[start + b] * arr[start + c]
            ) / total
    return value


@wp.kernel
def update_grid(g: Grid, r: Run, log: Trace):
    node = wp.tid()
    start = node * 3
    total = g.bankmass[start] + g.bankmass[start + 1] + g.bankmass[start + 2]
    for c in range(3):
        i = start + c
        m = g.bankmass[i]
        if m > 0.0:
            mom = compatible(g, g.mom, start, c, total)
            imp = compatible(g, g.imp, start, c, total)
            v = (mom + imp) / m
            dv = imp / m
            if g.anchor[node] != 0:
                wp.atomic_sub(log.clamp, r.counter[0], m * v)
                dv -= v
                v = wp.vec3()
            g.gv[i] = v
            g.gd[i] = dv


@wp.kernel
def velocity(p: Material, g: Grid, r: Run):
    i = wp.tid()
    pic = wp.vec3()
    delta = wp.vec3()
    for b in range(wp.static(27)):
        node = 3 * p.index[i, b] + p.side[i]
        w = p.weight[i, b]
        pic += w * g.gv[node]
        delta += w * g.gd[node]
    p.v[i] = (1.0 - r.pic) * (p.v[i] + delta) + r.pic * pic


@wp.kernel
def remap(g: Grid):
    i = wp.tid()
    start = i // 3 * 3
    v = wp.vec3()
    if g.bankmass[i] > 0.0 and g.anchor[i // 3] == 0:
        total = g.bankmass[start] + g.bankmass[start + 1] + g.bankmass[start + 2]
        v = compatible(g, g.mom, start, i % 3, total) / g.bankmass[i]
    g.imp[i] = v


@wp.kernel
def gather(p: Material, g: Grid, tool: Tool, r: Run, log: Trace):
    i = wp.tid()
    step = r.counter[0]
    k = step % r.substeps
    vpic = wp.vec3()
    grad = wp.mat33()
    for b in range(27):
        node = 3 * p.index[i, b] + p.side[i]
        vpic += p.weight[i, b] * g.gv[node]
        grad += wp.outer(g.imp[node], p.grad[i, b])
    F = p.F[i] + r.dt * grad
    p.F[i] = F
    old = p.x[i]
    x = old + r.dt * vpic
    if p.piece[i] != r.primary[0]:
        remainder = wp.vec3()
        if r.compensated != 0:
            exact = (
                wp.vec3d(old)
                + wp.vec3d(p.position_remainder[i])
                + wp.vec3d(r.dt * vpic)
            )
            x = wp.vec3(exact)
            remainder = wp.vec3(exact - wp.vec3d(x))
        height = support_height(r, x)
        if x[1] < height:
            old_height = support_height(r, old)
            v = p.v[i]
            if height > old_height + r.radius and old[1] < height - r.radius:
                x[0] = old[0]
                x[2] = old[2]
                v[0] = 0.0
                v[2] = 0.0
                remainder[0] = 0.0
                remainder[2] = 0.0
                height = old_height
            if x[1] < height:
                x[1] = height
                v[1] = wp.max(v[1], 0.0)
                remainder[1] = 0.0
            p.v[i] = v
        if r.compensated != 0:
            p.position_remainder[i] = remainder
    p.x[i] = x
    a = wp.quat_rotate_inv(tool.q[k], old - tool.pose[k])
    bpos = wp.quat_rotate_inv(tool.q[k + 1], x - tool.pose[k + 1])
    p.before[i] = a
    p.after[i] = bpos
    dist = float(0.02)
    face, near, sign = surface(tool, bpos, 0.02)
    if face >= 0:
        dist = sign * wp.length(near - bpos)
        if sign < 0.0:
            wp.atomic_add(log.inside, step, 1)
    motion = bpos - a
    length = wp.length(motion)
    if length > 1e-10 and wp.abs(dist) <= length + 1e-7:
        hit = wp.mesh_query_ray(tool.mesh, a, motion / length, length)
        if hit.result and hit.sign > 0.0 and hit.t > 1e-9:
            wp.atomic_add(log.crossings, step, 1)
    wp.atomic_min(log.center_gap, step, dist)
    wp.atomic_min(log.segment_gap, step, dist - length)
    j = wp.determinant(F)
    wp.atomic_min(log.minimum, step, j)
    if log.trace_inversions != 0 and j <= 0.0 and log.inversion_tick[i] == 0:
        log.inversion_tick[i] = step + 1
        log.inversion_J[i] = j
        log.inversion_x[i] = x
        log.inversion_tool_normal[i] = p.tool_n[i]
        log.inversion_piece[i] = p.piece[i]
    strain = F - rotation(F)
    energy = r.volume * (
        p.prop[i][1] * wp.ddot(strain, strain)
        + 0.5 * p.prop[i][2] * (j - 1.0) * (j - 1.0)
    )
    wp.atomic_add(
        log.energy, step, wp.vec2(0.5 * p.prop[i][0] * wp.length_sq(p.v[i]), energy)
    )


@wp.func
def segment_hits(start: wp.vec3, end: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    direction = end - start
    u = b - a
    v = c - a
    h = wp.cross(direction, v)
    det = wp.dot(u, h)
    if wp.abs(det) < 1e-19:
        return False
    s = start - a
    bu = wp.dot(s, h) / det
    q = wp.cross(s, u)
    bv = wp.dot(direction, q) / det
    t = wp.dot(v, q) / det
    return (
        bu >= -1e-5
        and bv >= -1e-5
        and bu + bv <= 1.00001
        and t >= -1e-5
        and t <= 1.00001
    )


@wp.kernel
def cut(p: Material, bonds: Bonds, tool: Tool, r: Run):
    i = wp.tid()
    step = r.counter[0]
    if bonds.broken[i] != 0 or tool.forward[step % r.substeps] >= 0.0:
        return
    xy = bonds.edges[i]
    a = p.before[xy[0]]
    b = p.before[xy[1]]
    c = p.after[xy[0]]
    d = p.after[xy[1]]
    if (
        wp.min(wp.min(a[1], b[1]), wp.min(c[1], d[1])) > 0.0
        or wp.max(wp.max(a[1], b[1]), wp.max(c[1], d[1])) < 0.0
    ):
        return
    low = wp.min(wp.min(a[0], b[0]), wp.min(c[0], d[0]))
    high = wp.max(wp.max(a[0], b[0]), wp.max(c[0], d[0]))
    lo = wp.max(0, int(wp.floor((low - tool.xmin) / tool.pitch)) - 1)
    hi = wp.min(
        tool.blade.shape[0] - 2, int(wp.floor((high - tool.xmin) / tool.pitch)) + 1
    )
    for k in range(lo, hi + 1):
        x = tool.xmin + float(k) * tool.pitch
        start = wp.vec3(x, tool.blade[k][0], tool.blade[k][1])
        end = wp.vec3(x + tool.pitch, tool.blade[k + 1][0], tool.blade[k + 1][1])
        if segment_hits(start, end, a, b, c) or segment_hits(start, end, c, b, d):
            for col in range(
                wp.max(0, k - bonds.spread),
                wp.min(tool.blade.shape[0], k + bonds.spread + 1),
            ):
                wp.atomic_max(bonds.engaged, col, step + 1)
            wp.atomic_max(bonds.blade_cut_endpoint, xy[0], 1)
            wp.atomic_max(bonds.blade_cut_endpoint, xy[1], 1)
            bonds.broken[i] = step + 1
            break


@wp.kernel
def increment(r: Run):
    r.counter[0] += 1


@wp.kernel
def probe(log: Trace, start: int, output: wp.array2d(dtype=float)):
    k = wp.tid()
    i = start + k
    for axis in range(3):
        output[k, axis] = log.force[i][axis]
        output[k, axis + 3] = log.moment[i][axis]
    output[k, 6] = log.minimum[i]


@wp.kernel
def observe(
    p: Material,
    rest: wp.array(dtype=wp.vec3d),
    skin: wp.array(dtype=int),
    edge: wp.array(dtype=wp.vec3d),
    tip: wp.vec3d,
    inverse: wp.mat33d,
    radius: wp.float64,
    main: int,
    check_clear: int,
    out: wp.array(dtype=int),
):
    i = wp.tid()
    if p.piece[i] != main or wp.length_sq(p.tool_n[i]) == 0.0:
        return
    x = wp.vec3d(p.x[i])
    delta = x - tip
    local = inverse * delta
    if skin[i] == 0:
        if wp.length_sq(delta) <= radius * radius:
            wp.atomic_add(out, 0, 1)
        high = edge.shape[0] - 1
        if edge[0][0] <= local[0] and local[0] <= edge[high][0]:
            low = int(0)
            while high - low > 1:
                mid = (low + high) // 2
                if edge[mid][0] <= local[0]:
                    low = mid
                else:
                    high = mid
            a = edge[low]
            b = edge[high]
            e = a + ((local[0] - a[0]) / (b[0] - a[0])) * (b - a)
            dy = local[1] - e[1]
            dz = local[2] - e[2]
            if dy * dy + dz * dz < wp.float64(0.004) * wp.float64(0.004):
                wp.atomic_add(out, 1, 1)
    if check_clear != 0 and wp.length(x - rest[i]) < wp.float64(0.006):
        if (
            wp.abs(local[0]) < wp.float64(0.034)
            and wp.abs(local[1]) < wp.float64(0.005)
            and wp.abs(local[2]) < wp.float64(0.006)
        ):
            wp.atomic_add(out, 2, 1)
