"""Single cut on a fixed material reference grid. Positions, forces and moments use SI."""

from pathlib import Path

import numpy as np
import trimesh
import warp as wp

from blade_geometry import mesh_lower_edge
from reference_friction import (
    ContactHistory,
    FrictionState,
    material_pairs,
    speed_bound,
    tool_tangent,
)
from reference_sweep import ReferenceSweep
from surface_contact import SurfaceContact, coupon_top


@wp.struct
class Particles:
    active: wp.array(dtype=int)  # Optional moving-region mask; empty uses every point.
    history: FrictionState
    last_surface: wp.array(dtype=wp.vec3)
    last_reaction: wp.array(dtype=wp.vec3)
    rest: wp.array(dtype=wp.vec3)
    x: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    F: wp.array(dtype=wp.mat33)
    side: wp.array(dtype=int)
    work: wp.array(dtype=float)
    cut_strip: wp.array(dtype=wp.vec2)
    loaded: wp.array(dtype=int)
    index: wp.array2d(dtype=int)
    weight: wp.array2d(dtype=float)
    gradient: wp.array2d(dtype=wp.vec3)
    layered: int
    properties: wp.array(dtype=wp.vec3)  # mass, shear modulus, first Lame parameter
    volume: float
    mass: float
    mu: float
    lam: float
    radius: float


@wp.struct
class Grid:
    fields: int
    mass: wp.array(dtype=float)
    momentum: wp.array(dtype=wp.vec3)
    impulse: wp.array(dtype=wp.vec3)
    vel: wp.array(dtype=wp.vec3)
    delta: wp.array(dtype=wp.vec3)
    anchor: wp.array(dtype=int)


@wp.struct
class Tool:
    mesh: wp.uint64
    edge: wp.array(dtype=wp.vec2)
    xmin: float
    edge_dx: float
    half_band: float
    wrist: wp.vec3
    friction: float
    keff: float


@wp.struct
class Protocol:
    # Start-of-substep tip height, vertical velocity, anchor enable, unilateral Y acceleration.
    action: wp.array(dtype=wp.vec4)
    last_engaged: wp.array(dtype=int)
    track_links: int
    before: wp.array(dtype=wp.vec3)
    after: wp.array(dtype=wp.vec3)
    moving: int
    origins: wp.array(dtype=wp.vec3)
    rotations: wp.array(dtype=wp.quat)
    omega: wp.array(dtype=wp.vec3)
    step: wp.array(dtype=int)
    cut: int
    gate: int
    musl: int
    material_contact: int
    swept_gate: int
    deepest_tip: wp.array(dtype=float)
    dt: float
    # PIC fraction. The final sec^-1-controlled blend is supplied by the caller.
    pic: float
    gravity: wp.vec3
    normal_scale: float
    blade_dashpot_gain: float  # c*dt/m at the knife contact
    audit_press: int
    audit_knife_normal_scale: float
    press_region: wp.array(dtype=wp.vec4)
    press_terms: wp.array(dtype=wp.vec4)
    press_rest_zone: wp.array(dtype=wp.vec3)
    audit_entry_z: float
    audit_ramp_end_z: float


@wp.struct
class Trace:
    # Axial knife reaction impulse: front normal, other normal, friction, gate correction.
    axial_parts: wp.array(dtype=wp.vec4)
    force_impulse: wp.array(dtype=wp.vec3)
    moment_impulse: wp.array(dtype=wp.vec3)
    tool_work: wp.array(dtype=float)
    friction_loss: wp.array(dtype=float)
    blade_dashpot_work: wp.array(dtype=float)
    clamp_impulse: wp.array(dtype=wp.vec3)
    load_impulse: wp.array(dtype=wp.vec3)
    crossings: wp.array(dtype=int)
    inside: wp.array(dtype=int)
    min_center_gap: wp.array(dtype=float)
    min_segment_bound: wp.array(dtype=float)
    pair_impulse: wp.array(dtype=float)
    energy: wp.array(dtype=wp.vec2)
    min_j: wp.array(dtype=float)


@wp.func
def identity():
    return wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@wp.func
def rotation(f: wp.mat33):
    u, s, v = wp.svd3(f)
    return u * wp.transpose(v)


@wp.func
def pose_center(r: Protocol, end: int):
    k = r.step[0]
    if r.moving:
        return r.origins[k + end]
    a = r.action[k]
    return wp.vec3(0.0, 0.0, a[0] + float(end) * r.dt * a[1])


@wp.func
def pose_rotation(r: Protocol, end: int):
    if r.moving:
        return r.rotations[r.step[0] + end]
    return wp.quat_identity()


@wp.func
def rigid_velocity(r: Protocol, arm: wp.vec3):
    k = r.step[0]
    if r.moving:
        return (r.origins[k + 1] - r.origins[k]) / r.dt + wp.cross(r.omega[k], arm)
    return wp.vec3(0.0, 0.0, r.action[k][1])


@wp.func
def properties(p: Particles, i: int):
    if p.layered:
        return p.properties[i]
    return wp.vec3(p.mass, p.mu, p.lam)


@wp.func
def edge_at(t: Tool, x: float):
    column = (x - t.xmin) / t.edge_dx
    i = wp.clamp(int(wp.floor(column)), 0, t.edge.shape[0] - 2)
    return wp.lerp(t.edge[i], t.edge[i + 1], wp.clamp(column - float(i), 0.0, 1.0))


@wp.kernel
def clear_grid(g: Grid):
    i = wp.tid()
    g.mass[i] = 0.0
    g.momentum[i] = wp.vec3()
    g.impulse[i] = wp.vec3()


@wp.func
def friction_impulse(
    relative: wp.vec3, normal: wp.vec3, normal_j: float, mass: float, mu: float
):
    tangent = relative - wp.dot(relative, normal) * normal
    return -wp.min(mu * normal_j, mass * wp.length(tangent)) * wp.normalize(tangent)


@wp.func
def signed_query(tool: Tool, run: Protocol, local: wp.vec3, reach: float):
    if run.moving:
        # The nearest triangle's normal is ambiguous at a narrow bevel and at
        # almost coplanar facet seams. Use parity of the closed collision mesh.
        return wp.mesh_query_point(tool.mesh, local, reach)
    return wp.mesh_query_point_sign_normal(tool.mesh, local, reach)


@wp.func
def knife_contact(i: int, p: Particles, tool: Tool, run: Protocol, log: Trace):
    step = run.step[0]
    a = run.action[step]
    x = p.x[i]
    v = p.v[i]
    mass = properties(p, i)[0]
    center = pose_center(run, 0)
    rot = pose_rotation(run, 0)
    local = wp.quat_rotate_inv(rot, x - center)
    axis = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    knife_velocity = rigid_velocity(run, x - center)
    relative = v - knife_velocity
    dt = run.dt
    jtool = wp.vec3()
    active = False
    if p.history.audit:
        p.history.tool_jt[i] = wp.vec3()
        p.history.gate_delta_z[i] = 0.0
    p.last_surface[i] = wp.vec3()
    q = signed_query(tool, run, local, 3.0 * p.radius + dt * wp.length(relative))
    if q.result:
        surface = wp.mesh_eval_position(tool.mesh, q.face, q.u, q.v)
        distance = wp.length(local - surface)
        n = wp.normalize(local - surface) * q.sign
        if distance < 1.0e-9:
            n = wp.mesh_eval_face_normal(tool.mesh, q.face)
        n = wp.quat_rotate(rot, n)
        arm = wp.quat_rotate(rot, surface)
        knife_velocity = rigid_velocity(run, arm)
        relative = v - knife_velocity
        gap = distance * q.sign - p.radius
        predicted = gap + dt * wp.min(0.0, wp.dot(relative, n))
        normal_scale = run.normal_scale
        if run.audit_press and run.audit_knife_normal_scale > 0.0:
            normal_scale = run.audit_knife_normal_scale
        jn = normal_scale * mass * wp.max(-predicted, 0.0) / dt
        if gap <= 0.0 and run.blade_dashpot_gain > 0.0:
            # Linear normal dashpot in parallel with the existing contact response.
            # Use the relative velocity at the closest point on the moving knife.
            vn = wp.dot(relative, n)
            damped_jn = wp.max(0.0, jn - mass * run.blade_dashpot_gain * vn)
            # Diagnostic work at the predictor, before the directional fracture gate.
            wp.atomic_add(log.blade_dashpot_work, step, (jn - damped_jn) * vn)
            jn = damped_jn
        jt = wp.vec3()
        if p.history.enabled:
            if jn > 0.0:
                active = True
                jt = tool_tangent(
                    p.history, i, step, n, relative, jn, mass, dt, tool.friction
                )
        else:
            jt = friction_impulse(relative, n, jn, mass, tool.friction)
        jtool = jn * n + jt
        e = edge_at(tool, local[0])
        advance_speed = wp.dot(relative, axis)
        front = e[1] - local[2]
        front_region = (
            front >= 0.0
            and front < 2.0 * p.radius
            and wp.abs(local[1] - e[0]) < tool.half_band
        )
        raw_z = wp.dot(jtool, axis)
        fresh = True
        if run.swept_gate == 1 and step > 0:
            fresh = run.deepest_tip[step] < run.deepest_tip[step - 1]
        if (
            run.gate == 1
            and a[1] < 0.0
            and advance_speed > 0.0
            and front_region
            and fresh
        ):
            # Clip the last directional impulse to the remaining per-particle work budget.
            limit = tool.keff * wp.pow(p.volume, 2.0 / 3.0)
            if run.swept_gate == 1:
                strip = p.cut_strip[i]
                depth = wp.clamp(strip[1] - run.deepest_tip[step], 0.0, 2.0 * p.radius)
                limit = tool.keff * strip[0] * depth
            forward_j = wp.max(0.0, -raw_z)
            allowed = wp.min(forward_j, wp.max(0.0, limit - p.work[i]) / advance_speed)
            jtool += (forward_j - allowed) * axis
            p.work[i] += allowed * advance_speed
        if p.history.audit:
            p.history.tool_jt[i] = jt
            p.history.gate_delta_z[i] = wp.dot(jtool, axis) - raw_z
        if jn > 0.0:
            if run.audit_press:
                # Signed vertical knife impulse in the world frame. Classify by
                # the actual closest surface point in knife coordinates.
                xmax = tool.xmin + tool.edge_dx * float(tool.edge.shape[0] - 1)
                edge = edge_at(tool, surface[0])
                dz = surface[2] - edge[1]
                region = int(0)
                if surface[0] < tool.xmin or surface[0] > xmax:
                    region = 3
                elif dz > 2.0 * p.radius:
                    region = 1
                elif dz < -2.0 * p.radius:
                    region = 2
                normal_y = -jn * n[1]
                jregion = wp.vec4()
                jregion[region] = normal_y
                wp.atomic_add(run.press_region, step, jregion)
                zone = int(2)
                if p.rest[i][2] > run.audit_entry_z + 1.0e-7:
                    zone = 0
                elif p.rest[i][2] >= run.audit_ramp_end_z:
                    zone = 1
                location = wp.vec3()
                location[zone] = -jtool[1]
                wp.atomic_add(run.press_rest_zone, step, location)
                before_gate = jn * n + jt
                overlap_y = -normal_scale * mass * wp.max(-gap, 0.0) * n[1] / dt
                wp.atomic_add(
                    run.press_terms,
                    step,
                    wp.vec4(
                        -jt[1],
                        before_gate[1] - jtool[1],
                        overlap_y,
                        normal_y - overlap_y,
                    ),
                )
            normal_z = -jn * wp.dot(n, axis)
            front_z = wp.where(front_region, normal_z, 0.0)
            wp.atomic_add(
                log.axial_parts,
                step,
                wp.vec4(
                    front_z,
                    normal_z - front_z,
                    -wp.dot(jt, axis),
                    raw_z - wp.dot(jtool, axis),
                ),
            )
            p.last_surface[i] = center + arm
            wp.atomic_add(log.force_impulse, step, -jtool)
            wp.atomic_add(
                log.moment_impulse,
                step,
                wp.cross(arm - wp.quat_rotate(rot, tool.wrist), -jtool),
            )
            wp.atomic_add(log.tool_work, step, wp.dot(jtool, knife_velocity))
            # Signed tangential work at the contact predictor, before directional release.
            wp.atomic_add(log.friction_loss, step, -wp.dot(jt, relative))
    if p.history.enabled and not active:
        p.history.tool_u[i] = wp.vec3()
        p.history.tool_n[i] = wp.vec3()
    p.last_reaction[i] = -jtool
    return jtool


@wp.kernel
def scatter_contact_points(
    p: Particles, g: Grid, tool: Tool, run: Protocol, log: Trace
):
    i = wp.tid()
    impulse = knife_contact(i, p, tool, run, log)
    for b in range(27):
        wp.atomic_add(g.impulse, 3 * p.index[i, b], p.weight[i, b] * impulse)


@wp.kernel
def move_contact_points(p: Particles, g: Grid, run: Protocol):
    i = wp.tid()
    pic = wp.vec3()
    delta = wp.vec3()
    for b in range(27):
        node = 3 * p.index[i, b]
        pic += p.weight[i, b] * g.vel[node]
        delta += p.weight[i, b] * g.delta[node]
    p.v[i] = wp.lerp(p.v[i] + delta, pic, run.pic)
    p.x[i] += run.dt * pic


@wp.func
def bank_count(g: Grid):
    return wp.max(g.fields, 3)


@wp.func
def bank_node(p: Particles, g: Grid, i: int, b: int):
    code = p.side[i]
    if g.fields == 9:
        code += 3 * p.history.prior_side[i]
    return bank_count(g) * p.index[i, b] + code


@wp.func
def bank_mass(g: Grid, start: int):
    total = g.mass[start] + g.mass[start + 1] + g.mass[start + 2]
    if g.fields == 9:
        for j in range(3, 9):
            total += g.mass[start + j]
    return total


@wp.func
def compatible_digits(c: int, b: int):
    first = c % 3 == b % 3 or c % 3 == 0 or b % 3 == 0
    second = c // 3 == b // 3 or c // 3 == 0 or b // 3 == 0
    return first and second


@wp.func
def scatter_terms(
    i: int, p: Particles, tool: Tool, run: Protocol, log: Trace, neighbors: wp.uint64
):
    step = run.step[0]
    a = run.action[step]
    prop = properties(p, i)
    x = p.x[i]
    v = p.v[i]
    dt = run.dt
    jtool = wp.vec3()
    if run.material_contact == 1:
        jtool = knife_contact(i, p, tool, run, log)
    jp = wp.vec3()
    if p.history.enabled:
        jp = p.history.pair_j[i]
    elif p.side[i] != 0:
        for k in wp.hash_grid_query(neighbors, x, 2.1 * p.radius):
            if p.side[k] != 0 and p.side[i] != p.side[k]:
                d = x - p.x[k]
                n = wp.normalize(d)
                relative_pair = v - p.v[k]
                gap = (
                    wp.length(d)
                    - 2.0 * p.radius
                    + dt * wp.min(0.0, wp.dot(relative_pair, n))
                )
                jn = run.normal_scale * 0.5 * prop[0] * wp.max(-gap, 0.0) / dt
                jp += jn * n + friction_impulse(
                    relative_pair, n, jn, 0.5 * prop[0], 0.20
                )
                if i < k:
                    wp.atomic_add(log.pair_impulse, step, jn)
    load = prop[0] * dt * run.gravity
    if p.loaded[i] != 0:
        load += wp.vec3(0.0, prop[0] * a[3] * dt, 0.0)
        wp.atomic_add(log.load_impulse, step, wp.vec3(0.0, prop[0] * a[3] * dt, 0.0))
    f = p.F[i]
    # Cofactor columns give J F^-T, also defined without inverting a near-singular matrix.
    ft = wp.transpose(f)
    cof = wp.matrix_from_cols(
        wp.cross(ft[1], ft[2]), wp.cross(ft[2], ft[0]), wp.cross(ft[0], ft[1])
    )
    stress = (
        2.0 * prop[1] * (f - rotation(f)) + prop[2] * (wp.determinant(f) - 1.0) * cof
    )
    return jtool + jp + load, stress


@wp.kernel
def scatter(
    p: Particles, g: Grid, tool: Tool, run: Protocol, log: Trace, neighbors: wp.uint64
):
    i = wp.tid()
    if p.active.shape[0] and p.active[i] == 0:
        return
    impulse, stress = scatter_terms(i, p, tool, run, log, neighbors)
    prop = properties(p, i)
    v = p.v[i]
    dt = run.dt
    for b in range(27):
        node = bank_node(p, g, i, b)
        w = p.weight[i, b]
        wp.atomic_add(g.mass, node, w * prop[0])
        wp.atomic_add(g.momentum, node, w * prop[0] * v)
        wp.atomic_add(
            g.impulse,
            node,
            w * impulse - dt * p.volume * (stress * p.gradient[i, b]),
        )


@wp.func
def compatible_sum(
    g: Grid, values: wp.array(dtype=wp.vec3), start: int, c: int, total: float
):
    i = start + c
    value = values[i]
    for b in range(bank_count(g)):
        if b != c and compatible_digits(c, b):
            k = start + b
            value += (g.mass[i] * values[k] - g.mass[k] * values[i]) / total
    return value


@wp.kernel
def update_grid(g: Grid, run: Protocol, log: Trace):
    node = wp.tid()
    start = bank_count(g) * node
    total = bank_mass(g, start)
    step = run.step[0]
    for c in range(bank_count(g)):
        i = start + c
        m = g.mass[i]
        if m > 0.0:
            mom = compatible_sum(g, g.momentum, start, c, total)
            impulse = compatible_sum(g, g.impulse, start, c, total)
            v = (mom + impulse) / m
            dv = impulse / m
            if run.action[step][2] > 0.0 and g.anchor[node] != 0:
                wp.atomic_add(log.clamp_impulse, step, -m * v)
                dv -= v
                v = wp.vec3()
            g.vel[i] = v
            g.delta[i] = dv


@wp.func
def musl_velocity(i: int, p: Particles, g: Grid, run: Protocol):
    pic = wp.vec3()
    delta = wp.vec3()
    for b in range(27):
        idx = bank_node(p, g, i, b)
        pic += p.weight[i, b] * g.vel[idx]
        delta += p.weight[i, b] * g.delta[idx]
    velocity = wp.lerp(p.v[i] + delta, pic, run.pic)
    p.v[i] = velocity
    return velocity


@wp.kernel
def musl_scatter(p: Particles, g: Grid, run: Protocol):
    i = wp.tid()
    if p.active.shape[0] and p.active[i] == 0:
        return
    velocity = musl_velocity(i, p, g, run)
    for b in range(27):
        idx = bank_node(p, g, i, b)
        wp.atomic_add(g.momentum, idx, properties(p, i)[0] * p.weight[i, b] * velocity)


@wp.kernel
def musl_grid(g: Grid, run: Protocol):
    i = wp.tid()
    node = i // bank_count(g)
    start = bank_count(g) * node
    total = bank_mass(g, start)
    # g.vel remains the first grid velocity for position advection. After G2P
    # the impulse buffer is free to hold the second, stress-update velocity.
    remapped = wp.vec3()
    if g.mass[i] > 0 and (g.anchor[node] == 0 or run.action[run.step[0]][2] <= 0):
        remapped = (
            compatible_sum(g, g.momentum, start, i % bank_count(g), total) / g.mass[i]
        )
    g.impulse[i] = remapped


@wp.func
def crossed_into_mesh(mesh: wp.uint64, start: wp.vec3, end: wp.vec3):
    motion = end - start
    length = wp.length(motion)
    result = int(0)
    if length > 1.0e-10:
        hit = wp.mesh_query_ray(mesh, start, motion / length, length)
        if hit.result and hit.sign > 0.0 and hit.t > 1.0e-9:
            result = 1
    return result


@wp.func
def inside_mesh(mesh: wp.uint64, point: wp.vec3):
    q = wp.mesh_query_point_sign_normal(mesh, point, 0.02)
    return int(q.result and q.sign < 0.0)


@wp.kernel
def gather(p: Particles, g: Grid, tool: Tool, run: Protocol, log: Trace):
    i = wp.tid()
    if p.active.shape[0] and p.active[i] == 0:
        return
    step = run.step[0]
    a = run.action[step]
    vpic = wp.vec3()
    delta = wp.vec3()
    gradient = wp.mat33()
    for b in range(27):
        node = bank_node(p, g, i, b)
        w = p.weight[i, b]
        vpic += w * g.vel[node]
        strain_velocity = g.vel[node]
        if run.musl:
            strain_velocity = g.impulse[node]
        else:
            delta += w * g.delta[node]
        gradient += wp.outer(strain_velocity, p.gradient[i, b])
    p.F[i] += run.dt * gradient
    if not run.musl:
        p.v[i] = wp.lerp(p.v[i] + delta, vpic, run.pic)
    if p.history.audit:
        relative = vpic - rigid_velocity(run, p.x[i] - pose_center(run, 0))
        h = p.history
        work = wp.vec4(
            -wp.dot(h.tool_jt[i], relative),
            -wp.dot(h.pair_jt[i], vpic),
            wp.dot(p.last_reaction[i], relative),
            -wp.dot(h.pair_j[i], vpic),
        )
        if work[0] != 0.0 or work[1] != 0.0 or work[2] != 0.0 or work[3] != 0.0:
            wp.atomic_add(h.accepted_work, step, work)
        if h.gate_delta_z[i] != 0.0:
            wp.atomic_add(h.gate_work, step, -h.gate_delta_z[i] * relative[2])
    old = p.x[i]
    x = old + run.dt * vpic
    p.x[i] = x
    local0 = wp.quat_rotate_inv(pose_rotation(run, 0), old - pose_center(run, 0))
    local1 = wp.quat_rotate_inv(pose_rotation(run, 1), x - pose_center(run, 1))
    if run.track_links:
        run.before[i] = local0
        run.after[i] = local1
    # Check the accepted segment in knife coordinates. For a rotating blade this
    # is the substep chord, while for pure translation it is the exact relative path.
    if crossed_into_mesh(tool.mesh, local0, local1):
        wp.atomic_add(log.crossings, step, 1)
    distance_query = signed_query(tool, run, local1, 0.02)
    distance = float(0.02)
    if distance_query.result:
        nearest = wp.mesh_eval_position(
            tool.mesh, distance_query.face, distance_query.u, distance_query.v
        )
        distance = distance_query.sign * wp.length(local1 - nearest)
    wp.atomic_min(log.min_center_gap, step, distance)
    # Signed distance is 1-Lipschitz along this chord.
    wp.atomic_min(log.min_segment_bound, step, distance - wp.length(local1 - local0))
    if distance_query.result and distance_query.sign < 0.0:
        wp.atomic_add(log.inside, step, 1)
    if run.cut == 1 and a[1] < 0.0 and p.side[i] == 0:
        e = edge_at(tool, local1[0])
        lateral = local1[1] - e[0]
        rear_sweep = wp.abs(a[1]) * run.dt
        if p.history.enabled:
            if run.moving:
                rear_sweep = wp.max(local1[2] - local0[2], 0.0)
            else:
                rear_sweep = wp.max(p.v[i][2] - a[1], 0.0) * run.dt
        engaged = True
        if run.track_links:
            column = wp.clamp(
                int((local1[0] - tool.xmin) / tool.edge_dx), 0, tool.edge.shape[0] - 1
            )
            # A current edge/material intersection is required for bank assignment.
            # A short reach (one particle diameter of forward travel) covers the
            # finite support of neighbouring material samples.
            age = step + 1 - run.last_engaged[column]
            engaged = (
                run.last_engaged[column] > 0
                and float(age) * rear_sweep <= 2.0 * p.radius
            )
        if (
            engaged
            and local1[0] >= tool.xmin
            and local1[0] < tool.xmin + tool.edge_dx * float(tool.edge.shape[0] - 1)
        ):
            if (
                wp.abs(lateral) < tool.half_band
                and local1[2] >= e[1]
                and local1[2] - e[1] < 3.0 * p.radius + rear_sweep
            ):
                p.side[i] = wp.where(
                    lateral > 0.0 or (p.history.enabled == 1 and lateral == 0.0), 2, 1
                )
    j = wp.determinant(p.F[i])
    wp.atomic_min(log.min_j, step, j)
    elastic = p.F[i] - rotation(p.F[i])
    energy = p.volume * (
        properties(p, i)[1] * wp.ddot(elastic, elastic)
        + 0.5 * properties(p, i)[2] * (j - 1.0) * (j - 1.0)
    )
    wp.atomic_add(
        log.energy,
        step,
        wp.vec2(0.5 * properties(p, i)[0] * wp.length_sq(p.v[i]), energy),
    )


@wp.kernel
def advance(run: Protocol):
    run.step[0] += 1


def stencil(points, dx, bounds=None):
    """Quadratic reference B-splines and their physical-space derivatives."""
    low, high = (points.min(0), points.max(0)) if bounds is None else bounds
    origin = (np.floor(low / dx) - 2) * dx
    u = (points - origin) / dx
    base = np.floor(u - 0.5).astype(int)
    f = u - base
    w = np.stack(
        [0.5 * (1.5 - f) ** 2, 0.75 - (f - 1) ** 2, 0.5 * (f - 0.5) ** 2], axis=1
    )
    dw = np.stack([f - 1.5, 2 * (1 - f), f - 0.5], axis=1) / dx
    shape = np.floor((high - origin) / dx - 0.5).astype(int) + 3
    nodes, weights, gradients = [], [], []
    for o in np.ndindex(3, 3, 3):
        nodes.append(np.ravel_multi_index((base + o).T, shape))
        basis = [w[:, k, d] for d, k in enumerate(o)]
        weights.append(np.prod(basis, axis=0))
        gradients.append(
            np.column_stack(
                [
                    dw[:, o[d], d] * basis[(d + 1) % 3] * basis[(d + 2) % 3]
                    for d in range(3)
                ]
            )
        )
    coords = origin + np.indices(shape).reshape(3, -1).T * dx
    return np.stack(nodes, 1), np.stack(weights, 1), np.stack(gradients, 1), coords


class ReferenceCut:
    """Clamped reference body with a prescribed rigid knife trajectory."""

    def __init__(
        self,
        mesh,
        xyz,
        spacing,
        dx,
        material,
        action,
        dt,
        keff,
        friction,
        cut,
        wrist,
        anchor_y,
        device="cuda:0",
        pic_rate=160.0,
        normal_scale=0.25,
        gate_enabled=True,
        contact_quadrature=None,
        swept_gate=False,
        surface_contact=None,
        blademaster=False,
        gamma_k=0.25,
        gamma_c=0.25,
        static_friction=None,
        face_static_friction=0.20,
        contact_work_audit=False,
        motion=None,
        particle_material=None,
        anchor_mask=None,
        spare_nodes=0,
        two_strokes=False,
        blade_damping_ratio=0.0,
    ):
        if not np.isfinite(blade_damping_ratio) or blade_damping_ratio < 0:
            raise ValueError("Blade damping ratio must be finite and nonnegative")
        if blade_damping_ratio and (surface_contact is not None or normal_scale <= 0):
            raise ValueError(
                "Blade damping requires particle contact with positive stiffness"
            )
        self.device = device
        self.link_pass = None
        self.grouped_transfer = None

        def array(a, dtype):
            return wp.array(np.ascontiguousarray(a), dtype=dtype, device=device)

        def zeros(n, dtype=float):
            return wp.zeros(n, dtype=dtype, device=device)

        self.history = None
        self.p = p = Particles()
        p.active = zeros(0, int)
        if blademaster:
            if (
                surface_contact is not None
                or contact_quadrature is not None
                or swept_gate
            ):
                raise ValueError(
                    "BladeMaster uses particle contact and its per-particle work threshold"
                )
            self.history = ContactHistory(
                len(xyz),
                len(action),
                dx,
                friction,
                device,
                gamma_k,
                gamma_c,
                static_friction,
                face_static_friction,
                contact_work_audit,
            )
            p.history = self.history.h
        p.last_surface = zeros(len(xyz), wp.vec3)
        p.last_reaction = zeros(len(xyz), wp.vec3)
        p.rest = array(xyz, wp.vec3)
        p.loaded = array(xyz[:, 1] > 0, int)
        p.x = array(xyz, wp.vec3)
        p.v = zeros(len(xyz), wp.vec3)
        p.F = array(np.tile(np.eye(3), (len(xyz), 1, 1)), wp.mat33)
        p.side = zeros(len(xyz), int)
        p.work = zeros(len(xyz))
        self.contact_points = None
        bounds = None
        if contact_quadrature is not None:
            if cut:
                raise ValueError(
                    "Independent contact sampling is implemented for intact material only"
                )
            points, pitch = contact_quadrature
            bounds = (
                np.minimum(xyz.min(0), points.min(0)),
                np.maximum(xyz.max(0), points.max(0)),
            )
        self.surface = None
        if surface_contact is not None:
            if cut or contact_quadrature is not None:
                raise ValueError(
                    "Surface contact requires an intact coupon and one contact model"
                )
            pitch, seed, pressure = surface_contact
            points, faces = coupon_top(pitch, seed)
            bounds = (
                np.minimum(xyz.min(0), points.min(0)),
                np.maximum(xyz.max(0), points.max(0)),
            )
        idx, w, grad, grid_x = stencil(xyz, dx, bounds)
        if surface_contact is not None:
            si, sw, _, _ = stencil(points, dx, bounds)
            used = (
                np.bincount(idx.ravel(), weights=w.ravel(), minlength=len(grid_x)) > 0
            )
            if np.any((sw > 1e-12) & ~used[si]):
                raise ValueError("Material grid does not cover all surface vertices")
            self.surface = SurfaceContact(
                points, faces, si, sw, mesh, pressure, len(action), len(grid_x), device
            )
        if contact_quadrature is not None:
            qi, qw, _, _ = stencil(points, dx, bounds)
            occupied = (
                np.bincount(idx.ravel(), weights=w.ravel(), minlength=len(grid_x)) > 0
            )
            if np.any((qw > 1e-12) & ~occupied[qi]):
                raise ValueError(
                    "Contact quadrature extends beyond the material grid support"
                )
            self.contact_points = q = Particles()
            q.x, q.v = array(points, wp.vec3), zeros(len(points), wp.vec3)
            q.index, q.weight = array(qi, int), array(qw, float)
            q.last_reaction = zeros(len(points), wp.vec3)
            q.last_surface = zeros(len(points), wp.vec3)
            # These quadrature weights set penalty/friction impulses. Only the
            # material points deposit mass, momentum, and elastic stresses.
            q.volume, q.radius = pitch**3, pitch / 2
            q.mass = material["density_kg_m3"] * q.volume
            if not np.isclose(
                len(points) * q.volume, len(xyz) * spacing**3, atol=1e-15
            ):
                raise ValueError(
                    "Contact and material quadratures must represent the same volume"
                )
        p.index, p.weight, p.gradient = (
            array(idx, int),
            array(w, float),
            array(grad, wp.vec3),
        )
        p.volume = spacing**3
        p.mass = material["density_kg_m3"] * p.volume
        young, nu = material["E_MPa"] * 1e6, material["nu"]
        p.mu, p.lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
        if particle_material is not None:
            if not blademaster:
                raise ValueError(
                    "Layered material uses the persistent pair-contact solver"
                )
            rho, young, nu = np.asarray(particle_material).T
            if len(rho) != len(xyz) or np.any(
                (rho <= 0) | (young < 0) | (nu <= -1) | (nu >= 0.5)
            ):
                raise ValueError(
                    "Invalid particle material table (kg/m3, Pa, Poisson ratio)"
                )
            p.layered = 1
            p.properties = array(
                np.c_[
                    rho * p.volume,
                    young / (2 * (1 + nu)),
                    young * nu / ((1 + nu) * (1 - 2 * nu)),
                ],
                wp.vec3,
            )
            self.history.h.layered = 1
            self.history.h.masses = array(rho * p.volume, float)
            p.history = self.history.h
        p.radius = 0.5 * spacing
        self.g = g = Grid()
        self.nodes = len(grid_x) + spare_nodes
        capacity = 9 if two_strokes else 3
        self.fields = g.fields = 3
        g.mass = zeros(capacity * self.nodes)
        for name in ("momentum", "impulse", "vel", "delta"):
            setattr(g, name, zeros(capacity * self.nodes, wp.vec3))
        self.anchor_y = anchor_y
        anchor = np.abs(grid_x[:, 1]) >= anchor_y - 1.0e-8
        if anchor_mask is not None:
            anchor = anchor_mask(grid_x)
        g.anchor = array(np.pad(anchor, (0, spare_nodes)), int)
        if not anchor.any():
            raise ValueError("Fixture lies outside reference grid")
        self.tool = t = Tool()
        vertices, faces, edge = mesh
        self.mesh = wp.Mesh(array(vertices, wp.vec3), array(faces.ravel(), int))
        t.mesh = self.mesh.id
        t.edge = array(edge[:, 1:], wp.vec2)
        t.xmin, t.edge_dx = float(edge[0, 0]), float(edge[1, 0] - edge[0, 0])
        t.half_band, t.wrist, t.friction, t.keff = (
            6 * dx,
            wp.vec3(*wrist),
            friction,
            keff,
        )
        self.run = r = Protocol()
        if motion is not None:
            from scipy.spatial.transform import Rotation

            origins, quaternions = motion
            if len(origins) != len(action) + 1 or len(quaternions) != len(origins):
                raise ValueError("Rigid poses must include both ends of every substep")
            if swept_gate or surface_contact is not None or contact_work_audit:
                raise ValueError(
                    "These diagnostics require a vertically translating knife"
                )
            rotations = Rotation.from_quat(quaternions)
            omega = (rotations[1:] * rotations[:-1].inv()).as_rotvec() / dt
            r.moving = 1
            r.origins, r.rotations, r.omega = (
                array(origins, wp.vec3),
                array(rotations.as_quat(), wp.quat),
                array(omega, wp.vec3),
            )
        self.area_strips = None
        self.deepest_tip = None
        r.swept_gate = int(swept_gate)
        if swept_gate:
            if not cut or not gate_enabled or contact_quadrature is not None:
                raise ValueError(
                    "Swept gate requires a cut with particle contact and an active work gate"
                )
            sweep = ReferenceSweep(xyz, spacing, edge)
            self.area_strips = sweep.particle_strips()
            if (action[0, 0] + sweep.edge_z).min() < sweep.top.max():
                raise ValueError(
                    "The reference sweep must start above the intact coupon"
                )
            self.deepest_tip = np.minimum.accumulate(action[:, 0] + action[:, 1] * dt)
            r.deepest_tip = array(self.deepest_tip, float)
            p.cut_strip = array(self.area_strips, wp.vec2)
        r.musl = int(blademaster)
        r.material_contact = int(contact_quadrature is None and self.surface is None)
        r.gate = int(cut and gate_enabled)
        r.normal_scale = normal_scale
        # k/m = normal_scale / dt². Limit the explicit viscous impulse to
        # cancellation of the relative normal speed by the dashpot alone.
        r.blade_dashpot_gain = (
            min(1.0, 2.0 * blade_damping_ratio * np.sqrt(normal_scale))
            if blade_damping_ratio
            else 0.0
        )
        r.action, r.step, r.cut, r.dt, r.pic = (
            array(action, wp.vec4),
            zeros(1, int),
            int(cut),
            dt,
            1.0 - np.exp(-pic_rate * dt),
        )
        self.log = Trace()
        for name, dtype in self.log._cls.__annotations__.items():
            setattr(self.log, name, zeros(len(action), dtype.dtype))
        self.log.min_j.fill_(10.0)
        self.log.min_center_gap.fill_(0.02)
        self.log.min_segment_bound.fill_(0.02)
        self.neighbors = wp.HashGrid(32, 32, 32, device=device)
        self.neighbors.build(p.x, 2.1 * p.radius)

    def substep(self):
        p, g, t, r, log = self.p, self.g, self.tool, self.run, self.log
        wp.launch(clear_grid, self.fields * self.nodes, [g], device=self.device)
        self.neighbors.build(p.x, 2.1 * p.radius)
        if self.history is not None:
            h = self.history.h
            h.pair_j.zero_()
            if h.audit:
                h.pair_jt.zero_()
            h.max_speed.zero_()
            wp.launch(speed_bound, len(p.x), [p.v, h.max_speed], device=self.device)
            wp.launch(
                material_pairs,
                len(p.x),
                [
                    h,
                    r.step,
                    p.x,
                    p.rest,
                    p.v,
                    p.side,
                    self.neighbors.id,
                    p.radius,
                    p.mass,
                    r.dt,
                    r.normal_scale,
                    log.pair_impulse,
                ],
                device=self.device,
            )
        if self.grouped_transfer is None:
            wp.launch(scatter, len(p.x), [p, g, t, r, log, self.neighbors.id], device=self.device)
        else:
            self.grouped_transfer.scatter(self)
        if self.contact_points is not None:
            wp.launch(
                scatter_contact_points,
                len(self.contact_points.x),
                [self.contact_points, g, t, r, log],
                device=self.device,
            )
        if self.surface is not None:
            self.surface.apply(g, t, r, log)
        wp.launch(update_grid, self.nodes, [g, r, log], device=self.device)
        if self.surface is not None and t.friction > 0:
            self.surface.friction(g, t, r, log)
        if r.musl:
            g.momentum.zero_()
            if self.grouped_transfer is None:
                wp.launch(musl_scatter, len(p.x), [p, g, r], device=self.device)
            else:
                self.grouped_transfer.remap(self)
            wp.launch(musl_grid, self.fields * self.nodes, [g, r], device=self.device)
        wp.launch(gather, len(p.x), [p, g, t, r, log], device=self.device)
        if self.contact_points is not None:
            wp.launch(
                move_contact_points,
                len(self.contact_points.x),
                [self.contact_points, g, r],
                device=self.device,
            )
        if self.surface is not None:
            self.surface.move(g, r, t, log)
        if self.link_pass is not None:
            self.link_pass()
        wp.launch(advance, 1, [r], device=self.device)

    def execute(self, steps, snapshots, record_contacts=False, history_steps=()):
        # Captured batches retain independent substep traces while avoiding Python dispatch.
        with wp.ScopedCapture(device=self.device) as capture:
            for _ in range(16):
                self.substep()
        done = 0
        states = {}
        for end in sorted(set([*snapshots, *history_steps, steps])):
            while done + 16 <= end:
                wp.capture_launch(capture.graph)
                done += 16
            while done < end:
                self.substep()
                done += 1
            states[end] = {
                k: getattr(self.p, k).numpy().copy()
                for k in ("x", "v", "F", "side", "work")
            }
            if self.history is not None and end in history_steps:
                states[end].update(self.history.snapshot(end))
            if record_contacts:
                contacts = (
                    self.p if self.contact_points is None else self.contact_points
                )
                if self.surface is not None:
                    contacts = self.surface
                    states[end]["contact_top"] = self.surface.s.x.numpy().copy()
                for k in ("last_surface", "last_reaction"):
                    states[end][k] = getattr(contacts, k).numpy().copy()
        wp.synchronize_device(self.device)
        if self.history is not None:
            h = self.history.h
            if h.max_count.numpy()[0] > h.partner.shape[2]:
                raise RuntimeError("Persistent contact buffer exhausted")
        return states


def knife_geometry(root: Path):
    """Use the repository mesh, registered as in the existing vertical-cut experiment."""
    m = trimesh.load(
        root / "third_party/EEF-Cutting-Simulation/assets/knife.obj", force="mesh"
    )
    with np.load(root / ".cache/tools/knife.npz") as pack:
        m.apply_transform(pack["T_asset_to_world"])
    if not m.is_volume:
        raise ValueError(
            "Knife must have closed, consistently wound collision geometry"
        )
    # Work on the flat portion of the blade and retain the entire solid for collisions.
    xs = np.linspace(0.015, 0.065, 201)
    edge, valid = mesh_lower_edge(m, xs, 0.070)
    if not valid.all():
        raise ValueError("Missing blade lower envelope")

    def world(v):
        return np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)

    origin = world(edge)[len(xs) // 2]
    return world(m.vertices) - origin, m.faces.copy(), world(edge) - origin
