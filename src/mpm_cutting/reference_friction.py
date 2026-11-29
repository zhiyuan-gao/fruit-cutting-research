"""History-based Coulomb contact for the single-cut BladeMaster reference coupon."""

import numpy as np
import warp as wp


@wp.struct
class FrictionState:
    prior_side: wp.array(dtype=int)
    two_strokes: int
    piece_contacts: int
    piece: wp.array(dtype=int)
    layered: int
    masses: wp.array(dtype=float)
    enabled: int
    audit: int
    tool_jt: wp.array(dtype=wp.vec3)
    pair_jt: wp.array(dtype=wp.vec3)
    gate_delta_z: wp.array(dtype=float)
    accepted_work: wp.array(dtype=wp.vec4)
    gate_work: wp.array(dtype=float)
    mu_static_tool: float
    mu_static_pair: float
    gamma_k: float
    gamma_c: float
    intact_exclusion: float
    tool_u: wp.array(dtype=wp.vec3)
    tool_n: wp.array(dtype=wp.vec3)
    pair_count: wp.array2d(dtype=int)
    partner: wp.array3d(dtype=int)
    pair_u: wp.array3d(dtype=wp.vec3)
    pair_n: wp.array3d(dtype=wp.vec3)
    pair_j: wp.array(dtype=wp.vec3)
    max_speed: wp.array(dtype=float)
    max_count: wp.array(dtype=int)
    modes: wp.array(dtype=wp.vec4i)
    # Tangential work against relative motion, and stored spring energy (tool, pair).
    friction_energy: wp.array(dtype=wp.vec4)


@wp.func
def tangent_response(
    u: wp.vec3,
    previous: wp.vec3,
    n: wp.vec3,
    rel: wp.vec3,
    jn: float,
    mass: float,
    dt: float,
    mu_s: float,
    mu_d: float,
    gamma_k: float,
    gamma_c: float,
):
    vt = rel - wp.dot(rel, n) * n
    # Minimal rotation from the old normal to the new contact plane.
    axis = wp.cross(previous, n)
    cosine = wp.dot(previous, n)
    carried = wp.vec3()
    if cosine > -0.999999:
        carried = (
            u + wp.cross(axis, u) + wp.cross(axis, wp.cross(axis, u)) / (1.0 + cosine)
        )
        carried -= wp.dot(carried, n) * n
    spring = gamma_k * mass / dt  # stiffness times dt, in impulse units
    drag = 2.0 * gamma_c * wp.sqrt(gamma_k) * mass
    jt = -spring * carried - drag * vt
    mode = int(0)
    if wp.length(jt) <= mu_s * jn:
        carried += dt * vt
    else:
        direction = wp.normalize(jt)
        if wp.length_sq(vt) > 0.0:
            direction = -wp.normalize(vt)
        jt = mu_d * jn * direction
        carried = -(jt + drag * vt) / spring
        mode = 1
    if mu_s == 0.0:
        jt = wp.vec3()
        carried = wp.vec3()
    return jt, carried, mode


@wp.func
def tool_tangent(
    h: FrictionState,
    i: int,
    step: int,
    n: wp.vec3,
    rel: wp.vec3,
    jn: float,
    mass: float,
    dt: float,
    mu_d: float,
):
    jt, u, mode = tangent_response(
        h.tool_u[i],
        h.tool_n[i],
        n,
        rel,
        jn,
        mass,
        dt,
        h.mu_static_tool,
        mu_d,
        h.gamma_k,
        h.gamma_c,
    )
    h.tool_u[i] = u
    h.tool_n[i] = n
    wp.atomic_add(h.modes, step, wp.vec4i(1 - mode, mode, 0, 0))
    stored = 0.5 * h.gamma_k * mass * wp.length_sq(u) / (dt * dt)
    wp.atomic_add(h.friction_energy, step, wp.vec4(-wp.dot(jt, rel), 0.0, stored, 0.0))
    return jt


@wp.kernel
def speed_bound(v: wp.array(dtype=wp.vec3), maximum: wp.array(dtype=float)):
    wp.atomic_max(maximum, 0, wp.length(v[wp.tid()]))


@wp.kernel
def material_pairs(
    h: FrictionState,
    step_index: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    rest: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    side: wp.array(dtype=int),
    neighbors: wp.uint64,
    radius: float,
    mass: float,
    dt: float,
    normal_scale: float,
    normal_sum: wp.array(dtype=float),
):
    i = wp.tid()
    step = step_index[0]
    old = step % 2
    new = 1 - old
    count = int(0)
    reach = 2.0 * radius + dt * (wp.length(v[i]) + h.max_speed[0])
    for k in wp.hash_grid_query(neighbors, x[i], reach):
        if k <= i:
            continue
        conflicting = side[i] != 0 and side[k] != 0 and side[i] != side[k]
        if h.two_strokes and h.prior_side[i] * h.prior_side[k] == 2:
            conflicting = True
        if h.piece_contacts and h.piece[i] != h.piece[k]:
            conflicting = True
        if not conflicting and wp.length(rest[i] - rest[k]) <= h.intact_exclusion:
            continue
        delta = x[i] - x[k]
        n = wp.normalize(delta)
        rel = v[i] - v[k]
        overlap = 2.0 * radius - wp.length(delta) - dt * wp.min(0.0, wp.dot(rel, n))
        if overlap <= 0.0:
            continue
        slot = count
        count += 1
        if slot >= h.partner.shape[2]:
            continue  # host rejects the entire run on overflow
        if wp.length_sq(n) == 0.0:
            n = wp.normalize(rest[i] - rest[k])
        u = wp.vec3()
        previous = wp.vec3()
        for j in range(h.pair_count[old, i]):
            if h.partner[old, i, j] == k:
                u = h.pair_u[old, i, j]
                previous = h.pair_n[old, i, j]
                break
        effective = 0.5 * mass
        if h.layered:
            effective = h.masses[i] * h.masses[k] / (h.masses[i] + h.masses[k])
        jn = normal_scale * effective * overlap / dt
        jt, u, mode = tangent_response(
            u,
            previous,
            n,
            rel,
            jn,
            effective,
            dt,
            h.mu_static_pair,
            0.20,
            h.gamma_k,
            h.gamma_c,
        )
        h.partner[new, i, slot] = k
        h.pair_u[new, i, slot] = u
        h.pair_n[new, i, slot] = n
        if h.audit:
            wp.atomic_add(h.pair_jt, i, jt)
            wp.atomic_add(h.pair_jt, k, -jt)
        wp.atomic_add(h.pair_j, i, jn * n + jt)
        wp.atomic_add(h.pair_j, k, -(jn * n + jt))
        wp.atomic_add(normal_sum, step, jn)
        wp.atomic_add(h.modes, step, wp.vec4i(0, 0, 1 - mode, mode))
        stored = 0.5 * h.gamma_k * effective * wp.length_sq(u) / (dt * dt)
        wp.atomic_add(
            h.friction_energy, step, wp.vec4(0.0, -wp.dot(jt, rel), 0.0, stored)
        )
    h.pair_count[new, i] = wp.min(count, h.partner.shape[2])
    wp.atomic_max(h.max_count, 0, count)


class ContactHistory:
    """Only concurrent pair histories are materialized. Save the active buffer on replay."""

    def __init__(
        self,
        count,
        steps,
        dx,
        friction,
        device,
        gamma_k,
        gamma_c,
        static_friction,
        face_static_friction,
        audit=False,
    ):
        if not np.isfinite([gamma_k, gamma_c]).all() or gamma_k <= 0 or gamma_c < 0:
            raise ValueError(
                "Tangential stiffness must be positive and damping nonnegative"
            )
        h = self.h = FrictionState()
        h.enabled = 1
        h.audit = int(audit)
        if audit:
            h.tool_jt = wp.zeros(count, dtype=wp.vec3, device=device)
            h.pair_jt = wp.zeros(count, dtype=wp.vec3, device=device)
            h.gate_delta_z = wp.zeros(count, dtype=float, device=device)
            h.accepted_work = wp.zeros(steps, dtype=wp.vec4, device=device)
            h.gate_work = wp.zeros(steps, dtype=float, device=device)
        h.gamma_k, h.gamma_c = gamma_k, gamma_c
        h.mu_static_tool = friction if static_friction is None else static_friction
        h.mu_static_pair = face_static_friction
        if not friction <= h.mu_static_tool <= 1 or not 0.20 <= h.mu_static_pair <= 1:
            raise ValueError("Static friction must be between kinetic friction and one")
        h.intact_exclusion = 2 * dx
        for name in ("tool_u", "tool_n", "pair_j"):
            setattr(h, name, wp.zeros(count, dtype=wp.vec3, device=device))
        h.pair_count = wp.zeros((2, count), dtype=int, device=device)
        dims = (2, count, 32)
        for name, dtype in (("partner", int), ("pair_u", wp.vec3), ("pair_n", wp.vec3)):
            setattr(h, name, wp.zeros(dims, dtype=dtype, device=device))
        h.max_speed = wp.zeros(1, dtype=float, device=device)
        h.max_count = wp.zeros(1, dtype=int, device=device)
        h.modes = wp.zeros(steps, dtype=wp.vec4i, device=device)
        h.friction_energy = wp.zeros(steps, dtype=wp.vec4, device=device)

    def snapshot(self, end):
        h = self.h
        bank = end % 2
        counts = h.pair_count.numpy()[bank]
        mask = np.arange(h.partner.shape[2])[None, :] < counts[:, None]
        return dict(
            tool_u=h.tool_u.numpy(),
            tool_n=h.tool_n.numpy(),
            pair_counts=counts,
            **{
                k: getattr(h, k).numpy()[bank][mask]
                for k in ("partner", "pair_u", "pair_n")
            },
        )

    def restore(self, state):
        h = self.h
        for k in ("tool_u", "tool_n"):
            getattr(h, k).assign(state[k])
        counts = state["pair_counts"]
        mask = np.arange(h.partner.shape[2])[None, :] < counts[:, None]
        cs = h.pair_count.numpy()
        cs[0], cs[1] = counts, 0
        h.pair_count.assign(cs)
        for k in ("partner", "pair_u", "pair_n"):
            target = getattr(h, k)
            buf = target.numpy()
            buf[0][mask] = state[k]
            target.assign(buf)
