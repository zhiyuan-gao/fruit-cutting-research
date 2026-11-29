"""Planar elastic ribbon. Implicit local/global stepping with a pentadiagonal solve."""

import math
import numpy as np
from numba import njit


@njit(cache=True)
def solve_band(diag, lower1, lower2, rhs):
    """In-place LDLᵀ factorization for a symmetric positive pentadiagonal matrix."""
    for i in range(len(diag)):
        if i >= 2:
            lower2[i] /= diag[i - 2]
            lower1[i] -= lower2[i] * diag[i - 2] * lower1[i - 1]
            diag[i] -= lower2[i] ** 2 * diag[i - 2]
            rhs[i] -= lower2[i] * rhs[i - 2]
        if i >= 1:
            lower1[i] /= diag[i - 1]
            diag[i] -= lower1[i] ** 2 * diag[i - 1]
            rhs[i] -= lower1[i] * rhs[i - 1]
    for i in range(len(diag) - 1, -1, -1):
        rhs[i] /= diag[i]
        if i + 1 < len(diag):
            rhs[i] -= lower1[i + 1] * rhs[i + 1]
        if i + 2 < len(diag):
            rhs[i] -= lower2[i + 2] * rhs[i + 2]
    return rhs


@njit(cache=True)
def advance_strip(
    x,
    velocity,
    mass,
    thickness,
    edges,
    length,
    stretch,
    bend,
    angle,
    pin,
    dt,
    tip,
    back,
    normal,
    tool_velocity,
    spin,
    mu,
    face_length,
    sdf,
    origin,
    dx,
    removed,
    floor,
    iterations,
    contact_k,
):
    n = len(x)
    old = x.copy()
    inertia = mass / (dt * dt)
    pred = old + dt * velocity
    pred[:, 1] -= 9.81 * dt * dt
    base = inertia.copy()
    l1 = np.zeros(n)
    l2 = np.zeros(n)
    k2 = np.zeros(n)
    for i in range(n - 1):
        if edges[i]:
            k = stretch[i]
            base[i] += k
            base[i + 1] += k
            l1[i + 1] -= k
        if i and edges[i - 1] and edges[i]:
            dist = 0.5 * (length[i] + length[i - 1])
            k2[i] = bend[i] / (dist * dist)
            k = k2[i]
            base[i - 1] += k
            base[i] += 4 * k
            base[i + 1] += k
            l1[i] -= 2 * k
            l1[i + 1] -= 2 * k
            l2[i + 1] += k
    pos = pred.copy()
    last_target = np.zeros((n, 2))
    blade_k = np.zeros(n)
    for _ in range(iterations):
        diag = base.copy()
        rhs = pred * inertia.reshape(n, 1)
        for i in range(n - 1):
            if not edges[i]:
                continue
            edge = pos[i + 1] - pos[i]
            unit = edge / max(math.sqrt(edge @ edge), 1e-14)
            bias = stretch[i] * length[i] * unit
            rhs[i] -= bias
            rhs[i + 1] += bias
            if k2[i] > 0:
                # Preferred local second difference follows the current tangent
                # and the curvature of this strip before it was lifted.
                a = angle[i]
                prev_dir = np.array(
                    [
                        math.cos(a) * unit[0] + math.sin(a) * unit[1],
                        -math.sin(a) * unit[0] + math.cos(a) * unit[1],
                    ]
                )
                bias = k2[i] * (length[i] * unit - length[i - 1] * prev_dir)
                rhs[i - 1] += bias
                rhs[i] -= 2 * bias
                rhs[i + 1] += bias
        for i in range(n):
            if i == pin:
                continue
            uv = (pos[i] - origin) / dx
            iz, iy = int(np.floor(uv[0])), int(np.floor(uv[1]))
            radius = 0.5 * thickness[i]
            if 0 <= iz < sdf.shape[0] - 1 and 0 <= iy < sdf.shape[1] - 1:
                u, v = uv[0] - iz, uv[1] - iy
                a, b = sdf[iz, iy, 0], sdf[iz + 1, iy, 0]
                c, d = sdf[iz, iy + 1, 0], sdf[iz + 1, iy + 1, 0]
                gap = (1 - u) * ((1 - v) * a + v * c) + u * ((1 - v) * b + v * d)
                idx = int(sdf[int(np.rint(uv[0])), int(np.rint(uv[1])), 1])
                if idx >= 0:
                    gap += removed[idx]
                if gap < radius:
                    grad = np.array(
                        [
                            ((1 - v) * (b - a) + v * (d - c)) / dx,
                            ((1 - u) * (c - a) + u * (d - b)) / dx,
                        ]
                    )
                    norm = math.sqrt(grad @ grad)
                    if norm > 0.1:
                        diag[i] += contact_k
                        rhs[i] += contact_k * (pos[i] + (radius - gap) * grad / norm)
            if pos[i, 1] < floor + radius:
                diag[i] += contact_k
                rhs[i] += contact_k * np.array([pos[i, 0], floor + radius])
            rel = pos[i] - tip
            along = rel @ back
            gap = rel @ normal
            blade_k[i] = 0.0
            if 0 <= along <= face_length and -0.001 <= gap < radius:
                push = radius - gap
                face_velocity = tool_velocity + along * spin * np.array(
                    [-back[1], back[0]]
                )
                slide = (pos[i] - old[i] - dt * face_velocity) @ back
                drag = -slide
                if abs(drag) > mu[0] * push:
                    drag = -math.copysign(min(abs(slide), mu[1] * push), slide)
                last_target[i] = pos[i] + normal * push + back * drag
                blade_k[i] = contact_k
                diag[i] += contact_k
                rhs[i] += contact_k * last_target[i]
        sub1 = l1.copy()
        sub2 = l2.copy()
        if pin >= 0:
            # The attached endpoint is always the last node.
            if pin >= 1:
                rhs[pin - 1] -= sub1[pin] * old[pin]
                sub1[pin] = 0.0
            if pin >= 2:
                rhs[pin - 2] -= sub2[pin] * old[pin]
                sub2[pin] = 0.0
            diag[pin] = 1.0
            rhs[pin] = old[pin]
        pos = solve_band(diag, sub1, sub2, rhs)
    impulse = np.zeros(2)
    moment = 0.0
    peak = 0.0
    worst = -1
    for i in range(n):
        # Equal and opposite impulse to the face term in the final global solve.
        reaction = dt * blade_k[i] * (pos[i] - last_target[i])
        impulse += reaction
        rel = pos[i] - tip
        moment += rel[1] * reaction[0] - rel[0] * reaction[1]
        if i < n - 1 and edges[i]:
            v = pos[i + 1] - pos[i]
            strain = abs(math.sqrt(v @ v) / length[i] - 1)
            if strain > peak:
                peak, worst = strain, i
    velocity[:] = (pos - old) / dt
    x[:] = pos
    return impulse, moment, peak, worst
