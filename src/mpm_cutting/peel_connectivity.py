"""Track intersections between the physical cutting edge and advected material bonds."""

import warp as wp


@wp.func
def hits_triangle(start: wp.vec3, end: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Segment/triangle test in the moving knife frame. Lengths in metres.
    direction = end - start
    u = b - a
    v = c - a
    h = wp.cross(direction, v)
    det = wp.dot(u, h)
    if wp.abs(det) < 1.0e-19:
        return False
    s = start - a
    bary_u = wp.dot(s, h) / det
    q = wp.cross(s, u)
    bary_v = wp.dot(direction, q) / det
    t = wp.dot(v, q) / det
    return (
        bary_u >= -1.0e-5
        and bary_v >= -1.0e-5
        and bary_u + bary_v <= 1.00001
        and t >= -1.0e-5
        and t <= 1.00001
    )


@wp.kernel
def swept_bonds(
    edges: wp.array(dtype=wp.vec2i),
    severed: wp.array(dtype=int),
    before: wp.array(dtype=wp.vec3),
    after: wp.array(dtype=wp.vec3),
    blade: wp.array(dtype=wp.vec2),
    xmin: float,
    pitch: float,
    last_engaged: wp.array(dtype=int),
    spread: int,
    step: wp.array(dtype=int),
    action: wp.array(dtype=wp.vec4),
    active: wp.array(dtype=int),
):
    i = wp.tid()
    if severed[i] != 0 or action[step[0]][1] >= 0.0:
        return
    ij = edges[i]
    if active.shape[0] and (active[ij[0]] == 0 or active[ij[1]] == 0):
        return
    a, b = before[ij[0]], before[ij[1]]
    c, d = after[ij[0]], after[ij[1]]
    # All blade samples lie at y=0 on the registered sharp section.
    ymin = wp.min(wp.min(a[1], b[1]), wp.min(c[1], d[1]))
    ymax = wp.max(wp.max(a[1], b[1]), wp.max(c[1], d[1]))
    if ymin > 0.0 or ymax < 0.0:
        return
    low = wp.min(wp.min(a[0], b[0]), wp.min(c[0], d[0]))
    high = wp.max(wp.max(a[0], b[0]), wp.max(c[0], d[0]))
    lo = wp.max(0, int(wp.floor((low - xmin) / pitch)) - 1)
    hi = wp.min(blade.shape[0] - 2, int(wp.floor((high - xmin) / pitch)) + 1)
    for k in range(lo, hi + 1):
        x0 = xmin + float(k) * pitch
        v0, v1 = blade[k], blade[k + 1]
        p0, p1 = wp.vec3(x0, v0[0], v0[1]), wp.vec3(x0 + pitch, v1[0], v1[1])
        if hits_triangle(p0, p1, a, b, c) or hits_triangle(p0, p1, c, b, d):
            for j in range(
                wp.max(0, k - spread), wp.min(blade.shape[0], k + spread + 1)
            ):
                wp.atomic_max(last_engaged, j, step[0] + 1)
            severed[i] = step[0] + 1
            return
