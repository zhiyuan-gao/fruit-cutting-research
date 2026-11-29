"""Independent analytic and flat-coupon checks of the face intersection integral."""

from pathlib import Path
import sys

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/mpm_cutting"))
from surface_contact import coupon_top, integrated_patch  # noqa: E402
from reference_cut import knife_geometry  # noqa: E402


@wp.kernel
def evaluate(
    material: wp.array2d(dtype=wp.vec3),
    knife: wp.array2d(dtype=wp.vec3),
    weights: wp.array(dtype=wp.vec3),
    geometry: wp.array(dtype=wp.vec3),
):
    i, j = wp.tid()
    n = wp.normalize(wp.cross(knife[j, 1] - knife[j, 0], knife[j, 2] - knife[j, 0]))
    w, a, s, g = integrated_patch(
        material[i, 0],
        material[i, 1],
        material[i, 2],
        knife[j, 0],
        knife[j, 1],
        knife[j, 2],
        n,
    )
    k = i * knife.shape[0] + j
    weights[k] = w
    geometry[k] = wp.vec3(a, s, g)


def integrals(mat, knife):
    shape = (len(mat), len(knife))
    m, k = (
        wp.array(np.ascontiguousarray(x), dtype=wp.vec3, device="cuda")
        for x in (mat, knife)
    )
    weights, geom = (
        wp.zeros(np.prod(shape).item(), dtype=wp.vec3, device="cuda") for _ in range(2)
    )
    wp.launch(evaluate, shape, [m, k, weights, geom], device="cuda")
    return tuple(a.numpy().reshape(*shape, 3).astype(float) for a in (weights, geom))


def flat_integral(blade):
    # Clip the actual knife triangles to the rectangular undeformed sample in
    # world coordinates. This calculation does not triangulate the fruit top.
    out = np.zeros(4)
    for face in blade:
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        normal /= np.linalg.norm(normal)
        poly = list(face)
        for axis, bound, sign in [
            (0, -0.003, 1),
            (0, 0.003, -1),
            (1, -0.006, 1),
            (1, 0.006, -1),
            (2, 0.006, -1),
        ]:
            vertices = []
            for i, b in enumerate(poly):
                a = poly[i - 1]
                da, db = (sign * (v[axis] - bound) for v in (a, b))
                if da * db < 0:
                    vertices.append(a + (b - a) * (da / (da - db)))
                if db >= 0:
                    vertices.append(b)
            poly = vertices
        for i in range(1, len(poly) - 1):
            tri = np.array([poly[0], poly[i], poly[i + 1]])
            area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
            depth = (-normal[2]) * (0.006 - tri[:, 2]).mean()
            out += area * np.r_[1.0, depth * normal]
    return out


def checks():
    length, gap = 0.002, 0.0002
    mat = np.array([[0.0, 0.0, 0.0], [length, 0.0, 0.0], [0.0, length, 0.0]])
    k = mat[[0, 2, 1]].copy()
    area = length**2 / 2
    for label, heights, fractions, covered, sq in [
        ("uniform", [gap] * 3, np.full(3, 1 / 3), 1, 1),
        (
            "partial",
            [gap, -gap, -gap],
            np.array([0.75, 0.125, 0.125]) / 12,
            0.25,
            1 / 24,
        ),
        ("clear", [-gap] * 3, np.zeros(3), 0, 0),
    ]:
        tri = mat.copy()
        tri[:, 2] = heights
        weight, g = integrals(tri[None], k[None])
        np.testing.assert_allclose(
            weight[0, 0], area * gap * fractions, rtol=2e-6, atol=1e-17, err_msg=label
        )
        np.testing.assert_allclose(
            g[0, 0, :2],
            [covered * area, sq * area * gap**2],
            rtol=2e-6,
            atol=1e-20,
            err_msg=label,
        )
    v, f, _ = knife_geometry(ROOT)
    blade = v[f] + [0.0, 0.0, 0.0049]
    raw = np.cross(blade[:, 1] - blade[:, 0], blade[:, 2] - blade[:, 0])
    normal = raw / np.maximum(np.linalg.norm(raw, axis=1)[:, None], 1e-30)
    low, high = blade.min(1), blade.max(1)
    keep = (
        (normal[:, 2] < -1e-6)
        & (low[:, 2] <= 0.006)
        & (low[:, 0] <= 0.003)
        & (high[:, 0] >= -0.003)
        & (low[:, 1] <= 0.006)
        & (high[:, 1] >= -0.006)
    )
    blade, normal = blade[keep], normal[keep]
    exact = flat_integral(blade)
    errors = []
    for pitch, seed in [(0.001, None), (0.0005, 23), (0.00025, 71)]:
        pts, tris = coupon_top(pitch, seed)
        w, g = integrals(pts[tris], blade)
        actual = np.r_[g[:, :, 0].sum(), w.sum(axis=(0, 2)) @ normal]
        np.testing.assert_allclose(actual[0], exact[0], rtol=3e-6)
        norm = np.linalg.norm(exact[1:])
        np.testing.assert_allclose(actual[1:], exact[1:], atol=3e-6 * norm, rtol=3e-6)
        errors.append(float(np.linalg.norm(actual[1:] - exact[1:]) / norm))
    return dict(
        analytic_cases=["uniform", "partial", "clear"],
        flat_actual_blade_area_mm2=exact[0] * 1e6,
        flat_registered_blade_max_relative_force_error=max(errors),
    )


if __name__ == "__main__":
    print(checks())
