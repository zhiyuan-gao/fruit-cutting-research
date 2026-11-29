"""Replay archived short stroke poses and compare reduced and MPM outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from peeling_env.reduced import ReducedPeel, Section
from whole_path import exterior


def project(section, position, back):
    # Restrict the projection to the central region covered by the MPM recordings.
    a = section.points[:-1]
    edges = np.diff(section.points, axis=0)
    f = np.clip(
        np.sum((position - a) * edges, axis=1) / np.sum(edges * edges, axis=1), 0, 1
    )
    nearest = a + f[:, None] * edges
    distance = np.linalg.norm(position - nearest, axis=1)
    distance[abs(a[:, 0]) > 0.035] = np.inf
    i = np.argmin(distance)
    s = section.s[i] + section.ds * f[i]
    p, t, n = section.frame(s)
    return s, (p - position) @ n, np.rad2deg(np.arctan2(back @ n, back @ (-t)))


def replay(section, file, reference=None):
    with np.load(file) as motion:
        elapsed = motion["frames"] * float(motion["dt"])
        origins = motion["origins"][:, [2, 1]]
        spine = Rotation.from_quat(motion["rot"]).apply([0.0, 0.0, 1.0])[:, [2, 1]]
        end = float(motion["phases"][0] * motion["dt"])
    # Replay all pose profiles at 50 mm/s, including historical high-speed
    # depth tests. Only the 50 mm/s archive is a force/time comparison.
    bins = np.linspace(0, end, 29)
    origin = np.stack([np.interp(bins, elapsed, v) for v in origins.T], axis=1)
    back = np.stack([np.interp(bins, elapsed, v) for v in spine.T], axis=1)
    back /= np.linalg.norm(back, axis=1)[:, None]
    coords = np.array([project(section, p, b) for p, b in zip(origin, back)])
    sim = ReducedPeel(
        section,
        depth=coords[0, 1],
        pitch=coords[0, 2],
        s0=coords[0, 0],
        end=coords[-1, 0],
    )
    wrench = []
    for k, (s, d, pitch) in enumerate(coords[1:]):
        dt = (origin[k, 0] - origin[k + 1, 0]) / 0.05
        w = sim.step(d, pitch, duration=dt, advance_to=s)
        # Shift edge torque to the MPM wrist point, 40 mm behind the tip.
        arm = 0.04 * 0.5 * (back[k] + back[k + 1])
        w[3] -= arm[1] * w[2] - arm[0] * w[1]
        wrench.append(w)
    wrench = np.array(wrench)
    released = [q for q in sim.strips if q["released"]]
    result = dict(
        length_mm=max((q["length_m"] for q in released), default=0.0) * 1000,
        detached_skin_mm3=sum(q["skin_m3"] for q in released) * 1e9,
        detached_pulp_mm3=sum(q["pulp_m3"] for q in released) * 1e9,
        peak_depth_mm=float(coords[:, 1].max() * 1000),
        tool_work_J=sim.tool_work,
    )
    if reference is not None:
        with np.load(reference) as ref:
            baseline = ref["measured_wrench"]
        assert len(baseline) == len(wrench)
        for group, ids in [("force_N", slice(0, 3)), ("torque_Nm", slice(3, 6))]:
            pred, actual = wrench[:, ids], baseline[:, ids]
            result[group] = dict(
                reduced_peak_control_mean=float(np.linalg.norm(pred, axis=1).max()),
                mpm_peak_control_mean=float(np.linalg.norm(actual, axis=1).max()),
                relative_l2=float(
                    np.linalg.norm(pred - actual) / np.linalg.norm(actual)
                ),
            )
        # Positive actuator work, using the same interval-average quadrature
        # for both wrenches at the 40 mm reference point.
        displacement = np.diff(origin + 0.04 * back, axis=0)
        angle = -np.diff(np.unwrap(np.arctan2(back[:, 1], back[:, 0])))
        twist = np.zeros_like(wrench)
        twist[:, [2, 1]] = displacement
        twist[:, 3] = angle
        result["work_from_interval_mean_J"] = {
            k: float(-np.sum(w * twist))
            for k, w in [("reduced", wrench), ("mpm", baseline)]
        }
    return result, wrench


def check_dynamics():
    from peeling_env.ribbon import advance_strip, solve_band

    # A well-conditioned SPD band system exercises both diagonals in the
    # factorization while the dense reference uses a different algorithm.
    n = 13
    matrix = (
        np.diag(np.full(n, 5.0))
        + np.diag(np.full(n - 1, -1.0), 1)
        + np.diag(np.full(n - 1, -1.0), -1)
        + np.diag(np.full(n - 2, 0.4), 2)
        + np.diag(np.full(n - 2, 0.4), -2)
    )
    rhs = np.arange(n * 2, dtype=float).reshape(n, 2) / 19.0
    fitted = solve_band(
        matrix.diagonal().copy(),
        np.r_[0.0, matrix.diagonal(-1)],
        np.r_[0.0, 0.0, matrix.diagonal(-2)],
        rhs.copy(),
    )
    np.testing.assert_allclose(fitted, np.linalg.solve(matrix, rhs), atol=1e-12)
    # Free strip in uniform gravity. A point touching the blade also exercises
    # action/reaction in both the tangential and normal directions.
    dt = 0.001
    gravity = np.array([0.0, -9.81])
    for contact in (False, True):
        count = 1 if contact else 6
        x = np.column_stack(
            [
                0.006 + np.arange(count) * 0.001,
                np.full(count, 0.00015 if contact else 0.1),
            ]
        )
        v = np.zeros_like(x)
        v[:, 0] = 0.10
        v0 = v.copy()
        mass = np.full(count, 1e-5)
        zeros = np.zeros(count)
        impulse, _, _, _ = advance_strip(
            x,
            v,
            mass,
            np.full(count, 0.0005),
            np.ones(count, dtype=bool),
            np.full(count, 0.001),
            np.full(count, 15000.0),
            np.full(count, 0.0004),
            zeros,
            -1,
            dt,
            np.zeros(2),
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.zeros(2),
            0.0,
            np.array([0.34, 0.11]),
            0.02,
            np.zeros((2, 2, 2)),
            np.full(2, 12.0),
            0.0005,
            zeros,
            -1.0,
            4,
            900.0,
        )
        residual = np.sum((v - v0 - dt * gravity) * mass[:, None], axis=0) + impulse
        np.testing.assert_allclose(residual, 0.0, atol=1e-12)
        if contact:
            assert impulse[1] < 0.0 and impulse[0] > 0.0
        else:
            np.testing.assert_allclose(v, v0 + dt * gravity, atol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_dynamics()
    sec = Section(exterior())
    base = Path("outputs/peeling")
    normal = base / "feed-50" / "cucumber"
    refs = {
        "0.75mm": base / "onset-central-7deg/depth_0p75mm.npz",
        "1.125mm": base / "onset-central-7deg/depth_1p125mm.npz",
        "1.5mm": normal / "motion.npz",
        "3.8mm": base / "thick/deep.npz",
    }
    results = {}
    for name, path in refs.items():
        matched = name == "1.5mm"
        results[name], w = replay(
            sec, path, normal / "trajectory.npz" if matched else None
        )
        if matched:
            from report import labels

            with np.load(path) as archive:
                spacing = float(archive["spacing"])
                xyz = archive["x"][0]
                events = archive["break_step"]
                endpoints = np.unique(
                    archive["edges"][(events > 0) & (events <= archive["phases"][0])]
                )
                lab = labels(archive, archive["phases"][0])
                free = lab != np.bincount(lab).argmax()
                results[name]["mpm_geometry"] = dict(
                    broken_link_endpoints_width_mm=float(
                        1000 * np.ptp(xyz[endpoints, 0])
                    ),
                    broken_link_endpoints_outside_6mm_fraction=float(
                        np.mean(np.abs(xyz[endpoints, 0]) > 0.003)
                    ),
                    detached_skin_mm3=float(
                        np.count_nonzero(archive["skin"] & free) * (spacing * 1000) ** 3
                    ),
                    detached_pulp_mm3=float(
                        np.count_nonzero(~archive["skin"] & free)
                        * (spacing * 1000) ** 3
                    ),
                )
            with np.load(normal / "trajectory.npz") as ref:
                np.savetxt(
                    args.out.with_suffix(".csv"),
                    np.column_stack([w, ref["measured_wrench"]]),
                    delimiter=",",
                    header="reduced_Fx,Fy,Fz,Mx,My,Mz,mpm_Fx,Fy,Fz,Mx,My,Mz",
                    comments="",
                )
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
