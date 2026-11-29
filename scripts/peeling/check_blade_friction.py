"""Compare a free cucumber peel patch on a flat blade face with inclined-plane motion."""

import argparse
import json

import numpy as np
import trimesh
import warp as wp

from peeling_env.fruit import DEFAULT_PROFILE, peeling_material
from peeling_env.material_response import time_settings
from peeling_env.physics import ReferenceCut, SingleStroke, check_blade_friction


def incline(
    angle_deg,
    blade_friction,
    damping_ratio=0.0,
    drop_height_m=0.0,
    tilt_from_rest=False,
):
    static, sliding = check_blade_friction(blade_friction)
    spacing = SingleStroke.spacing
    material = peeling_material("cucumber", DEFAULT_PROFILE)
    numerics = time_settings(material, spacing)
    dt = numerics["dt_s"]
    hold = round(0.040 / dt)
    # For a first-slip test, establish normal support before slowly tilting the face.
    tilt_block = round(0.002 / dt)
    warmup = tilt_block * 11 if tilt_from_rest else 0
    steps = warmup + hold
    # Work in blade coordinates. Gravity has components into and along the top face.
    angle = np.deg2rad(angle_deg)
    g_normal, g_slope = 9.81 * np.cos(angle), 9.81 * np.sin(angle)
    coordinates = np.meshgrid(
        np.arange(4) - 1.5, np.arange(2) + 0.5, np.arange(8) - 3.5, indexing="ij"
    )
    rest = spacing * np.column_stack([coord.ravel() for coord in coordinates])
    rest[:, 1] += drop_height_m
    slab = trimesh.creation.box(extents=(0.024, 0.002, 0.040))
    slab.apply_translation((0, -0.001, 0))
    edge = np.array([[-0.012, 0, -0.020], [0.012, 0, -0.020]])
    poses = (np.zeros((steps + 1, 3)), np.tile([0, 0, 0, 1], (steps + 1, 1)))
    # Zero actions keep all reference nodes free and the blade at rest.
    model = ReferenceCut(
        (slab.vertices, slab.faces, edge),
        rest,
        spacing,
        numerics["grid_m"],
        material["Peel"],
        np.zeros((steps, 4)),
        dt,
        keff=0,
        friction=sliding,
        static_friction=static,
        blade_damping_ratio=damping_ratio,
        cut=False,
        wrist=(0, 0, 0),
        anchor_y=0,
        blademaster=True,
        motion=poses,
        normal_scale=numerics["normal_scale"],
        gamma_k=numerics["gamma_k"],
    )
    batch = 16
    if tilt_from_rest:
        for current in np.linspace(0, angle, 11):
            model.run.gravity = wp.vec3(
                0, -9.81 * np.cos(current), 9.81 * np.sin(current)
            )
            model.execute(tilt_block, [])
    start = model.p.x.numpy().astype(float) if warmup else rest
    model.run.gravity = wp.vec3(0, -g_normal, g_slope)
    with wp.ScopedCapture(device=model.device) as cap:
        for _ in range(batch):
            model.substep()
    repeats, tail = divmod(hold, batch)
    ticks, heights = [0], [rest[:, 1].mean()]
    for i in range(1, repeats + 1):
        wp.capture_launch(cap.graph)
        if drop_height_m and i % 10 == 0:
            ticks.append(i * batch)
            heights.append(model.p.x.numpy()[:, 1].mean(dtype=float))
    for _ in range(tail):
        model.substep()
    shift = (model.p.x.numpy() - start).mean(axis=0)
    expected_acceleration = (
        0 if g_slope <= static * g_normal else g_slope - sliding * g_normal
    )
    row = dict(
        angle_deg=angle_deg,
        static=static,
        sliding=sliding,
        duration_ms=hold * dt * 1000,
        tilt_preparation_ms=warmup * dt * 1000,
        preparation_downslope_mm=float((start - rest)[:, 2].mean() * 1000),
        downslope_mm=shift[2] * 1000,
        normal_mm=shift[1] * 1000,
        ideal_downslope_mm=500 * expected_acceleration * (hold * dt) ** 2,
        min_J=float(model.log.min_j.numpy().min()),
        blade_damping_ratio=damping_ratio,
        blade_dashpot_predictor_work_J=float(
            model.log.blade_dashpot_work.numpy().sum(dtype=float)
        ),
    )
    if drop_height_m:
        contact = np.flatnonzero(model.log.force_impulse.numpy()[:, 1])
        first_touch = int(contact[0])
        times = np.asarray(ticks) * dt
        y = np.asarray(heights)
        airborne = np.asarray(ticks) < first_touch
        # Maximum rise above any previously sampled post-impact height.
        after = y[~airborne]
        row.update(
            first_contact_ms=first_touch * dt * 1000,
            free_fall_accel_m_s2=float(
                -2 * np.polyfit(times[airborne], y[airborne], 2)[0]
            ),
            rebound_mm=float((after - np.minimum.accumulate(after)).max() * 1000),
        )
    return row


def check_inclines():
    rows = [
        incline(angle, mu)
        for angle, mu in (
            (10, (0.03, 0.03)),
            (10, (0.50, 0.50)),
            (35, (0.50, 0.50)),
            (35, (0.50, 0.30)),
        )
    ]
    rows.extend(
        incline(angle, (0.34, 0.11), ratio, tilt_from_rest=(angle == 10))
        for ratio in (0.0, 1.0)
        for angle in (10, 35)
    )
    print(json.dumps(rows, indent=2, allow_nan=False))
    for row in rows:
        assert row["min_J"] > 0 and abs(row["normal_mm"]) < 0.1, row
        np.testing.assert_allclose(
            row["downslope_mm"], row["ideal_downslope_mm"], atol=0.1, rtol=0.1
        )


def check_rebound():
    drops = [incline(0, (0.34, 0.11), ratio, 0.001) for ratio in (0.0, 1.0)]
    print(json.dumps(drops, indent=2, allow_nan=False))
    for row in drops:
        assert row["min_J"] > 0, row
        np.testing.assert_allclose(row["free_fall_accel_m_s2"], 9.81, atol=0.05)
    assert drops[0]["blade_dashpot_predictor_work_J"] == 0
    assert drops[1]["blade_dashpot_predictor_work_J"] > 0
    assert drops[1]["rebound_mm"] < drops[0]["rebound_mm"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "case", nargs="?", choices=("all", "rebound", "inclines"), default="all"
    )
    case = p.parse_args().case
    wp.init()
    if case in ("all", "rebound"):
        check_rebound()
    if case in ("all", "inclines"):
        check_inclines()
