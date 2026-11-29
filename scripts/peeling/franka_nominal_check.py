"""Audit actual nominal-stroke poses, held geometry, and material left on the strip."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation
import trimesh

from fixture import clearance_check, outside_mesh
from whole_path import exterior
from peeling_env.physics import patch
from peeling_env.franka_nominal import NominalStroke
from franka_trial import ORIGIN, WORLD


def check_waypoints(data, meta, rest, skin, positions, pieces):
    grid = patch(0.00062, 0.0115, fruit="cucumber")[-1]
    flesh = meta["nominal_flesh_offset_mm"] / 1000
    plan = NominalStroke(
        grid, meta["nominal_depth_mm"] / 1000 - flesh, flesh, meta["nominal_pitch_deg"]
    )
    starts = data["action_measured_start_xyz_quat_xyzw"]
    times = data["sample_s"]
    near_lane = skin & (np.abs(rest[:, 0]) < 0.0025)
    reached = 0
    for t, start, phase, selected_z in zip(
        data["action_time_s"],
        starts,
        data["action_phase"],
        data["reference_material_z_m"],
        strict=True,
    ):
        if reached == len(plan.waypoints):
            assert phase == "withdraw"
            continue
        z = plan.waypoints[reached]
        k = np.argmin(abs(times - t))
        assert abs(times[k] - t) < 1e-7
        main = pieces[k] == np.argmax(np.bincount(pieces[k]))
        ahead = near_lane & main & (rest[:, 2] >= z - 0.004) & (rest[:, 2] <= z - 0.001)
        goal, rot = plan.reference(z)
        goal += np.median(positions[k, ahead] - rest[ahead], axis=0)
        distance = np.linalg.norm(goal - start[:3])
        angle = (rot * Rotation.from_quat(start[3:]).inv()).magnitude()
        if distance <= plan.reach_m and angle <= plan.reach_rad:
            reached += 1
        idx = min(reached, len(plan.waypoints) - 1)
        assert np.isclose(selected_z, plan.waypoints[idx], atol=1e-9, rtol=0)
        assert (phase == "withdraw") == (reached == len(plan.waypoints))
    return dict(total=len(plan.waypoints), reached=reached)


def audit(folder):
    meta = json.loads((folder / "result.json").read_text())
    rind_mm = meta["nominal_depth_mm"] - meta["nominal_flesh_offset_mm"]
    with np.load(folder / "trajectory.npz") as d:
        s, ts = d["signals"], d["sample_s"]
        rest, skin, final_ids = d["rest"], d["skin"], d["component_ids"]
        pos, pieces = d["particles"], d["sample_pieces"]
        arm = d["links"][:, list(d["body_names"]).index("Knife")]
        p = WORLD.inv().apply(arm[:, :3] - ORIGIN)
        body = np.argmax(np.bincount(final_ids))
        xyz, tissue, _, _, (x, z, h) = patch(0.001, 0.0115)
        np.testing.assert_allclose(xyz, rest, atol=1e-7)
        np.testing.assert_array_equal(skin, tissue)
        held = outside_mesh(
            exterior(),
            x[-1] + 0.0005,
            z[0] - 0.0005,
            z[-1] + 0.0005,
            xyz[:, 1].min() - 0.0005,
        )
        manager = trimesh.collision.CollisionManager()
        manager.add_object("HeldFruit", held)
        tool = trimesh.Trimesh(d["verts"], d["faces"], process=False)
        clearance = clearance_check(
            manager,
            tool,
            np.vstack([p[0], s[:, 4:7]]),
            np.vstack(
                [
                    (
                        WORLD.inv() * Rotation.from_quat(np.roll(arm[0, 3:], -1))
                    ).as_quat(),
                    s[:, -4:],
                ]
            ),
            np.arange(len(s) + 1),
        )
        gh = np.stack([h, *np.gradient(h, x, z)], axis=-1)
        roof = RegularGridInterpolator(
            (x, z), gh, bounds_error=False, fill_value=np.nan
        )
        rim = skin & (abs(rest[:, 0]) < 0.0025)
        phases = d["action_phase"]
        rows = []
        for k, (t, knife, current, labels) in enumerate(zip(ts, p, pos, pieces)):
            # Use only rind ahead of the measured edge on the main body. A
            # median accounts for translation, with accuracy limited by the 1 mm lattice.
            delta = np.zeros(3)
            for _ in range(3):
                zr = knife[2] - delta[2]
                ahead = (
                    rim
                    & (labels == np.argmax(np.bincount(labels)))
                    & (rest[:, 2] < zr - 0.0008)
                    & (rest[:, 2] > zr - 0.0048)
                )
                if ahead.any():
                    delta = np.median(current[ahead] - rest[ahead], axis=0)
            local = knife - delta
            height, sx, sz = roof(local[[0, 2]][None])[0]
            depth = (height - local[1]) / np.sqrt(1 + sx * sx + sz * sz)
            j = max(0, round(t / 0.002) - 1)
            phase = phases[min(len(phases) - 1, max(0, int(np.floor((t - 1e-7) * 10))))]
            rows.append(
                [
                    t,
                    phase,
                    -1000 * knife[2],
                    1000 * knife[1],
                    1000 * local[2],
                    1000 * depth,
                    1000 * depth - rind_mm,
                    float(np.linalg.norm(s[j, 7:10])) if k else 0,
                    int(d["sample_cut"][k]),
                ]
            )
        fields = [
            "time_s",
            "phase",
            "feed_coordinate_mm",
            "blade_height_mm",
            "rest_z_est_mm",
            "depth_est_mm",
            "flesh_depth_est_mm",
            "force_N",
            "any_broken",
        ]
        with (folder / "stroke.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)
        center = abs(rest[:, 0]) < 0.0005
        band = np.abs(rest[:, 2]) <= 0.00701
        candidates = [i for i in np.unique(final_ids[skin & band]) if i != body]
        chip = max(
            candidates, key=lambda i: np.sum((final_ids == i) & skin & band), default=-1
        )
        member = final_ids == chip
        center_rows = []
        for zz in np.unique(rest[band, 2]):
            ids = center & np.isclose(rest[:, 2], zz, atol=1e-7) & member
            center_rows.append(
                [
                    round(1000 * float(zz), 3),
                    int((ids & skin).sum()),
                    int((ids & ~skin).sum()),
                ]
            )
        plateau = [r for r in rows if abs(r[4]) <= 7 and r[1] != "withdraw"]
        valid = bool(member.any())
        result = dict(
            held_fruit=clearance,
            physical_feed_mm=float(1000 * (p[0, 2] - p[:, 2].min())),
            final_contact_force_N=float(np.linalg.norm(s[-1, 7:10])),
            final_edge_above_skin_mm=-float(rows[-1][5]),
            final_50ms_contact_free=bool(np.all(s[-25:, 7:10] == 0)),
            max_abs_lateral_position_mm=1000 * float(np.abs(s[:, 4]).max()),
            reference_exit_reached=bool(
                np.min(d["reference_material_z_m"]) <= -0.014 + 1e-6
            ),
            reached_exit_material_coordinate=bool(min(row[4] for row in rows) <= -13.0),
            first_cut_sample_s=next((float(r[0]) for r in rows if r[8]), None),
            main_strip_skin_points=int((member & skin).sum()),
            main_strip_flesh_points=int((member & ~skin).sum()),
            main_strip_rest_length_mm=float(np.ptp(rest[member, 2]) * 1000 + 1)
            if valid
            else 0.0,
            center_columns_z_mm_skin_flesh=center_rows,
            plateau_center_columns_with_strip_flesh=sum(
                row[2] > 0 for row in center_rows
            ),
            plateau_center_columns=len(center_rows),
            sampled_plateau_flesh_depth_range_mm=[
                float(min(r[6] for r in plateau)),
                float(max(r[6] for r in plateau)),
            ]
            if plateau
            else None,
            sampled_plateau_flesh_frames=int(sum(r[6] > 0 for r in plateau)),
            sampled_plateau_frames=len(plateau),
        )
        if meta.get("target_selection") == "ordered_waypoints":
            result["waypoints"] = check_waypoints(d, meta, rest, skin, pos, pieces)
        (folder / "audit.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("folder", type=Path)
    audit(a.parse_args().folder)
