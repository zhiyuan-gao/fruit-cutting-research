"""Cross-check an exported single-stroke replay against its material and torque logs."""

import csv
import json
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from material import dump


def read(case, name):
    return json.loads((case / name).read_text())


def compare_recorded_prefix(case, prefix, regular_substeps):
    source = (case / prefix["parent"]).resolve()
    step = prefix["step"]
    for file, fields, count in [
        ("controls.npz", ["executed_trace", "vertical_correction_m"], step + 1),
        ("joint-torques.npz", ["q_rad", "qd_rad_s"], step + 1),
        ("joint-torques.npz", ["commanded_Nm", "applied_Nm", "measured_projected_Nm"], step),
    ]:
        with np.load(source / file) as old, np.load(case / file) as new:
            if file == "controls.npz" and "target_quat_xyzw" in old:
                fields = [*fields, "target_quat_xyzw", "planned_xyz_m"]
            for key in fields:
                np.testing.assert_array_equal(old[key][:count], new[key][:count])
    with np.load(source / "rollout.npz") as old, np.load(case / "rollout.npz") as new:
        # A pause can land between the 50 Hz material frames. Its terminal
        # preview remains in the checkpoint, outside the regular resumed stream.
        mask = (old["idx"] <= step) & ((old["idx"] % 10 == 0) | np.isin(old["idx"], new["idx"]))
        frames = int(mask.sum())
        for key in ["idx", "particles", "sample_pieces"]:
            np.testing.assert_array_equal(old[key][mask], new[key][:frames])
        a, b = old["break_tick"], new["break_tick"]
        end = step * regular_substeps
        np.testing.assert_array_equal(np.where(a <= end, a, 0), np.where(b <= end, b, 0))
    return dict(control_intervals=step, material_frames=frames, bit_exact=True)


@njit(cache=True)
def shared_nodes_of_intact_bonds(edges, broken, original, actual):
    checked = 0
    for pair in range(len(edges)):
        if broken[pair] != 0:
            continue
        a, b = edges[pair]
        j, k = 0, 0
        while j < 27 and k < 27:
            left, right = original[a, j], original[b, k]
            if left == right:
                if actual[a, j] != actual[b, k]:
                    raise ValueError("An intact bond uses separate grid nodes")
                checked += 1
            if left <= right:
                j += 1
            if right <= left:
                k += 1
    return checked


def verify(case, *, physics_only=False, check_restart=True):
    cfg = read(case, "config.json")
    result = read(case, "result.json")
    video = None if physics_only else read(case, "video-check.json")
    mesh = read(case, "opening-audit.json")
    quality = read(case, "peel-quality.json")
    summary = read(case, "stroke-summary.json")
    clock = read(case, "clock-history.json")
    assert result["status"] == "complete" and result["blade_clearance_confirmed"]
    assert result["min_J"] > 0
    if cfg["stroke_id"] == 1:
        assert result["pulp_entry"] is not None
    assert mesh["frames"] == quality["frame_count"]
    if video is not None:
        assert video["frames"] == mesh["frames"]
        np.testing.assert_allclose(video["last_sim_s"], result["valid_sim_s"], rtol=0, atol=1e-10)
    assert not any(v["frames_over_threshold"] for v in mesh["all_frames"].values())
    assert quality["intact_skin_neighbor_audit"]["first_time_over_5x_spacing_s"] is None
    with np.load(case / "stroke.npz") as s, np.load(case / "material-end.npz") as m:
        rest, edges, skin = s["rest"], s["edges"], s["skin"]
        final_positions = m["x"]
        cut = m["broken"] > 0
        alive = edges[~cut]
        g = coo_matrix((np.ones(len(alive), bool), alive.T), shape=(len(rest), len(rest)))
        _, labels = connected_components(g, directed=False)
        core = np.bincount(labels).argmax()
        spans = [
            1000 * float(np.ptp(rest[(labels == k) & skin, 2]))
            for k in np.unique(labels[skin])
            if k != core
        ]
    with np.load(case / "cleanup.npz") as cleanup, np.load(case / "lineage.npz") as lineage:
        retained_tethers = len(cleanup["magic_edge_ids"])
        tether_edges = edges[np.isin(lineage["eids"], cleanup["magic_edge_ids"])]
        tether_lengths = (
            np.linalg.norm(
                final_positions[tether_edges[:, 0]] - final_positions[tether_edges[:, 1]], axis=1
            )
            * 1000
        ).tolist()
        cleaned_flap = skin & np.isin(lineage["pids"], cleanup["magic_particle_ids"])
        cleaned_span = 1000 * float(np.ptp(rest[cleaned_flap, 2])) if cleaned_flap.any() else 0.0
    with np.load(case / "rollout.npz") as r, np.load(case / "joint-torques.npz") as joint:
        assert np.array_equal(cut, r["break_tick"] > 0)
        np.testing.assert_allclose(
            joint["time_s"][r["idx"]], r["idx"] * cfg["control_s"], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(joint["time_s"][1:], joint["interval_end_s"])
        assert joint["applied_Nm"].shape == (result["completed_intervals"], 4, 7)
        assert np.isfinite(joint["commanded_Nm"]).all() and np.isfinite(joint["applied_Nm"]).all()
        from panda import Panda
        from scipy.spatial.transform import Rotation
        robot = Panda(case.parent / "reference.npz")
        tool = joint["links"][:, joint["body_names"].tolist().index("Knife")]
        fk = np.stack([robot.forward(q)[-1] @ robot.tool for q in joint["q_rad"]])
        fk_mm = 1000 * np.linalg.norm(fk[:, :3, 3] - tool[:, :3], axis=1).max()
        fk_rad = (Rotation.from_matrix(fk[:, :3, :3]).inv() *
                  Rotation.from_quat(np.roll(tool[:, 3:], -1, axis=1))).magnitude().max()
        if fk_mm > 0.01 or fk_rad > 1e-4:
            raise ValueError(f"Measured joints disagree with recorded blade pose: {fk_mm} mm, {fk_rad} rad")
        # The longest bridge in the original first stroke, identified in original particle coordinates.
        old_pair = None
        if cfg["stroke_id"] == 1 and cfg.get("cucumber_id") == "cucumber-001" and cfg.get("fruit") == "cucumber":
            with np.load(case / "lineage.npz") as lineage:
                match = np.all(np.sort(lineage["pids"][edges], axis=1) == [50848, 50976], axis=1)
            (bridge,) = np.flatnonzero(match)
            idx = r["idx"]
            tick = int(r["break_tick"][bridge])
            keep = (idx * cfg["substeps_per_interval"] < tick) if tick else np.ones(len(idx), bool)
            x = r["particles"][:, edges[bridge]]
            old_pair = dict(
                original_ids=[50848, 50976],
                cut_at_s=tick * cfg["dt_s"] if tick else None,
                max_mm_while_intact=1000
                * float(np.max(np.linalg.norm(x[keep, 1] - x[keep, 0], axis=1))),
            )
    checks = []
    with np.load(case / "initial.npz") as initial:
        original = initial["index"]
    for state in sorted((case / "clock-attempts").glob("*/data/state-*.npz")):
        with np.load(state) as ck:
            checked = shared_nodes_of_intact_bonds(edges, ck["broken"], original, ck["index"])
            checks.append(
                dict(checkpoint=str(state.relative_to(case)), shared_nodes_checked=int(checked))
            )
    assert checks
    peaks = []
    for path in (case / "clock-attempts").glob("*/data/physics-resources.csv"):
        with path.open() as f:
            peaks.extend(float(row["pid_vram_MiB"]) for row in csv.DictReader(f) if row["pid_vram_MiB"])
    report = dict(
        simulated_s=result["valid_sim_s"],
        particles=cfg["particles"],
        spacing_mm=cfg["spacing_mm"],
        frames=mesh["frames"],
        solver_s=result["solver_s"],
        physics_wall_s=clock["total_process_s"],
        peak_gpu_memory_MiB=max(peaks, default=None),
        minimum_J=result["min_J"],
        peak_velocity_ratio=summary["peak_velocity_ratio"],
        peak_force_N=result["peak_force_N"],
        motor_saturation_fraction=summary["motor_saturation_fraction"],
        natural_detached_middle_cm2=summary["removed_without_magic_central_cm2"],
        cleanup_detached_middle_cm2=summary["removed_after_tether_release_central_cm2"],
        longest_natural_strip_axial_span_mm=max(spans, default=0.0),
        logged_cleanup_flap_axial_span_mm=cleaned_span,
        longest_rind_extent_including_one_spacing_mm=summary["longest_connected_removed_rind_mm"],
        cleanup_tether_count=retained_tethers,
        final_tether_lengths_mm=tether_lengths,
        all_frames=mesh["all_frames"],
        previous_worst_bond=old_pair,
        max_fk_error_mm=float(fk_mm), max_fk_error_deg=float(np.rad2deg(fk_rad)),
        checkpoint_checks=checks,
        clock_attempts=clock["attempts"],
    )
    physics_file = (case / "result.json").resolve().with_name("physx-version.json")
    physics_version = json.loads(physics_file.read_text())["isaac_sim"] if physics_file.exists() else None
    backend = result.get("mpm_backend", "taichi")
    report["software"] = {f"material_{backend}": version("warp-lang" if backend == "warp" else backend),
                          "robot_isaac_physx": physics_version}
    if not physics_only:
        renderer, rgbd = read(case, "renderer.json"), read(case, "rgbd-renderer.json")
        assert renderer["isaac_sim"].startswith("6.1.")
        if physics_version is not None:
            assert renderer["isaac_sim"] == physics_version
        assert renderer["frames"] == video["frames"]
        assert rgbd["isaac_sim"] == renderer["isaac_sim"] and rgbd["frames"] == read(case, "training.json")["camera_frames"]
        report["software"]["isaac_rtx_renderer"] = renderer["isaac_sim"]
    if check_restart and cfg["stroke_id"] == 1 and not (case / "clock-restart-check.json").exists():
        from check_clock_restart import check

        check(case)
    if (case / "prefix-source.json").is_file():
        report["reused_prefix"] = compare_recorded_prefix(
            case, read(case, "prefix-source.json"), cfg["substeps_per_interval"]
        )
    dump(case / ("physics-validation.json" if physics_only else "validation.json"), report)
    from recording_audit import audit

    audit(case, physics_only=physics_only)
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
