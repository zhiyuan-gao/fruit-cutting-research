"""Summarize a completed stroke and its transition from the preceding fruit state."""

import csv
import json
import numpy as np
from material import dump


def audit(case, *, physics_only=False):
    def read(name):
        return json.loads((case / name).read_text())

    summary = read("stroke-summary.json")
    result = read("result.json")
    quality = read("peel-quality.json")
    if read("config.json").get(
        "detached_support"
    ) and "largest_naturally_detached_rind_piece" not in (quality.get("detached_support") or {}):
        from peel_quality import measure

        measure(case)
        quality = read("peel-quality.json")
    video = {} if physics_only else read("video-check.json")
    opening = read("opening-audit.json")
    clock = read("clock-history.json")
    from geometry import blade_contact_span_mm, planned_cut_span_mm, planned_crossings

    planned_span = planned_cut_span_mm(case)
    config = read("config.json")
    withdrawal = config.get("early_withdrawal")
    with np.load(case / "controls.npz") as controls:
        unjam = None
        if "unjam" in controls:
            log = controls["unjam"]
            active = log[:, 0] > 0
            starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
            unjam = dict(
                trigger_s=controls["executed_trace"][starts, 0].tolist(),
                max_extra_depth_command_mm=float(log[:, 3].max() * 1000),
                max_shallower_command_mm=float(-log[:, 3].min() * 1000),
            )
        tilt_relief = controls["rake_relief_deg"] if "rake_relief_deg" in controls else np.zeros(1)
        edge_contact_fraction = longest_gap = None
        cutting_travel = blade_contact_span_mm(controls)
        original_exit_z = withdrawal.get("original_exit_z_m") if withdrawal else planned_crossings(case)[1]
        measured_shortfall_mm = (1000 * (controls["executed_trace"][:, 3].min() - original_exit_z) if original_exit_z is not None else None)
        if "active_edge_pulp_contacts" in controls:
            peel = controls["phase"] == "peel"
            touch = controls["active_edge_pulp_contacts"] > 0
            if np.any(peel):
                edge_contact_fraction = float(touch[peel].mean())
                missing = np.r_[False, peel & ~touch, False].astype(int)
                starts, ends = (
                    np.flatnonzero(np.diff(missing) == 1),
                    np.flatnonzero(np.diff(missing) == -1),
                )
                dt = read("config.json")["control_s"]
                longest_gap = float(np.max(ends - starts, initial=0) * dt)
    assert (
        result["status"] == "complete"
        and result["min_J"] > 0
        and result["blade_clearance_confirmed"]
    )
    assert opening["frames"] == quality["frame_count"]
    if not physics_only:
        assert video["frames"] == opening["frames"]
        np.testing.assert_allclose(video["last_sim_s"], result["valid_sim_s"], rtol=0, atol=1e-10)
    with np.load(case / "joint-torques.npz") as joint:
        channels = ["commanded_Nm", "applied_Nm", "measured_projected_Nm"]
        shape = (result["completed_intervals"], 4, 7)
        for key in channels:
            assert joint[key].shape == shape and np.isfinite(joint[key]).all(), key
        np.testing.assert_array_equal(
            joint["applied_Nm"],
            np.clip(
                joint["commanded_Nm"],
                -joint["effort_limits_Nm"],
                joint["effort_limits_Nm"],
            ).astype("f"),
        )
        torque_peak = {key: np.max(abs(joint[key]), axis=(0, 1)).tolist() for key in channels}
        from panda import Panda
        from posture import collision_checker

        reference = case.parent / "reference.npz"
        with np.load(reference) as ref, np.load(case / "rollout.npz") as rollout:
            check_collision = collision_checker(Panda(reference), case, ref)
            clearance = check_collision(joint["q_rad"][rollout["idx"]], stop_below=0.0)
    transition = None
    if summary["stroke_id"] > 1:
        previous = case.parent.parent / f"stroke-{summary['stroke_id'] - 1:03d}" / "data"
        with (
            np.load(previous / "lineage.npz") as old,
            np.load(previous / "cleanup.npz") as clean,
            np.load(case / "lineage.npz") as live,
        ):
            keep = clean["keep"]
            np.testing.assert_array_equal(old["pids"][keep], live["pids"])
            material_name = read("config.json").get("parent_material", "material-end.npz")
            material_path = previous / material_name
            from scipy.spatial.transform import Rotation

            rotation = Rotation.from_euler("z", float(live["angle"] - old["angle"]))
            q = rotation.as_matrix()
            with (
                np.load(material_path) as settled,
                np.load(case / "material-start.npz") as start,
            ):
                x = rotation.apply(settled["x"][keep] - old["translation"]) + live["translation"]
                np.testing.assert_allclose(start["x"], x, rtol=2e-6, atol=1e-7)
                np.testing.assert_allclose(
                    start["v"], rotation.apply(settled["v"][keep]), rtol=2e-6, atol=1e-7
                )
                np.testing.assert_allclose(
                    start["F"], q @ settled["F"][keep] @ q.T, rtol=2e-6, atol=1e-7
                )
            if material_name == "transition/material-end.npz":
                transition = json.loads((material_path.parent / "audit.json").read_text())
        before = json.loads((previous / "stroke-summary.json").read_text())
        assert np.isclose(
            summary["coverage_middle_before"],
            before["coverage_middle"],
            rtol=0,
            atol=1e-12,
        )
    rejected_wall = {}
    diagnostics = case.parent.parent / "diagnostics"
    for history in sorted(diagnostics.glob(case.parent.name + "-*/data/clock-history.json")):
        rejected_wall[history.parent.parent.name] = json.loads(history.read_text())[
            "total_process_s"
        ]
    peaks = []
    for source in (case / "clock-attempts").glob("*/data/physics-resources.csv"):
        with source.open() as stream:
            peaks.extend(float(r["pid_vram_MiB"]) for r in csv.DictReader(stream) if r["pid_vram_MiB"])
    with np.load(case / "cleanup.npz") as cleanup:
        released_tethers = int(len(cleanup["magic_edge_ids"]))
    report = dict(
        stroke=summary["stroke_id"],
        particles=summary["start_particles"],
        frame_count=quality["frame_count"],
        action_s=result["valid_sim_s"],
        nominal_surface_crossing_span_mm=planned_span,
        original_planned_span_mm=withdrawal["original_planned_span_mm"]
        if withdrawal
        else planned_span,
        executed_blade_contact_span_mm=cutting_travel,
        early_withdrawal=withdrawal,
        reached_original_axial_endpoint=bool(measured_shortfall_mm <= 0) if measured_shortfall_mm is not None else None,
        original_axial_endpoint_shortfall_mm=max(0.0, float(measured_shortfall_mm)) if measured_shortfall_mm is not None else None,
        unjam=unjam,
        removed_pulp_rest_cm3=summary.get("removed_pulp_rest_cm3"),
        route_screen=read("route-screen.json") if (case / "route-screen.json").is_file() else None,
        maximum_rake_relief_deg=float(np.max(tilt_relief)),
        steady_cut_fraction_with_pulp_at_edge=edge_contact_fraction,
        longest_steady_cut_without_edge_pulp_s=longest_gap,
        physics_wall_s=clock["total_process_s"],
        rejected_route_physics_s=rejected_wall,
        total_new_physics_wall_s=clock["total_process_s"] + sum(rejected_wall.values()),
        reused_prefix_solver_s=(clock.get("prefix") or {}).get("source_solver_s", 0.0),
        retained_solver_s=result["solver_s"],
        physical_steps=result["physics_steps"],
        peak_process_vram_MiB=max(peaks, default=None),
        render_wall_s=video.get("render_pipeline_s"),
        torque_peak_abs_Nm=torque_peak,
        sampled_arm_clearance_mm=1000 * clearance,
        peak_velocity_ratio=summary["peak_velocity_ratio"],
        velocity_controller_on_final_branch=read("velocity-controller.json")
        if (case / "velocity-controller.json").is_file()
        else None,
        min_J=result["min_J"],
        longest_removed_rind_mm=summary["longest_connected_removed_rind_mm"],
        longest_strip_fraction_of_planned_span=summary["longest_connected_removed_rind_mm"]
        / planned_span,
        tether_count=released_tethers,
        natural_area_cm2=summary["removed_without_magic_central_cm2"],
        cleanup_area_cm2=summary["removed_after_tether_release_central_cm2"],
        removed_share_of_moved_rind=quality["fraction_of_moved_rind_removed_including_cleanup"],
        interstroke_wait=transition,
        middle_coverage=summary["coverage_middle"],
        whole_coverage=summary["coverage_whole"],
        motor_saturation_fraction=summary["motor_saturation_fraction"],
        opening=opening["all_frames"],
        over_stretch_s=quality["intact_skin_neighbor_audit"]["first_time_over_5x_spacing_s"],
        detached_support=quality.get("detached_support"),
    )
    flags = []
    warnings = []
    if report["detached_support"] and report["detached_support"]["maximum_penetration_mm"] > 0.5:
        warnings.append("Detached material overlaps the sampled support height map by more than 0.5 mm")
    if (
        report["detached_support"]
        and report["detached_support"].get("maximum_penetration_of_lifted_attached_tissue_mm", 0.0)
        > read("config.json")["spacing_mm"]
    ):
        flags.append(
            "lifted tissue still attached to the fruit penetrated the support by more than a particle spacing"
        )
    if clearance < 0:
        flags.append("sampled robot collision hulls overlap")
    if report["over_stretch_s"] is not None or any(
        v["frames_over_threshold"] for v in report["opening"].values()
    ):
        flags.append("stretched rind or mesh edges")
    if report["peak_velocity_ratio"] > 1.01:
        flags.append("Panda joint velocity above the rated limit by more than 1%")
    if (report["removed_share_of_moved_rind"] or 0.0) <= 0.5 or summary[
        "this_stroke_central_cm2"
    ] <= 0:
        flags.append("most displaced rind was still attached after admissible tether cleanup")
    report.update(accepted=not flags, review_flags=flags, quality_warnings=warnings)
    dump(case / ("physics-audit.json" if physics_only else "recording-audit.json"), report)
    if flags:
        raise RuntimeError(f"Stroke {report['stroke']} failed recording checks: {', '.join(flags)}")
    if physics_only:
        return report
    output = case.parent.parent
    records = []
    for path in sorted(output.glob("stroke-*/data/recording-audit.json")):
        row = json.loads(path.read_text())
        first_checked = row["stroke"] != 1 or (path.parent / "validation.json").exists()
        if row.get("accepted") and first_checked:
            meta = path.parent / "training.json"
            ready = meta.exists() and json.loads(meta.read_text()).get("status") == "ready"
            records.append(
                dict(
                    stroke=row["stroke"],
                    data=str(path.parent.relative_to(output)),
                    video=str((path.parent / "demo.mp4").relative_to(output)),
                    joint_torques=str((path.parent / "joint-torques.npz").relative_to(output)),
                    audit=str(path.relative_to(output)),
                    action_s=row["action_s"],
                    training=str((path.parent / "training.npz").relative_to(output)) if ready else None,
                    rgbd=str((path.parent / "rgbd.npz").relative_to(output)) if (path.parent / "rgbd.npz").exists() else None,
                    removed_pulp_rest_cm3=row.get("removed_pulp_rest_cm3"),
                    unjam=row.get("unjam"),
                    early_withdrawal=bool(row.get("early_withdrawal")),
                    original_planned_span_mm=row.get("original_planned_span_mm"),
                    nominal_surface_crossing_span_mm=row.get("nominal_surface_crossing_span_mm"),
                    executed_blade_contact_span_mm=row.get("executed_blade_contact_span_mm"),
                    particles=row["particles"],
                    frame_count=row["frame_count"],
                    render_wall_s=row.get("render_wall_s"),
                    motor_saturation_fraction=row["motor_saturation_fraction"],
                    peak_velocity_ratio=row["peak_velocity_ratio"],
                    residual_tethers=row.get("tether_count"),
                    free_particles_over_1m=(row.get("detached_support") or {}).get(
                        "free_particles_over_1m_from_rest"
                    ),
                    retained_solver_s=row.get("retained_solver_s"),
                    new_physics_process_wall_s=row.get(
                        "total_new_physics_wall_s", row["physics_wall_s"]
                    ),
                    peak_process_vram_MiB=row["peak_process_vram_MiB"],
                    longest_removed_rind_mm=row["longest_removed_rind_mm"],
                    natural_area_cm2=row["natural_area_cm2"],
                    cleanup_area_cm2=row["cleanup_area_cm2"],
                    middle_coverage=row["middle_coverage"],
                    whole_coverage=row["whole_coverage"],
                )
            )
            if row.get("quality_warnings"):
                records[-1]["quality_warnings"] = row["quality_warnings"]
    index = dict(cucumber_id=config["cucumber_id"], middle_target=0.8, strokes=records)
    alternatives = output / "alternative-demos.json"
    if alternatives.is_file():
        index["alternate_strokes"] = json.loads(alternatives.read_text())
    dump(output / "dataset.json", index)
    return report
