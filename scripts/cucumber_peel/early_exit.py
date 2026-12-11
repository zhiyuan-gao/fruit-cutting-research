"""Use the measured state of a stalled cut to plan and simulate a local withdrawal."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import planned_cut_span_mm, planned_crossings
from material import dump, removed_mask
from panda import Panda
from posture import collision_checker
from withdraw import extended


def build(case, attempt, destination, final_case, archived_case):
    """Keep the original approach and peel up to a real checkpoint, then lift the knife."""
    config = json.loads((case / "config.json").read_text())
    active = json.loads((attempt / "config.json").read_text())
    for key in (
        "balance_rake",
        "flatten_under_load",
        "limit_tracking_from_s",
        "withdrawal_rate_factor",
    ):
        if key in active:
            config[key] = active[key]
    result = json.loads((attempt / "result.json").read_text())
    mechanical = "mechanical feed" in str(result.get("failure"))
    unstable = (
        result.get("failure_kind") == "material_inversion" and active.get("native_factor") == 4
    )
    if config.get("early_withdrawal") or not (mechanical or unstable):
        return False
    reason = "mechanical_stall"
    local_distance = None
    with np.load(attempt / "controls.npz") as controls:
        phase = controls["phase"][-1]
        if phase not in ("peel", "exit"):
            return False
        if unstable:
            reason = "material_inversion_during_planned_exit"
            if phase == "peel":
                # Only a local failure at the working edge can motivate an early exit.
                # A remote inversion would not be fixed by moving the planned endpoint.
                with (
                    np.load(attempt / "inverted-particles.npz") as bad,
                    np.load(case / "stroke.npz") as cut,
                ):
                    tip = controls["executed_trace"][-1]
                    local = Rotation.from_quat(tip[4:]).inv().apply(bad["position"] - tip[1:4])
                    edge = cut["edge"]
                    x = np.clip(local[:, 0], edge[0, 0], edge[-1, 0])
                    closest = np.c_[
                        x,
                        np.interp(x, edge[:, 0], edge[:, 1]),
                        np.interp(x, edge[:, 0], edge[:, 2]),
                    ]
                    local_distance = 1000 * float(np.max(np.linalg.norm(local - closest, axis=1)))
                if local_distance > 2 * config["spacing_mm"]:
                    return False
                reason = "repeated_material_inversion_at_cutting_edge"
        from adaptive_stroke import checkpoint

        peeling = np.flatnonzero(controls["phase"] == "peel")
        if not len(peeling):
            return False
        source, step = checkpoint(attempt, int(peeling[-1]))
        if not step or controls["phase"][step] != "peel":
            return False
        anchor = int(np.ceil(controls["nominal_sample"][: step + 1].max()))
        stalled_z = float(controls["executed_trace"][-1, 3])
        retained_z = float(controls["executed_trace"][step, 3])

    state = source / f"state-{step}.npz"
    _, strip, _ = removed_mask(case, state_file=state)
    with np.load(case / "stroke.npz") as s:
        stroke = dict(s)
    # A few isolated splinters do not justify cutting short the original route.
    if strip["longest_connected_removed_rind_mm"] < 1000 * np.ptp(stroke["verts"][:, 2]):
        return False
    with np.load(case / "plan.npz") as p, np.load(case.parent / "reference.npz") as r:
        plan, ref = dict(p), dict(r)
    if plan["phase"][anchor] != "peel" or plan["depth_m"][anchor] <= 0:
        return False
    for key in ("time_s", "xyz_m", "quat_xyzw", "phase", "depth_m"):
        plan[key] = plan[key][: anchor + 1]
    ref.update(time_s=ref["time_s"][: anchor + 1], q=ref["q"][: anchor + 1])
    stroke.update(trace=stroke["trace"][: anchor + 1], phase=plan["phase"])
    destination.mkdir(parents=True)
    for name in ("lineage.npz", "initial.npz"):
        os.link(case / name, destination / name)
    if (case / "surface.npz").is_file():
        os.link(case / "surface.npz", destination / "surface.npz")
    if (case.parent / "shell-check.json").is_file():
        os.link(case.parent / "shell-check.json", destination.parent / "shell-check.json")
    if (case / "material-start.npz").is_file():
        os.link(case / "material-start.npz", destination / "material-start.npz")
    if (case / "kitchen-heights.npz").is_file():
        os.link(case / "kitchen-heights.npz", destination / "kitchen-heights.npz")
    if (case / "route-screen.json").is_file():
        os.link(case / "route-screen.json", destination / "route-screen.json")
    if (case.parent / "reference.json").exists():
        os.link(case.parent / "reference.json", destination.parent / "reference.json")
    for path, data in (
        (destination / "plan.npz", plan),
        (destination.parent / "reference.npz", ref),
        (destination / "stroke.npz", stroke),
    ):
        np.savez_compressed(path, **data)
    config.pop("nominal_exit_s", None)
    dump(destination / "config.json", config)
    try:
        extended(destination)
    except ValueError as exc:
        if str(exc) != "withdrawal joint range":
            raise
        return False
    config = json.loads((destination / "config.json").read_text())
    with np.load(destination / "plan.npz") as p, np.load(destination.parent / "reference.npz") as r:
        crossing = np.flatnonzero((p["depth_m"][:-1] > 0) & (p["depth_m"][1:] <= 0))
        if not len(crossing):
            return False
        config["timed_lift_from_s"] = float(plan["time_s"][-1])
        config["nominal_exit_s"] = float(p["time_s"][crossing[-1] + 1])
        clearance = collision_checker(Panda(destination.parent / "reference.npz"), destination, r)(
            r["q"][anchor::5]
        )
        config["nominal_speed_ratio"] = float(
            np.max(abs(np.diff(r["q"], axis=0)) / (config["control_s"] * r["q_limits"]))
        )
    if clearance < 0.002:
        return False
    with np.load(state) as ck:
        elapsed = float(ck["solver_elapsed_s"])
    config.update(
        early_withdrawal=dict(
            reason=reason,
            furthest_inverted_point_from_edge_mm=local_distance,
            original_planned_span_mm=planned_cut_span_mm(case),
            original_exit_z_m=planned_crossings(case)[1],
            interruption_time_s=result["valid_sim_s"],
            interruption_z_m=stalled_z,
            withdrawal_checkpoint_s=step * config["control_s"],
            withdrawal_checkpoint_z_m=retained_z,
            connected_strip_at_checkpoint_mm=strip["longest_connected_removed_rind_mm"],
            nominal_withdrawal_clearance_mm=clearance * 1000,
        ),
        axial_mm=planned_cut_span_mm(destination),
        timed_exit_lift=True,
        tangent_exit=True,
    )
    dump(destination / "config.json", config)
    manifest = case.parent / "derived-inputs.json"
    if manifest.is_file():
        from prepare import sha

        original = json.loads(manifest.read_text())
        if "sha256" in original:
            original["sha256"] = {k: sha(destination / k) for k in original["sha256"]}
        dump(destination.parent / manifest.name, dict(original,
            withdrawal_source=os.path.relpath(archived_case, final_case.parent),
        ))
    if source.is_relative_to(case.parent):
        source = archived_case / source.relative_to(case.parent)
    dump(
        destination / "prefix-source.json",
        dict(
            parent=os.path.relpath(source, final_case),
            step=step,
            source_solver_s=elapsed,
            reason="Original tracked cut through this checkpoint. The withdrawal was replanned and is simulated from the retained robot and material states.",
        ),
    )
    return True


def retry(case, attempt):
    output = case.parent.parent
    angle = json.loads((case / "config.json").read_text())["fruit_angle_rad"]
    rejected = (
        output
        / "diagnostics"
        / f"{case.parent.name}-before-withdrawal-{round(np.degrees(angle)):03d}"
    )
    if rejected.exists():
        return False
    rejected.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / case.parent.name / "data"
        if not build(case, attempt, stage, case, rejected):
            return False
        case.parent.rename(rejected)
        try:
            stage.parent.rename(case.parent)
        except OSError:
            rejected.rename(case.parent)
            raise
    print(
        f"Simulating a local withdrawal from the measured peel on lane {np.degrees(angle):.0f}°",
        flush=True,
    )
    return True
