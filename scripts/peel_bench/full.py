"""Run the same prepared first stroke from rest and retain its physical evidence."""

import os
import sys
import time
import traceback

import numpy as np

from scripts.peel_pipeline.collect import materialize
from scripts.peel_pipeline.common import ROOT, read, save


def stroke_metrics(case):
    from geometry import blade_contact_span_mm

    result = read(case / "result.json")
    with np.load(case / "controls.npz") as controls:
        span = blade_contact_span_mm(controls)
        force = np.linalg.norm(controls["wrenches"][:, :3], axis=1)
    summary = read(case / "stroke-summary.json")
    return dict(
        mpm_backend=result["mpm_backend"],
        simulated_s=result["valid_sim_s"],
        solver_s=result["solver_s"],
        attempts=len(read(case / "clock-history.json")["attempts"]),
        contact_span_mm=span,
        removed_strip_mm=summary["longest_connected_removed_rind_mm"],
        strip_naturally_detached=summary["longest_strip_detached_naturally"],
        broken_bonds=result["cut_bonds"],
        force_peak_N=float(force.max()),
        force_rms_N=float(np.sqrt(np.mean(force**2))),
        min_J=result["min_J"],
        motor_saturation_fraction=summary["motor_saturation_fraction"],
    )


def full_stroke(backend, bundle, out, window):
    sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "src")]
    # Adaptive retries and between-stroke material settling spawn their own solvers.
    os.environ["PEEL_MPM_BACKEND"] = backend
    from run import check_physics, simulate

    window.begin()
    case = out / "stroke-001/data"
    metrics = dict(status="failed", mpm_backend=backend)
    try:
        materialize(bundle, out, read(bundle / "bundle.json")["model"])
        simulate(case)
        metrics["demo_wall_s"] = time.monotonic() - window.start
        metrics.update(stroke_metrics(case))
        if metrics["mpm_backend"] != backend:
            raise ValueError(f"Expected {backend} material solver")
        # A forced 4 -> 2 -> 4 µs restart is a separate regression test.
        check_physics(case, check_restart=False)
        metrics["status"] = "ok"
    except Exception as exc:
        traceback.print_exc()
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        if (case / "clock-history.json").is_file():
            history = read(case / "clock-history.json")["attempts"]
            metrics["attempts"] = len(history)
            if history:
                metrics["last_attempt"] = history[-1]
    if (case / "physics-validation.json").is_file():
        metrics["natural_strip_mm"] = read(case / "physics-validation.json")[
            "longest_natural_strip_axial_span_mm"
        ]
    if (case / "physics-audit.json").is_file():
        audit = read(case / "physics-audit.json")
        metrics.update(
            accepted=audit["accepted"],
            flags=audit["review_flags"],
            warnings=audit["quality_warnings"],
        )
        if not audit["accepted"]:
            metrics["status"] = "review"
    save(out / "metrics.json", metrics)
    window.end()


def differing_bonds(warp, taichi):
    # Both workers receive the same bundle and lane, so the bond IDs are shared.
    with (
        np.load(warp / "worker-1/stroke-001/data/rollout.npz") as a,
        np.load(taichi / "worker-1/stroke-001/data/rollout.npz") as b,
    ):
        x = a["break_tick"] > 0
        y = b["break_tick"] > 0
        if x.shape != y.shape:
            raise ValueError("Different first-stroke bond sets")
        return int(np.count_nonzero(x != y))
