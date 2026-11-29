"""Time discretization and experimental reference stresses for the peeling model."""

import math

import numpy as np


LEGACY_STEP_S = 2e-6
GRID_TO_PARTICLE_SPACING = 1.7


def time_settings(
    material, spacing, requested_step=None, *, grid_spacing_m=None, cfl_factor=0.2
):
    reference = material.get("mechanical_tests")
    request = (
        requested_step
        if requested_step is not None
        else (reference["requested_step_s"] if reference else LEGACY_STEP_S)
    )
    dx = (
        spacing * GRID_TO_PARTICLE_SPACING if grid_spacing_m is None else grid_spacing_m
    )
    if not all(
        math.isfinite(value) and value > 0
        for value in (request, spacing, dx, cfl_factor)
    ):
        raise ValueError(
            "Time step, spacings and CFL factor must be finite and positive"
        )
    speeds = {}
    for tissue in ("Peel", "Pulp"):
        p = material[tissue]
        e, nu, rho = p["E_MPa"] * 1e6, p["nu"], p["density_kg_m3"]
        speeds[tissue] = math.sqrt(e * (1 - nu) / (rho * (1 + nu) * (1 - 2 * nu)))
    limit = cfl_factor * dx / max(speeds.values())
    dt = min(request, limit) if reference else request
    # Hold k/m for overlap and tangential displacement fixed under a changed dt.
    # The predictive normal velocity term still depends on the integration step.
    scale = (dt / LEGACY_STEP_S) ** 2 if reference else 1.0
    poll = max(1, round(128 * LEGACY_STEP_S / dt)) if reference else 128
    return dict(
        dt_s=dt,
        requested_s=request,
        cfl_limit_s=limit,
        grid_m=dx,
        wave_speed_m_s=speeds,
        cfl_enforced=bool(reference),
        normal_scale=0.25 * scale,
        gamma_k=0.25 * scale,
        topology_poll_ticks=poll,
    )


def stress_exposure(deformation, skin, material, seen):
    """Particle Cauchy von Mises stresses, sampled at action endpoints.

    For fixed-corotated elasticity with positive J, the principal Cauchy
    stresses are 2*mu*(s-1)*s/J + lambda*(J-1) for principal stretches s.
    The hydrostatic term cancels in their pairwise differences.
    """
    result = {}
    for tissue, ref in material["mechanical_tests"]["stress_references"].items():
        ids = np.flatnonzero(skin if tissue == "Peel" else ~skin)
        ids = ids[np.isfinite(deformation[ids]).all(axis=(1, 2))]
        sample = np.asarray(deformation[ids], dtype=float)
        determinant = np.linalg.det(sample)
        positive = determinant > 0
        ids = ids[positive]
        exceeded = 0
        maximum = None
        if len(ids):
            s = np.linalg.svd(sample[positive], compute_uv=False)
            e, nu = material[tissue]["E_MPa"], material[tissue]["nu"]
            sigma = (e / (1 + nu)) * (s - 1) * s / determinant[positive, None]
            diff = sigma - sigma[:, [1, 2, 0]]
            equivalent = np.sqrt(0.5 * np.sum(diff**2, axis=1))
            above = equivalent > ref["nominal_MPa"]
            seen[ids[above]] = True
            exceeded = int(above.sum())
            maximum = float(equivalent.max())
        mask = skin if tissue == "Peel" else ~skin
        result[tissue] = dict(
            valid_points=len(ids),
            excluded_points=int(mask.sum()) - len(ids),
            exceeded_points=exceeded,
            ever_exceeded_points=int(seen[mask].sum()),
            max_von_mises_MPa=maximum,
        )
    return result
