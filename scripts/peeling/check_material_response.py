"""Check the literature profile against homogeneous material tests and invariant loads."""

import numpy as np
from scipy.optimize import brentq

from peeling_env.fruit import DEFAULT_PROFILE, PATCHES, peeling_material
from peeling_env.material_response import stress_exposure, time_settings


def free_uniaxial(axial_stretch, material):
    """Reference-area stress, MPa, with free lateral faces at homogeneous strain."""
    e, nu = material["E_MPa"], material["nu"]
    twice_mu = e / (1 + nu)
    lam = twice_mu * nu / (1 - 2 * nu)

    def lateral_stress(b):
        return twice_mu * (b - 1) + lam * (axial_stretch * b**2 - 1) * axial_stretch * b

    b = brentq(lateral_stress, 0.01, 4.0)
    p = twice_mu * (axial_stretch - 1) + lam * (axial_stretch * b**2 - 1) * b**2
    return np.diag([axial_stretch, b, b]), p


def check():
    for fruit in PATCHES:
        material = peeling_material(fruit, DEFAULT_PROFILE)
        n = time_settings(material, 0.00062)
        half = time_settings(material, 0.00062, n["dt_s"] / 2)
        for key in ("normal_scale", "gamma_k"):
            np.testing.assert_allclose(
                half[key] / half["dt_s"] ** 2, n[key] / n["dt_s"] ** 2
            )
        assert n["dt_s"] == (2e-6 if fruit == "avocado" else 1e-6)
        assert n["dt_s"] <= n["cfl_limit_s"]
        old = time_settings(peeling_material(fruit, "literature-v1"), 0.00062)
        assert old["dt_s"] == 2e-6 and old["normal_scale"] == 0.25
        print(f"{fruit} physics step {n['dt_s'] * 1e6:.4f} µs")

    # Check finite stretch in tension and compression, hydrostatic pressure,
    # rigid rotation, invalid J, and persistent counts when a sample unloads.
    cucumber = peeling_material("cucumber", DEFAULT_PROFILE)
    skin = np.array([True, False, True, False, False, False])
    seen = np.zeros(len(skin), dtype=bool)
    peel, p = free_uniaxial(1.095, cucumber["Peel"])
    pulp, q = free_uniaxial(1 - 0.551, cucumber["Pulp"])
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    f = np.array(
        [
            rot @ peel,
            pulp,
            rot,
            0.85 * np.eye(3),
            np.diag([-1, 1, 1]),
            np.full((3, 3), np.nan),
        ]
    )
    result = stress_exposure(f, skin, cucumber, seen)
    for tissue, deformation, stress in (("Peel", peel, p), ("Pulp", pulp, q)):
        # Only the loaded axial stress is nonzero: von Mises equals |P| / b².
        expected = abs(stress) / deformation[1, 1] ** 2
        np.testing.assert_allclose(result[tissue]["max_von_mises_MPa"], expected)
        assert result[tissue]["exceeded_points"] == 1
    assert result["Pulp"]["excluded_points"] == 2
    f[:] = np.eye(3)
    for row in stress_exposure(f, skin, cucumber, seen).values():
        assert row["exceeded_points"] == 0 and row["ever_exceeded_points"] == 1
    print(
        f"Cucumber nominal stress at reference specimen peak strains: "
        f"peel {p:.3f} MPa (9.5% tension), flesh {-q:.3f} MPa (55.1% compression)."
    )
    hass = peeling_material("avocado", DEFAULT_PROFILE)["mechanical_tests"][
        "probe_reference"
    ]
    print(
        f"Hass fixed-depth probe measured force ratio after {hass['hold_s']} s: "
        f"{hass['residual_N'] / hass['peak_N']:.3f}. "
        "At fixed material deformation the elastic constitutive stress ratio is 1."
    )


if __name__ == "__main__":
    check()
