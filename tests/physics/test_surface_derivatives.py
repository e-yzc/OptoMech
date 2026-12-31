"""Check the native surface Jacobian against independent full retraces."""

import math
from dataclasses import replace

import numpy as np
import pytest

from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System
from optomech.sequential.surface_optimize import _Problem


def var(i, key, lo, hi):
    return dict(surface=i, vary=key, bounds=[lo, hi])


def problem(spec, rays=97, batch=17):
    p = _Problem(PreparedPrescription(spec, rays=rays), batch, None)
    return p, (p.initial - p.lo) / (p.hi - p.lo)


def compare(p, x, *, tol=3e-6):
    trial = p.evaluate(x)
    assert trial.columns is not None
    reference = p.evaluate(x, derivatives=False)
    np.testing.assert_allclose(trial.residual, reference.residual, rtol=1e-11, atol=2e-13)
    # No prefix reuse, no shared tangent implementation, and a different step
    # from the numerical fallback in the solver.
    for j, actual in enumerate(trial.columns.T):
        step = np.zeros_like(x)
        step[j] = 2e-5
        high = p.evaluate(x + step, derivatives=False)
        low = p.evaluate(x - step, derivatives=False)
        expected = (high.residual - low.residual) / (2 * step[j])
        assert np.linalg.norm(actual - expected) <= tol * np.linalg.norm(expected) + 2e-9, p.variables[j]
    return trial


def test_signed_detector_distance_closed_form():
    # Plane mirror at the stop. A finite axial object at distance 40
    # launches a ray at u with reflected transverse slope -u/40.
    spec = System("flat", 4, [550], [
        Face(thickness=40), Face(stop=True, mirror=True, thickness=-10, semi_diameter=2), Face()
    ], optimize=dict(variables=[var(1, "thickness", -15, -5)],
                     pupil=dict(samples=[[0.5, 0], [-0.5, 0]])))
    p, x = problem(spec, rays=2)
    trial = compare(p, x)
    expected = np.array([-1, 0, 1, 0]) * 10 / (40 * math.sqrt(2))
    np.testing.assert_allclose(trial.columns[:, 0], expected, atol=1e-14)


@pytest.mark.parametrize("distance", [math.inf, 80.0])
@pytest.mark.parametrize("aiming", ["iterative", "paraxial"])
def test_moving_entrance_pupil_and_powered_stop(distance, aiming):
    spec = System("moving pupil", 2, [550], [
        Face(thickness=distance),
        Face(material=1.6, thickness=6, radius=28, semi_diameter=8, a2=1e-4),
        Face(stop=True, thickness=35, radius=-25, semi_diameter=2),
        Face(),
    ], fields_deg=[[3, -2]], aiming=aiming, optimize=dict(
        variables=[var(1, "curvature", 0.02, 0.05), var(1, "thickness", 4, 8),
                   var(1, "a2", -0.001, 0.001), var(2, "radius", -30, -20)],
        pupil=dict(obscuration_ratio=0.25)))
    p, x = problem(spec)
    compare(p, x)
    compare(p, x + 0.02)
    assert not p.derivatives.cache


def test_reflecting_asphere_and_reverse_path():
    spec = System("mirror", 6, [550], [
        Face(thickness=math.inf),
        Face(stop=True, mirror=True, radius=-40, conic=-0.9, thickness=-10, semi_diameter=4),
        Face(material=1.5, radius=-50, thickness=-2, semi_diameter=5, transmittance=0.9, reflectance=0.1),
        Face(radius=60, thickness=-8, semi_diameter=5), Face()
    ], fields_deg=[[1, 0]], optimize=dict(
        variables=[var(1, "conic", -1.5, 0.5), var(1, "radius", -45, -35),
                   var(2, "thickness", -3, -1), var(3, "a4", -1e-5, 1e-5)]))
    compare(*problem(spec))


def test_multifield_polychromatic_fresnel_jacobian_and_cached_suffix(monkeypatch):
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize.update(
        variables=[var(2, "radius", 35, 65), var(4, "conic", -1, 0.5),
                   var(4, "a4", -1e-4, 1e-4), var(4, "a6", -1e-5, 1e-5),
                   var(4, "thickness", 10, 200)],
        objectives=[dict(measure="polychromatic_rms_mm"), dict(measure="rms_radius_mm", target=0.1),
                    dict(measure="centroid_y_mm", field_index=1), dict(measure="rms_radius_mm", wavelength_nm=587.6)])
    p, x = problem(spec, rays=535, batch=512)
    compare(p, x)
    assert len(p.derivatives.cache) == 6
    assert p.derivatives.reuses == 0
    cached = compare(p, x + 0.01)
    assert p.derivatives.reuses == 6
    cold, _ = problem(spec, rays=535, batch=7)
    fresh = cold.evaluate(x + 0.01)
    np.testing.assert_array_equal(cached.residual, fresh.residual)
    np.testing.assert_array_equal(cached.columns, fresh.columns)


def test_doublet_avoids_finite_difference_solves():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    fast, result = PreparedPrescription(spec, rays=257).optimize()
    numerical = replace(spec, optimize={**spec.optimize, "jacobian": "finite-difference"})
    ref, control = PreparedPrescription(numerical, rays=257).optimize()
    assert result["converged"] and control["converged"]
    assert result["jacobians"]["numerical"] == control["jacobians"]["analytical"] == 0
    assert result["cached_bundles"] == 6 * (result["evaluations"] - 1)
    assert result["evaluations"] < control["evaluations"] / 2
    assert result["merit"] == pytest.approx(control["merit"], rel=1e-10)
    assert fast.surfaces[4].thickness == pytest.approx(ref.surfaces[4].thickness, abs=1e-9)


def test_opd_falls_back_to_full_retraces():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize.update(objectives=[dict(measure="opd_rms_mm")], max_iterations=1)
    _, result = PreparedPrescription(spec, rays=31).optimize()
    assert result["jacobians"] == dict(analytical=0, numerical=1)
    assert result["cached_bundles"] == 0
