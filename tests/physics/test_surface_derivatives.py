"""Check the native surface Jacobian against independent full retraces."""

import math
from dataclasses import replace

import numpy as np
import pytest

from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System
from optomech.sequential.surface_optimize import _Problem


def test_parallel_surface_products():
    from optomech._native import native

    rng = np.random.default_rng(121)
    rays = rng.random((4097, 9))
    slopes = rng.normal(size=(100, len(rays), 3))
    power = rays[:, 5].sum()
    args = rays, slopes, (0.5, 0.5), power
    mean = native.surface_reduce(*args, None, False, 1)
    np.testing.assert_array_equal(native.surface_reduce(*args, None, False, 4), mean)
    mean /= power
    for gram in (False, True):
        single = native.surface_reduce(*args, mean, gram, 1)
        np.testing.assert_array_equal(native.surface_reduce(*args, mean, gram, 4), single)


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


def test_grazing_stop_continuation_derivative():
    # The paraxial launch misses the stop. Following the solved chief
    # preserves the refracted slope when only the sensor distance changes.
    spec = System("grazing window", 4, [550], [
        Face(thickness=math.inf), Face(thickness=6, material=1.5),
        Face(radius=5, stop=True, semi_diameter=.5, thickness=20, material=1.5), Face(),
    ], aiming="iterative", fields_deg=[[0, 85]], optimize=dict(
        variables=[var(2, "thickness", 10, 30)],
        objectives=[dict(measure="centroid_y_mm")]))
    p, x = problem(spec)
    trial = compare(p, x)
    slope = math.tan(math.asin(math.sin(math.radians(85)) / 1.5))
    np.testing.assert_allclose(trial.columns[:, 0], [20 * slope], atol=1e-12)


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


def test_tilt_at_zero_keeps_reference_sphere_and_aim():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize.update(variables=[var(1, "tilt_x_deg", -2, 2), var(1, "decenter_y_mm", -.1, .1)],
                         objectives=[dict(measure="opd_rms_mm", target=.001), dict(measure="rms_radius_mm")])
    compare(*problem(spec), tol=1e-4)


def test_coordinate_break_moves_downstream_vertices_and_glass_opd():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.surfaces.insert(2, Face(coordinate_break=True, tilt_deg=(.2, -.1, .3), thickness=.5))
    spec.surfaces[3].material = 1.53
    spec.optimize.update(
        variables=[var(2, "tilt_z_deg", -1, 1), var(2, "tilt_y_deg", -1, 1),
                   var(2, "thickness", .1, .9), var(3, "material", 1.45, 1.6)],
        objectives=[dict(measure="opd_rms_mm"), dict(measure="rms_radius_mm")])
    compare(*problem(spec), tol=2e-4)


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


def test_opd_uses_moving_reference_sphere():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize.update(objectives=[dict(measure="opd_rms_mm")], max_iterations=1)
    _, result = PreparedPrescription(spec, rays=31).optimize()
    assert result["jacobians"] == dict(analytical=1, numerical=0)
    compare(*problem(spec), tol=1e-4)


@pytest.mark.parametrize("clip", [True, False])
def test_pose_and_opd_columns_with_annular_pupil(clip):
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.surfaces[2].tilt_deg = (1., -2., 3.)
    if clip:
        spec.surfaces[4].semi_diameter = 1.65
        spec.optimize.update(min_ray_fraction=.2, min_power_fraction=.1, vignetting_penalty_mm=.05)
    spec.optimize.update(
        variables=[var(2, "tilt_y_deg", -4, 4), var(3, "decenter_x_mm", -.2, .2),
                   var(5, "tilt_x_deg", -2, 2), var(4, "thickness", 20, 60)],
        pupil=dict(obscuration_ratio=.2),
        objectives=[dict(measure="opd_rms_mm"), dict(measure="polychromatic_rms_mm")])
    p, x = problem(spec)
    trial = compare(p, x, tol=1e-4)
    p.stream = True
    h, g = p.normal_equations(x, p.evaluate(x))
    np.testing.assert_allclose(h, trial.columns.T @ trial.columns, atol=1e-12)
    np.testing.assert_allclose(g, trial.columns.T @ trial.residual, atol=1e-12)


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_streamed_normal_equations_match_dense(monkeypatch, window, custom):
    from optomech.sequential import surface_derivatives as sd

    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize.update(
        variables=[var(4, "conic", -1, 1), var(2, "radius", 35, 65), var(4, "a4", -1e-4, 1e-4),
                   var(4, "thickness", 10, 200), var(4, "a6", -1e-6, 1e-6)],
        objectives=[dict(measure="polychromatic_rms_mm", weight=1.2),
                    dict(measure="rms_radius_mm", target=0.1, weight=0.3),
                    dict(measure="centroid_x_mm", field_index=1, target=0.2),
                    dict(measure="centroid_y_mm", wavelength_nm=587.6),
                    dict(measure="rms_radius_mm", wavelength_nm=486.1)])
    if custom:
        spec.optimize["pupil"] = dict(obscuration_ratio=0.3)
    dense, x = problem(spec, rays=269)
    # Place the earliest changing face outside the first group, exercise
    # cross-group products, and leave a partial final launch window.
    streamed = _Problem(PreparedPrescription(spec, rays=269), 13, None, stream=True)
    for point in (x, x + 0.01):
        expected = dense.evaluate(point)
        with monkeypatch.context() as patch:
            patch.setattr(sd, "_GROUP_SIZE", 1)
            if window:
                patch.setattr(sd, "_MAX_TANGENTS", 5 * 71)
            actual = streamed.evaluate(point)
        assert actual.columns is None and actual.normal is not None
        np.testing.assert_allclose(actual.residual, expected.residual, atol=2e-13)
        h, g = streamed.normal_equations(point, actual)
        j = expected.columns
        np.testing.assert_allclose(h, j.T @ j, rtol=2e-11, atol=1e-14)
        np.testing.assert_allclose(g, j.T @ expected.residual, rtol=2e-11, atol=1e-14)
    assert streamed.derivatives.reuses == (0 if window else 6)


def test_surface_memory_budget_counts_signed_spot_rows(monkeypatch):
    from optomech.scene import SceneError

    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    prepared = PreparedPrescription(spec, rays=8192)
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "1")
    with pytest.raises(SceneError, match="OPTOMECH_JACOBIAN_MIB"):
        _Problem(prepared, 8192, None, stream=True)
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "64")
    monkeypatch.setenv("OPTOMECH_WORKSPACE_MIB", "8")
    p = _Problem(prepared, 8192, None, stream=True)
    assert p.derivatives.capacity() == (8 << 20) // 24


def test_large_asphere_retains_analytical_equations():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.optimize["variables"] += [var(4, "conic", -1, 1)] + [
        var(4, f"a{i}", -0.1 / 5**i, 0.1 / 5**i) for i in range(4, 40, 2)
    ]
    p = _Problem(PreparedPrescription(spec, rays=32768), 65536, None, stream=True)
    x = (p.initial - p.lo) / (p.hi - p.lo)
    current = p.evaluate(x)
    assert current.columns is None and current.normal is not None
    h, g = p.normal_equations(x, current)
    assert h.shape == (21, 21) and g.shape == (21,)
    assert np.all(np.diag(h) > 0)
    assert p.evaluations == p.derivatives.analytical == 1


def test_more_than_64_variables_preserve_cross_group_products():
    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    # Put radius and focus on opposite sides of the native group boundary.
    radius, focus = spec.optimize["variables"]
    extra = [var(i, f"a{k}", -0.1 / 6**k, 0.1 / 6**k) for i in (2, 3) for k in range(4, 68, 2)]
    small, x = problem(spec)
    ref = small.evaluate(x).columns
    spec.optimize["variables"] = [radius, *extra, focus]
    large = _Problem(PreparedPrescription(spec, rays=97), 17, None, stream=True)
    point = (large.initial - large.lo) / (large.hi - large.lo)
    current = large.evaluate(point)
    assert current.normal is not None
    h, g = current.normal
    assert h.shape == (66, 66)
    np.testing.assert_allclose(h[np.ix_([0, -1], [0, -1])], ref.T @ ref, rtol=1e-11)
    np.testing.assert_allclose(g[[0, -1]], ref.T @ current.residual, rtol=1e-11)


def test_partial_window_failure_discards_entire_model(monkeypatch):
    from optomech.sequential import surface_derivatives as sd

    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    p = _Problem(PreparedPrescription(spec, rays=97), 17, None, stream=True)
    x = (p.initial - p.lo) / (p.hi - p.lo)
    original = p.derivatives.bundle

    def fail_last(trace, i, field, power, changes, start, count):
        if field[0] and i == 2 and start:
            return None
        return original(trace, i, field, power, changes, start, count)

    monkeypatch.setattr(sd, "_MAX_TANGENTS", 100)
    monkeypatch.setattr(p.derivatives, "bundle", fail_last)
    current = p.evaluate(x)
    assert current.normal is None
    h, g = p.normal_equations(x, current)
    assert p.derivatives.numerical == 1
    assert np.isfinite(h).all() and np.isfinite(g).all()


def test_model_glass_focal_derivatives_closed_form():
    # At the d line n=Nd regardless of Vd. For a plano-convex lens,
    # EFL=R/(n-1) and BFL=EFL-t/n. Columns use normalized box coordinates.
    spec = System("d line", 3, [587.5618], [
        Face(thickness=math.inf),
        Face(stop=True, material=1.5, abbe=50, thickness=6, radius=30, semi_diameter=4),
        Face(thickness=55), Face(),
    ], optimize=dict(variables=[var(1, "material", 1.4, 1.6), var(1, "abbe", 30, 70),
                                var(1, "radius", 20, 40), var(1, "thickness", 4, 8)],
                     objectives=[dict(measure="effective_focal_length_mm"), dict(measure="focal_position_mm")]))
    p, x = problem(spec)
    trial = compare(p, x)
    np.testing.assert_allclose(trial.columns, [
        [-24, 0, 40, 0], [(-120 + 6 / 1.5**2) * 0.2, 0, 40, -4 / 1.5]
    ], atol=1e-12)
    assert trial.rms_mm > 0  # focal-only solves still check real rays


@pytest.mark.parametrize("aiming", ["iterative", "paraxial"])
@pytest.mark.parametrize("constraint", [None, "effective_focal_length_mm", "focal_position_mm"])
def test_dispersive_entrance_and_constrained_focus(aiming, constraint, monkeypatch):
    from optomech.sequential import surface_derivatives as sd

    spec = System("dispersive pupil", 2, [486.1, 587.6, 656.3], [
        Face(thickness=100),
        Face(material=1.55, abbe=53, thickness=5, radius=38, semi_diameter=6, a2=1e-4),
        Face(stop=True, thickness=50, radius=-45, semi_diameter=2), Face(),
    ], fields_deg=[[2, -1]], aiming=aiming, optimize=dict(
        variables=[var(1, "material", 1.45, 1.65), var(1, "abbe", 30, 75),
                   var(1, "a2", -0.001, 0.001), var(1, "thickness", 3, 7), var(2, "radius", -60, -35)],
        objectives=[dict(measure="polychromatic_rms_mm"),
                    dict(measure="focal_position_mm", wavelength_nm=656.3, target=35),
                    dict(measure="effective_focal_length_mm", wavelength_nm=486.1, target=37)]))
    if constraint:
        spec.optimize["focal_constraint"] = dict(**var(1, "curvature", 0.01, 0.05),
                                                measure=constraint, target=37, wavelength_nm=587.6)
    monkeypatch.setattr(sd, "_GROUP_SIZE", 2)
    p, x = problem(spec)
    expected = compare(p, x)
    assert not p.derivatives.cache
    streamed = _Problem(PreparedPrescription(spec, rays=97), 17, None, stream=True)
    h, g = streamed.evaluate(x).normal
    np.testing.assert_allclose(h, expected.columns.T @ expected.columns, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(g, expected.columns.T @ expected.residual, rtol=1e-10, atol=1e-12)


def test_index_change_across_mirror_with_fixed_throughput():
    spec = System("glass return", 3, [550], [
        Face(thickness=math.inf), Face(stop=True, thickness=2, semi_diameter=3),
        Face(material=1.55, thickness=4, radius=50, semi_diameter=4, transmittance=0.91, reflectance=0.08),
        Face(mirror=True, thickness=-3, radius=-60, semi_diameter=5),
        Face(radius=45, thickness=-30, semi_diameter=5), Face()
    ], fields_deg=[[1, 0]], optimize=dict(variables=[var(2, "material", 1.4, 1.7), var(3, "radius", -80, -50)]))
    p, x = problem(spec)
    compare(p, x)
    compare(p, x + 0.01)
    assert p.derivatives.reuses == 1


def test_focal_constraint_before_stop_invalidates_fixed_prefix():
    spec = System("dependent front", 2, [550], [
        Face(thickness=math.inf), Face(material=1.5, thickness=5, radius=30, semi_diameter=6),
        Face(stop=True, thickness=2, semi_diameter=2), Face(material=1.6, thickness=4, radius=80),
        Face(thickness=50), Face(),
    ], aiming="iterative", optimize=dict(
        variables=[var(3, "material", 1.5, 1.7), var(3, "radius", 70, 90)],
        focal_constraint=dict(**var(1, "radius", 15, 70), measure="effective_focal_length_mm",
                              wavelength_nm=550, target=40)))
    p, x = problem(spec)
    compare(p, x)
    compare(p, x + 0.02)
    assert not p.derivatives.cache


def test_constrained_glass_solve_matches_independent_numerical_search():
    from optomech.sequential.surface_optimize import _focal

    spec = load_prescription("examples/sequential/optimize_doublet.yaml")
    spec.surfaces[2].material = 1.517
    spec.surfaces[2].abbe = 64.0
    spec.optimize["variables"] += [
        var(2, "material", 1.48, 1.56), var(2, "abbe", 45, 80), var(3, "radius", -32, -21)
    ]
    measure = "effective_focal_length_mm"
    target = _focal(spec, measure, 587.6)
    spec.optimize["focal_constraint"] = dict(
        **var(4, "curvature", -0.05, 0.05), measure=measure, target=target, wavelength_nm=587.6
    )
    solved, report = PreparedPrescription(spec, rays=113).optimize()
    control = replace(spec, optimize={**spec.optimize, "jacobian": "finite-difference"})
    _, ref = PreparedPrescription(control, rays=113).optimize()
    assert report["converged"] and ref["converged"]
    assert report["jacobians"]["numerical"] == ref["jacobians"]["analytical"] == 0
    assert report["evaluations"] < ref["evaluations"]
    assert report["merit"] == pytest.approx(ref["merit"], rel=1e-9)
    assert _focal(solved, measure, 587.6) == pytest.approx(target, abs=1e-10)
