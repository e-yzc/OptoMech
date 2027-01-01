"""Fixed prescriptions share the benchmark ray, aperture and power conventions."""

import numpy as np
import pytest

from optomech.analysis.irradiance import irradiance
from optomech.engine.trace import trace
from optomech.scene import load_prescription, prescription_from_dict
from optomech.sequential.design import PreparedPrescription


def test_normal_plate_and_total_internal_reflection():
    plate = dict(name="plate", r1=".inf", r2=".inf", thickness=6, diameter=10, material=1.5, gap_after=12)
    data = dict(kind="sequential", name="plate", lenses=[plate], wavelengths_nm=[589], entrance_pupil_mm=10)
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=3, detailed=True)["by_source"]["source_1"]
    assert result["power"] == pytest.approx((1 - (0.5 / 2.5)**2)**2)
    assert result["mean_opl_mm"] == pytest.approx(10 + 1.5*6 + 12)
    np.testing.assert_allclose(result["rays"][:, :2] ** 2 @ np.ones(2), np.linspace(0, 25, 7))
    geometric = p.trace(geometry_only=True)["by_source"]["source_1"]
    assert geometric["power"] is None and geometric["mean_opl_mm"] is None
    assert geometric["rms_radius_mm"] == pytest.approx(result["rms_radius_mm"])
    # At the spherical exit sin(i) = pupil radius / |R|, critical radius = 4 mm.
    plate["r2"] = -6
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=1)["by_source"]["source_1"]
    assert result["tir"] == 3 and result["hits"] == 4
    assert p.trace(geometry_only=True)["by_source"]["source_1"]["tir"] == 3


def test_ordered_hits_and_direct_image_match_bench():
    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"), rays=103)
    t = trace(p.scene, block=False)
    h = t.detector_hits[p.detector]
    result = p.trace(batch_size=29, detailed=True)
    rows = np.concatenate([block["rays"] for block in result["by_source"].values()])
    expected = np.column_stack([h["x"], h["y"], h["dir"], h["power"], h["opl"]])
    np.testing.assert_allclose(rows[:, :7], expected, rtol=1e-13, atol=1e-13)
    opts = {"source": "source_2", "bins": (15, 21), "size_mm": (0.2, 0.2)}
    actual = p.irradiance(batch_size=31, **opts)
    reference = irradiance(p.scene, t, p.detector, **opts)
    np.testing.assert_allclose(actual["irradiance_per_mm2"], reference["irradiance_per_mm2"], rtol=1e-13)


@pytest.mark.parametrize("strategy", ["projected", "active-set", "trust-region"])
def test_ordered_focal_lengths_and_weighted_jacobian(strategy):
    from optomech.sequential.optimize import _Trials

    lens = dict(name="pcx", r1=50, r2=".inf", thickness=3, diameter=12, material=1.5, gap_after=97)
    plan = dict(variables=[dict(of="pcx", vary="r1", bounds=[48, 55])],
                objectives=[dict(measure="effective_focal_length_mm", target=101, weight=4),
                            dict(measure="focal_position_mm", target=99),
                            dict(measure="opd_rms_mm", weight=2)])
    spec = prescription_from_dict(dict(kind="sequential", name="pcx", lenses=[lens], wavelengths_nm=[550],
                                      entrance_pupil_mm=5, optimize=plan))
    p = PreparedPrescription(spec, rays=69)
    trials = _Trials(p, 64)
    x = trials.initial
    residual, jac, values = trials.evaluate(x, True)
    # Power of one curved entrance surface is (n-1)/R. Rear principal
    # plane is one reduced thickness behind the last vertex toward the lens.
    np.testing.assert_allclose([v["value"] for v in values[:2]], [100, 98])
    np.testing.assert_allclose(jac[:2, 0], [4, 2])
    assert residual @ residual == pytest.approx(5 + 2*values[2]["value"]**2, abs=1e-12)
    plus, minus = (trials.evaluate(x+d, False)[0] for d in (1e-3, -1e-3))
    np.testing.assert_allclose(jac[:, 0], (plus-minus)/.002, atol=2e-10)
    solved, report = p.optimize(strategy=strategy)
    assert report["converged"] and solved.lenses[0].r1 == pytest.approx(50.5)
    assert p.trace(batch_size=1) == p.trace()


def test_trust_region_stalls_when_the_sensor_cannot_change_lens_power():
    from dataclasses import replace

    from optomech.sequential.model import Objective

    pair = load_prescription("examples/sequential/pair.yaml")
    plan = replace(pair.optimize, variables=(("rear", "gap_after", 40., 48.),),
                   objectives=(Objective("effective_focal_length_mm", target=80.),))
    spec = replace(pair, optimize=plan)
    solved, report = PreparedPrescription(spec).optimize(strategy="trust-region")
    assert report["stop"] == "stalled" and not report["converged"]
    assert report["merit"] == report["initial_merit"] > 0
    assert solved.lenses == spec.lenses


def test_back_focus_eliminates_radius_through_thickness_trials():
    from optomech.scene import SceneError
    from optomech.sequential.design import prescription_data

    lens = dict(name="L", r1=40, r2=-60, thickness=3, diameter=12, material=1.5, gap_after=50)
    constraint = dict(measure="focal_position_mm", target=50, wavelength_nm=550, of="L", vary="r2", bounds=[-80, -50])
    plan = dict(variables=[dict(of="L", vary="thickness", bounds=[2, 7])], focal_constraint=constraint,
                objectives=[dict(measure="effective_focal_length_mm", target=52)])
    data = dict(kind="sequential", name="L", lenses=[lens], wavelengths_nm=[550], entrance_pupil_mm=4, optimize=plan)
    solved, report = PreparedPrescription(prescription_from_dict(data)).optimize(strategy="projected")
    # For the unit-height ray, h at the exit face is BFL/EFL.
    h = 50/52
    assert solved.lenses[0].thickness == pytest.approx((1-h)*1.5*40/.5)
    assert solved.lenses[0].r2 == pytest.approx(.5*h/(.5/40-1/52))
    assert abs(report["focal_constraint"]["error_mm"]) < 1e-12
    assert prescription_from_dict(prescription_data(solved)) == solved
    constraint["bounds"] = [-65, -50]
    with pytest.raises(SceneError, match="outside bounds"):
        PreparedPrescription(prescription_from_dict(data)).optimize()


@pytest.mark.parametrize("with_opd", [False, True])
def test_jacobian_bitwise_across_ray_and_column_schedules(monkeypatch, with_opd):
    from dataclasses import replace

    from optomech.sequential.model import Objective, Optimization
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    variables = (("front", "r1", 46., 54.), ("front", "thickness", 2., 6.),
                 ("front", "gap_after", 3., 14.), ("rear", "gap_after", 40., 48.))
    goals = (Objective("rms_radius_mm", weight=2.),)
    if with_opd:
        goals += (Objective("opd_rms_mm"),)
    plan = Optimization(variables, 1, goals)
    p = PreparedPrescription(replace(pair, optimize=plan), rays=2051)

    def evaluate(workers, batch):
        monkeypatch.setenv("OPTOMECH_NUM_THREADS", str(workers))
        trials = _Trials(p, batch, fields_deg=[(0, 0), (2, -1)])
        matrix, measured = trials.engine.evaluate(trials.initial, True)
        return matrix.tobytes(), measured

    # Compare full-pupil scheduling with multiple batches, including a
    # partial strip at the end and two different chief-ray references.
    assert evaluate(1, p.rays) == evaluate(2, p.rays) == evaluate(2, 1024)

    # Enough work for spectrum scheduling, with a short final SIMD batch
    # and an uneven split of the field/wavelength groups.
    p = PreparedPrescription(replace(pair, optimize=plan), rays=6001)
    assert evaluate(1, p.rays) == evaluate(4, 61)


def test_tiled_spot_columns_match_unrestricted_jacobian(monkeypatch):
    from dataclasses import replace

    from optomech.sequential.model import Optimization
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    variables = (("front", "r1", 46., 54.), ("front", "thickness", 2., 6.),
                 ("front", "gap_after", 3., 14.), ("rear", "r1", 46., 54.),
                 ("rear", "thickness", 2., 6.), ("rear", "gap_after", 40., 48.))
    spec = replace(pair, wavelengths_nm=(587.6,), optimize=Optimization(variables, 1))
    prepared = PreparedPrescription(spec, rays=131071)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")

    def evaluate(workspace):
        monkeypatch.setenv("OPTOMECH_WORKSPACE_MIB", str(workspace))
        trial = _Trials(prepared, 4096)
        return trial.engine.evaluate(trial.initial, True)

    # Under 8 MiB the remaining columns require a second analytical pass.
    exact, goals = evaluate(64)
    tiled, measured = evaluate(8)
    assert measured == goals
    np.testing.assert_array_equal(tiled, exact)


def test_large_ordered_model_admission(monkeypatch):
    from optomech.scene import SceneError
    from optomech.sequential.model import Lens, Optimization, Prescription
    from optomech.sequential.optimize import _Trials

    lenses = tuple(Lens(f"L{i}", 800., -800., 3., 20., 1.5, 3.) for i in range(25))
    variables = tuple((lens.name, key, value - 1., value + 1.)
                      for lens in lenses for key in ("r1", "r2", "thickness", "gap_after")
                      for value in (getattr(lens, key),))
    spec = Prescription("train", lenses, (486.1, 587.6, 656.3), 6., Optimization(variables, 1))
    prepared = PreparedPrescription(spec, rays=32768)
    fields = [(0, 0), (0, 1), (0, 2)]
    # Check admission without allocating the 454.5 MiB matrix in CI.
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "50")
    with pytest.raises(SceneError, match="OPTOMECH_JACOBIAN_MIB"):
        _Trials(prepared, 4096, fields)
    # One spectrum occupies 50.5 MiB. The dense API still needs all nine.
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "51")
    trial = _Trials(prepared, 4096, fields)
    with pytest.raises(ValueError, match="OPTOMECH_JACOBIAN_MIB"):
        trial.engine.evaluate(trial.initial, True)
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "455")
    assert len(_Trials(prepared, 4096, fields).initial) == 100


@pytest.mark.parametrize("coupled", [False, True])
def test_reverse_spot_and_streamed_steps(monkeypatch, coupled):
    from dataclasses import replace

    from optomech.sequential.model import FocalConstraint, Lens, Optimization, Prescription
    from optomech.sequential.optimize import _Trials

    lenses = tuple(Lens(f"L{i}", 800., -800., 3., 20., 1.5, 3. if i < 6 else 80.)
                   for i in range(7))
    variables = tuple((lens.name, key, value - 1., value + 1.)
                      for lens in lenses for key in ("r1", "r2", "thickness", "gap_after")
                      for value in (getattr(lens, key),))
    constraint = None
    if coupled:
        constraint = FocalConstraint("effective_focal_length_mm", 120., 587.6, "L0", "r1", (650., 950.))
        variables = variables[1:]
    plan = Optimization(variables, 2, focal_constraint=constraint)
    spec = Prescription("train", lenses, (486.1, 587.6, 656.3), 6., plan)
    prepared = PreparedPrescription(spec, rays=1025)
    fields = [(0, 0), (0.5, 1)]
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "8")
    trial = _Trials(prepared, 4096, fields)
    x = np.array(trial.initial)
    matrix, _ = trial.engine.evaluate(x, True)
    # Use the same prescription below the reverse-mode threshold.
    subset = replace(spec, optimize=replace(plan, variables=variables[:23]))
    forward = _Trials(PreparedPrescription(subset, rays=1025), 4096, fields)
    reference = forward.engine.evaluate(forward.initial, True)[0]
    np.testing.assert_allclose(matrix[:24], reference, rtol=1e-10, atol=1e-14)
    for j in range(len(x)):
        step = np.zeros_like(x)
        step[j] = 1e-5 * max(1., abs(x[j]))
        high = trial.engine.evaluate(x + step, False)[0][0]
        low = trial.engine.evaluate(x - step, False)[0][0]
        np.testing.assert_allclose(matrix[j + 1], (high - low) / (2 * step[j]),
                                   rtol=2e-6, atol=2e-11)
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "4")
    parallel = _Trials(prepared, 4096, fields)
    np.testing.assert_array_equal(parallel.engine.evaluate(x, True)[0], matrix)
    _, dense = prepared.optimize(fields_deg=fields, history=True)
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "1")
    _, streamed = prepared.optimize(fields_deg=fields, history=True)
    assert dense["history"]
    assert streamed["history"] == dense["history"]


def test_ordered_memory_limits(monkeypatch):
    from optomech._native import native
    from optomech.scene import SceneError
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    prepared = PreparedPrescription(pair, rays=4096)
    monkeypatch.setenv("OPTOMECH_WORKSPACE_MIB", "8")
    monkeypatch.setenv("OPTOMECH_JACOBIAN_MIB", "1")
    assert native.ordered_memory() == (8 << 20, 1 << 20)
    _Trials(prepared, 4096)
    with pytest.raises(SceneError, match="OPTOMECH_JACOBIAN_MIB"):
        _Trials(prepared, 4096, fields_deg=[(0, 0), (0, 1)])
    for invalid in ("", "-1", "7", "16MB", "8193", "999999999999999999999"):
        monkeypatch.setenv("OPTOMECH_WORKSPACE_MIB", invalid)
        with pytest.raises(SceneError, match="OPTOMECH_WORKSPACE_MIB"):
            _Trials(prepared, 4096)


@pytest.mark.parametrize("strategy", ["active-set", "trust-region", "projected"])
def test_spot_jacobian_matches_retrace_at_bound(strategy):
    from dataclasses import replace

    from optomech.sequential.model import Optimization

    pair = load_prescription("examples/sequential/pair.yaml")
    # Branches are deliberately out of surface order. The front radius
    # starts at its upper bound, requiring an inward forward difference.
    variables = (("rear", "gap_after", 40., 48.), ("front", "r1", 46., 50.),
                 ("rear", "r1", 46., 54.))
    lenses = (pair.lenses[0], replace(pair.lenses[1], conic1=-.2))
    p = PreparedPrescription(replace(pair, lenses=lenses, optimize=Optimization(variables, 8)), rays=129)
    fields = [(0., 0.), (1., -2.)]
    assert p.optimize(strategy=strategy, fields_deg=fields) == p.optimize(
        strategy=strategy, fields_deg=fields, batch_size=63)


def test_spot_jacobian_preserves_clipped_pupil_error():
    from dataclasses import replace

    from optomech.scene import SceneError

    pair = load_prescription("examples/sequential/pair.yaml")
    lenses = (pair.lenses[0], replace(pair.lenses[1], diameter=3.))
    p = PreparedPrescription(replace(pair, lenses=lenses), rays=129)
    for batch in (p.rays, 63):
        with pytest.raises(SceneError, match="unvignetted pupil"):
            p.optimize(batch_size=batch)


@pytest.mark.parametrize("focus_only", [False, True])
def test_spot_derivative_of_detector_translation(focus_only):
    from dataclasses import replace

    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    if focus_only:
        pair = replace(pair, optimize=replace(pair.optimize, variables=pair.optimize.variables[-1:]))
    p = PreparedPrescription(pair, rays=131)
    problem = _Trials(p, 65536)
    _, jac, _ = problem.evaluate(problem.initial, True)
    # A translated detector adds delta_z times the incident slope to
    # every hit. The weights stay fixed and the centroid moves with it.
    expected = []
    for source in p.trace(detailed=True)["by_source"].values():
        rays = source["rays"]
        slope = rays[:, 2:4] / rays[:, 4:5]
        w = rays[:, 5] / rays[:, 5].sum()
        centered = slope - w @ slope
        expected.append(centered * np.sqrt(w[:, None] / len(p.spec.wavelengths_nm)))
    np.testing.assert_allclose(jac[:, -1], np.concatenate(expected).ravel(), atol=2e-17, rtol=1e-13)


@pytest.mark.parametrize("strategy", ["active-set", "trust-region"])
def test_detector_only_steps_follow_linear_spot_model(strategy):
    from dataclasses import replace

    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    spec = replace(pair, optimize=replace(pair.optimize, variables=pair.optimize.variables[-1:]))
    p = PreparedPrescription(spec, rays=257)
    fields = [(0., 0.), (2., -1.)]
    trials = _Trials(p, 65536, fields)
    r, jac, _ = trials.evaluate(trials.initial, True)
    slope = jac[:, 0]
    # The transmitted angles and normalized powers stay fixed as the
    # detector translates. The unconstrained minimum is inside this box.
    best = trials.initial[0] - (slope @ r) / (slope @ slope)
    assert 40 < best < 48
    solved, report = p.optimize(strategy=strategy, fields_deg=fields)
    assert report["iterations"] > 1
    assert solved.lenses[-1].gap_after == pytest.approx(best, abs=1e-7, rel=0)


def test_trial_spots_match_general_trace_with_mixed_objectives():
    from dataclasses import replace

    from optomech.sequential.model import Objective
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    fields = [(0., 0.), (3., -1.)]
    rays = 131

    def trial(*goals):
        spec = replace(pair, optimize=replace(pair.optimize, objectives=goals))
        problem = _Trials(PreparedPrescription(spec, rays=rays), 35, fields)
        return problem.evaluate(np.array([48., 43.]), False)

    spot = Objective("rms_radius_mm", weight=2.)
    r, _, measured = trial(spot)
    # OPD requires the general trace. Each channel stores its 2N spot
    # components followed by N wavefront components.
    full, _, reference = trial(spot, Objective("opd_rms_mm"))
    np.testing.assert_array_equal(r.reshape(-1, 2*rays), full.reshape(-1, 3*rays)[:, :2*rays])
    assert measured == reference[::2]


def test_spot_derivatives_include_fresnel_weight_and_centroid_changes():
    from dataclasses import replace

    from optomech.sequential.model import Optimization
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    lenses = (replace(pair.lenses[0], r2=-30.), pair.lenses[1])
    variables = (("front", "r2", -36., -24.), ("rear", "gap_after", 40., 48.),
                 ("front", "gap_after", 6., 10.), ("rear", "r1", 46., 54.),
                 ("front", "thickness", 2., 4.))
    p = PreparedPrescription(replace(pair, lenses=lenses, entrance_pupil_mm=8.,
                                     optimize=Optimization(variables, 10)), rays=257)
    trials = _Trials(p, 67, fields_deg=[(0., 0.), (4., -3.)])
    x = trials.initial
    residual, jac, measured = trials.evaluate(x, True)
    reference, _, values = trials.evaluate(x, False)
    np.testing.assert_array_equal(residual, reference)
    assert measured == values
    for j, step in enumerate(np.eye(len(x)) * .002):
        a, b, c, d = [trials.evaluate(x + scale*step, False)[0] for scale in (-2, -1, 1, 2)]
        np.testing.assert_allclose(jac[:, j], (a - 8*b + 8*c - d)/.024, atol=2e-12, rtol=1e-8)


def test_sequential_pupil_transfer():
    from optomech.sequential.imaging import _diffraction, _transfer

    n = 256
    x = np.arange(n)-n//2
    # Scale the clear radius to put the first zero of J1 on pixel four.
    radius = 3.8317059702*n/(2*np.pi*4)
    intensity, peak = _diffraction((np.hypot(x, x[:, None]) < radius).astype(complex))
    assert intensity[n//2, n//2+4]/peak < 1e-6
    f = np.minimum(1., np.arange(n//2+1)/(2*radius))
    theory = 2/np.pi*(np.arccos(f)-f*np.sqrt(1-f*f))
    np.testing.assert_allclose(_transfer(intensity, 1)["mtf"], theory, atol=.002)
    rect = np.outer(abs(x) < 13, abs(x) < 21)
    intensity, peak = _diffraction(rect.astype(complex))
    np.testing.assert_allclose(intensity[n//2]/peak, (np.sinc(x*41/n)/np.sinc(x/n))**2, atol=1e-14)


def test_sequential_spectral_power_and_focus():
    from optomech.scene import SceneError

    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"))
    image = p.imaging(weights=[1, 2, 0], defocus_mm=[1.6])
    powers = [b["power"] for b in p.trace()["by_source"].values()]
    assert np.sum(image["psf_per_mm2"])*image["pixel_mm"]**2 == pytest.approx(powers[0]+2*powers[1])
    assert image["encircled_energy"]["fraction"][-1] == pytest.approx(1)
    assert image["through_focus"][0]["strehl"] > image["strehl"]
    weighted = sum(np.array(s["otf"]["real"])*s["power"] for s in image["by_source"].values())
    np.testing.assert_allclose(image["mtf"], abs(weighted)/image["power"], atol=1e-14)
    for s in image["by_source"].values():
        assert s["sampled_strehl"] == pytest.approx(s["strehl"], abs=.002)
    assert p.exit_pupil(486.1)["opd_mm"][0] == 0
    with pytest.raises(SceneError, match="undersampled"):
        p.imaging(defocus_mm=[10])


def test_off_axis_chief_and_tangential_frame():
    # The chief goes through the vertex of the spherical face. Its normals
    # at both interfaces are axial, so Snell gives the chief intercept exactly.
    lens = dict(name="pcx", r1=50, r2=".inf", thickness=3, diameter=12, material=1.5, gap_after=98)
    spec = prescription_from_dict(dict(kind="sequential", name="pcx", lenses=[lens], wavelengths_nm=[550],
                                      entrance_pupil_mm=4))
    p = PreparedPrescription(spec, rays=1027)
    image = p.imaging(field_deg=[0., 2.], samples=128)
    theta = np.deg2rad(2.)
    height = 98*np.tan(theta)+3*np.tan(np.arcsin(np.sin(theta)/1.5))
    np.testing.assert_allclose(image["reference_image_mm"], [0, height], atol=1e-12)
    # All fields share the entrance pupil. The chief heights follow Snell.
    fields = p.trace_fields([(0, 0), (0, 2), (-2, 0)], detailed=True)["fields"]
    for field, expected in zip(fields, ([0, 0], [0, height], [-height, 0])):
        rays = field["by_source"]["source_1"]["rays"]
        np.testing.assert_allclose(rays[0, :2], expected, atol=1e-12)
        other = p.trace(field_deg=field["field_deg"], batch_size=17, detailed=True)
        np.testing.assert_array_equal(rays, other["by_source"]["source_1"]["rays"])
    axial, tilted = (f["by_source"]["source_1"]["aberrations"] for f in fields[:2])
    assert axial["back_focal_length_mm"] == pytest.approx(98.)
    assert axial["distortion_percent"] is None
    for axis in ("tangential", "sagittal"):
        assert axial[f"{axis}_curvature_mm"] == pytest.approx(0., abs=1e-9)
    assert tilted["distortion_percent"] == pytest.approx(100*(height/(100*np.tan(theta))-1))
    assert image["tangential_axis"] == [0, 1]
    assert image["mtf"][0] == image["sagittal_mtf"][0] == pytest.approx(1)
    assert 0 < image["by_source"]["source_1"]["opd_rms_waves"] < .1


def test_large_weakly_constrained_train_keeps_low_damping():
    from optomech.sequential.model import Lens, Optimization, Prescription

    # The ordinary step predicts nearly perfect focus, but skipping the low
    # damping comparison here stalls refinement beyond twenty iterations.
    lenses = tuple(Lens(f"L{i}", 800., -800., 3., 20., 1.5, 100. if i == 7 else 3.) for i in range(8))
    bounds = tuple((lens.name, key, value - .2 * abs(value), value + .2 * abs(value))
                   for lens in lenses for key in ("r1", "r2", "thickness", "gap_after")
                   for value in [getattr(lens, key)])
    spec = Prescription("Weak train", lenses, (587.6,), 6., Optimization(bounds, 20))
    _, result = PreparedPrescription(spec, rays=64).optimize(history=True)
    first = next(e for e in result["history"] if e["event"] == "raw")
    assert first["damping"] == pytest.approx(1e-10)
    assert result["converged"] and result["iterations"] <= 5
    assert result["merit"] == pytest.approx(3.1520993458e-8, rel=1e-6)
    assert all(lo <= row["value"] <= hi for row, (_, _, lo, hi) in zip(result["variables"], bounds, strict=True))


def test_variant_v_guarded_first_step_and_bound_release():
    from optomech.sequential.model import Lens, Optimization, Prescription

    lenses = (Lens("a", 24, -380, 3.26, 12, "N-SK16", 6),
              Lens("b", -23, 21, 1, 12, "N-F2", 4.75),
              Lens("c", 82, -19, 2.95, 12, "N-SK16", 42.21))
    bounds = tuple((lens.name, key, radius - abs(radius)/4, radius + abs(radius)/4)
                   for lens in lenses for key, radius in (("r1", lens.r1), ("r2", lens.r2)))
    # Independent V replay. The speculative first step hits two bounds and skips
    # correction. The next ordinary step releases both and improves the raw step.
    for cap, rms in [(1, 0.048025365217), (2, 0.000979603950)]:
        spec = Prescription("triplet", lenses, (587.6,), 6, Optimization(bounds, cap))
        p = PreparedPrescription(spec, rays=1024)
        chosen, report = p.optimize(fields_deg=[(0, 0), (3, 0), (6, 0)])
        assert report["iterations"] == cap and not report["converged"]
        assert np.sqrt(report["merit"]) == pytest.approx(rms, rel=1e-6)
        a, _, c = chosen.lenses
        if cap == 1:
            assert a.r2 == -285 and c.r1 == 61.5
        else:
            assert a.r2 < -285 and c.r1 > 61.5


def test_saved_weighted_merit_and_override(tmp_path):
    from pathlib import Path

    import yaml

    data = yaml.safe_load(Path("examples/sequential/pair.yaml").read_text())
    fields = [[1., -2.], [3., 1.]]
    data.update(fields_deg=fields, field_weights=[1, 3])
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(data))
    prepared = PreparedPrescription(load_prescription(path), rays=64)
    solved, report = prepared.optimize()
    assert solved.field_weights == (1, 3)
    single = [prepared.optimize(fields_deg=[field])[1]["initial_merit"] for field in fields]
    assert report["initial_merit"] == pytest.approx((single[0]+3*single[1])/4)
    override, _ = prepared.optimize(fields_deg=fields)
    assert override.field_weights == (1, 1)
    assert len(prepared.trace()["fields"]) == 2
    assert len(prepared.trace_fields([[0, 0]])["fields"]) == 1


@pytest.mark.parametrize("strategy", ["projected", "active-set", "trust-region"])
def test_multi_field_merit_is_mean_square_over_colours_and_fields(strategy):
    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"), rays=101)
    fields = [[0, 0], [2, 0]]
    solved, report = p.optimize(fields_deg=fields, batch_size=35, strategy=strategy)
    assert report["converged"] and report["merit"] < report["initial_merit"]
    chosen = PreparedPrescription(solved, rays=p.rays).trace_fields(fields)
    values = [row["rms_radius_mm"]**2 for f in chosen["fields"] for row in f["by_source"].values()]
    assert report["merit"] == pytest.approx(np.mean(values), rel=1e-10)


@pytest.mark.parametrize("strategy", ["active-set", "projected", "trust-region"])
def test_quality_stop_checks_every_field_and_colour(strategy):
    from dataclasses import replace

    from optomech.scene import SceneError
    from optomech.sequential.design import prescription_data
    from optomech.sequential.model import Objective

    pair = load_prescription("examples/sequential/pair.yaml")
    fields = [(0, 0), (2, 0)]

    def optimize(limits, *others):
        goals = (Objective("rms_radius_mm", tolerance_mm=limits), *others)
        spec = replace(pair, optimize=replace(pair.optimize, objectives=goals))
        return PreparedPrescription(spec).optimize(fields_deg=fields, strategy=strategy)

    solved, report = optimize((1., .03))
    assert report["target_met"] and not report["converged"] and report["iterations"] == 1
    assert prescription_from_dict(prescription_data(solved)) == solved
    assert [o["tolerance_mm"] for o in report["objectives"]] == [1., .03] * 3
    _, initial = optimize(1.)
    assert initial["target_met"] and initial["iterations"] == 0
    _, strict = optimize(1., Objective("opd_rms_mm", tolerance_mm=1e-12))
    assert strict["converged"] and not strict["target_met"]
    with pytest.raises(SceneError, match="per requested field"):
        optimize((1.,))
    with pytest.raises(SceneError, match="every objective"):
        optimize(1., Objective("opd_rms_mm"))


@pytest.mark.parametrize("strategy", ["active-set", "trust-region"])
def test_nine_field_focal_constraint_at_higher_sampling(strategy):
    from dataclasses import replace

    from optomech.sequential.model import FocalConstraint, Optimization

    pair = load_prescription("examples/sequential/pair.yaml")
    variables = (("front", "thickness", 2., 6.), ("rear", "thickness", 2., 6.),
                 ("front", "gap_after", 3., 14.), ("rear", "gap_after", 36., 50.),
                 ("front", "r1", 40., 65.))
    constraint = FocalConstraint("effective_focal_length_mm", 50., 587.6, "rear", "r1", (40., 65.))
    spec = replace(pair, optimize=Optimization(variables, 60, focal_constraint=constraint))
    fields = [(x, y) for x in (0, 4, -4) for y in (0, 4, -4)]
    solved, report = PreparedPrescription(spec, rays=512).optimize(fields_deg=fields, strategy=strategy)
    assert report["feasible"] and report["converged"]
    a, b = solved.lenses
    # Two plano-convex lenses separated by the reduced distance between powered faces.
    check = PreparedPrescription(solved, rays=4096)
    n = check._tables["source_2"][1, 3]
    p, q = (n-1)/a.r1, (n-1)/b.r1
    assert 1/(p+q-(a.thickness/n+a.gap_after)*p*q) == pytest.approx(50., abs=1e-11)
    radii = [s["rms_radius_mm"] for f in check.trace_fields(fields)["fields"] for s in f["by_source"].values()]
    assert len(radii) == 27 and max(radii) < .0175
    assert np.sqrt(np.mean(np.square(radii))) == pytest.approx(.009767, abs=1e-5)


def test_prefix_reuse_follows_dependent_radius_and_asphere(monkeypatch):
    from dataclasses import replace

    from optomech.sequential.model import FocalConstraint, Objective, Optimization
    from optomech.sequential.optimize import _Trials

    # Perturbing the rear radius at its upper bound changes the first face
    # via the focal constraint. The remaining columns can share two faces.
    monkeypatch.setenv("OPTOMECH_NUM_THREADS", "1")
    pair = load_prescription("examples/sequential/pair.yaml")
    lenses = (pair.lenses[0], replace(pair.lenses[1], conic1=-.2))
    variables = (("rear", "r1", 45., 50.), ("rear", "conic1", -.5, 0.), ("rear", "gap_after", 38., 46.))
    focus = FocalConstraint("effective_focal_length_mm", 50., 587.6, "front", "r1", (40., 65.))
    plan = Optimization(variables, 1, (Objective("rms_radius_mm"), Objective("opd_rms_mm")), focus)
    p = PreparedPrescription(replace(pair, lenses=lenses, optimize=plan), rays=129)

    def jacobian(batch):
        trials = _Trials(p, batch, fields_deg=[(2., -1.)])
        return trials.evaluate(trials.initial, True)[1].tobytes()

    assert jacobian(p.rays) == jacobian(67)  # Multiple batches always retrace from launch.


@pytest.mark.parametrize("strategy", ["active-set", "trust-region", "projected"])
def test_detector_motion_matches_full_retrace(strategy):
    from dataclasses import replace

    from optomech.sequential.model import Objective, Optimization
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    lenses = (pair.lenses[0], replace(pair.lenses[1], conic1=-.2))
    plan = Optimization((("rear", "gap_after", 38., 46.),), 10,
                        (Objective("rms_radius_mm"), Objective("opd_rms_mm")))
    p = PreparedPrescription(replace(pair, lenses=lenses, optimize=plan), rays=257)
    fields = [(0., 0.), (2., -1.)]
    # A partial batch disables reuse. Compare both slope and trial traces
    # across colours, tilted fields and an incomplete final strip.
    cached, full = (_Trials(p, batch, fields) for batch in (p.rays, 67))
    for gap in (38., 43., 46.):
        a, j, measured = cached.evaluate(np.array([gap]), True)
        b, k, reference = full.evaluate(np.array([gap]), True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(j, k)
        assert measured == reference
    assert p.optimize(fields_deg=fields, strategy=strategy) == p.optimize(
        batch_size=67, fields_deg=fields, strategy=strategy)


@pytest.mark.parametrize("dependent", ["front", "rear"])
def test_constrained_spot_and_focal_columns_match_full_retraces(dependent):
    from dataclasses import replace

    from optomech.sequential.model import FocalConstraint, Objective, Optimization
    from optomech.sequential.optimize import _Trials

    pair = load_prescription("examples/sequential/pair.yaml")
    free = "rear" if dependent == "front" else "front"
    variables = ((free, "r1", 40., 65.), ("front", "gap_after", 3., 14.), ("front", "thickness", 2., 6.))
    constraint = FocalConstraint("effective_focal_length_mm", 50., 587.6, dependent, "r1", (40., 65.))
    goals = (Objective("focal_position_mm", 44., 0.2), Objective("rms_radius_mm"),
             Objective("effective_focal_length_mm", 50., wavelength_nm=587.6))
    spec = replace(pair, optimize=Optimization(variables, 10, goals, constraint))
    trials = _Trials(PreparedPrescription(spec, rays=131), 47, fields_deg=[(0., 0.), (2., -1.)])
    x = trials.initial
    residual, jac, _ = trials.evaluate(x, True)
    np.testing.assert_allclose(residual, trials.evaluate(x, False)[0], atol=1e-13)
    for j in range(len(x)):
        step = np.zeros_like(x)
        step[j] = 2e-4
        plus, minus = (trials.evaluate(x + sign * step, False)[0] for sign in (1, -1))
        np.testing.assert_allclose(jac[:, j], (plus - minus) / (2 * step[j]), atol=2e-10, rtol=1e-6)
    # The dependent curvature holds the green EFL fixed in both fields.
    for index in (3 * (1 + 2 * 131), 4 * (1 + 2 * 131) + 1):
        np.testing.assert_allclose(jac[index], 0., atol=1e-13)
