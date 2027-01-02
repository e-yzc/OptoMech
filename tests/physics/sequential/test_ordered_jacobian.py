"""Ordered spot derivatives, memory limits and scheduling."""

import numpy as np
import pytest

from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription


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
