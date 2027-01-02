"""The editor's custom merit uses normalized variables and micrometre spot sizes."""

import numpy as np
import pytest

from optomech.view.lens.lens_formula import Formula
from optomech.view.lens.lens_model import parameter_value, with_parameters
from optomech.view.lens.lens_search import solve


@pytest.fixture
def lens():
    return dict(
        name="Asphere", N=2, pupil=4, stop=1, rays=200,
        R1=50, T1=3, M1="N-BK7", D1=8, K1=0, A1=[0, 1e-6],
        R2=None, T2=91, M2="Air", D2=8, K2=0,
        spec=dict(fields=[[0, 0], [2, 0]], waves=[486.1, 587.6, 656.3], primary=2, ww=[0, 2, 3], fw=[1, 0]),
    )


VARIABLES = [
    dict(surface=1, vary="radius", bounds=[45, 55]),
    dict(surface=2, vary="thickness", bounds=[88, 99]),
    dict(surface=1, vary="a4", bounds=[-1e-5, 1e-5]),
]


@pytest.mark.parametrize("expr", ["worst + .2 * mean", "S1 + B * mean / worst + S6", "power", "max(-B, -C)"])
def test_normalized_gradient(lens, expr):
    f = Formula(expr, {})
    numerical = []
    for v, key in zip(VARIABLES, ["R1", "T2", "A4_1"], strict=True):
        def probe(step):
            delta = step * (v["bounds"][1] - v["bounds"][0])
            return f(with_parameters(lens, {key: parameter_value(lens, key) + delta}))

        numerical.append((probe(1e-5) - probe(-1e-5)) / 2e-5)
    assert f.gradient(lens, VARIABLES) == pytest.approx(numerical, rel=1e-6, abs=2e-11)


def test_prescription_and_nonsmooth_gradients(lens):
    f = Formula("T2 + abs(R1) + A4_1 + track", {})
    assert f.gradient(lens, VARIABLES) == pytest.approx([10, 22, 2e-5])
    for expr in ("abs(T2-91)", "min(T2, 91)", "coverage"):
        assert Formula(expr, {}).gradient(lens, VARIABLES) is None
    assert Formula("mean", dict(min_ray_fraction=.9)).gradient(lens, VARIABLES) is None


@pytest.mark.parametrize("strategy", ["active-set", "projected"])
def test_solver_uses_gradients_and_keeps_scalar_score(lens, strategy):
    config = dict(optimization=200, verification=200, bounds={"T2": [88, 99]}, strategy=strategy, custom=True)
    for expr, path in [("worst + .2 * mean", "analytical"), ("coverage + mean", "numerical")]:
        result = solve(lens, dict(config, formula=expr))
        run = result["run"]
        assert run["jacobians"][path] > 0
        assert run["merit"] < run["initial_merit"]
        assert np.isclose(run["merit"], Formula(expr, {})(result["design"]["p"]))


def test_prefix_reuse_invalidates_on_lens_or_condition_change(lens):
    formula = Formula("mean", {})
    focus = VARIABLES[1:2]
    assert formula.gradient(lens, focus) is not None
    for change in [dict(T2=93), dict(R1=49), dict(_thermal_dn=0.003), dict(T2=92)]:
        design = dict(lens, **change)
        actual = formula.gradient(design, focus)
        expected = Formula("mean", {}).gradient(design, focus)
        assert actual is not None and actual == pytest.approx(expected)
    assert len(formula._workspaces) == 2
    assert any(d.reuses for d, _ in formula._workspaces.values())
