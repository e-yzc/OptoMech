"""Compare the local bench model to complete non-sequential retraces."""

import numpy as np
import pytest

from optomech.optimize.solver import _jacobian, _Problem, _residuals


def folded(rays=51):
    return dict(
        sources=[dict(name="beam", type="collimated", diameter=4, rays=rays, wavelength_nm=550,
                      position=[-40, 0, 0], axis=[1, 0, 0])],
        elements=[
            dict(name="lens", type="lens", diameter=12, r1=30, r2=-40, thickness=4,
                 material=1.55, position=[-20, .2, 0], yaw_deg=.2, pitch_deg=.3),
            dict(name="fold", type="mirror", diameter=15, position=[0, 0, 0], yaw_deg=-45, pitch_deg=0),
            dict(name="camera", type="detector", position=[0, 20, 0], axis=[0, 1, 0], size=[12, 12])],
        optimize=dict(variables=[dict(of=name, vary=key, min=value-1, max=value+1) for name, key, value in [
            ("lens", "yaw_deg", .2), ("lens", "z", 0), ("fold", "pitch_deg", 0),
            ("fold", "yaw_deg", -45), ("camera", "y", 20)]],
            targets=[dict(at="camera", measure="centroid_mm", target=[0, 0], tolerance=.01),
                     dict(at="camera", measure="rms_radius_mm", target=0, tolerance=.02)]))


def test_disagreeing_replay_uses_numerical_probes(monkeypatch):
    from optomech.optimize import path_derivatives

    problem = _Problem(folded())
    x = [0.] * len(problem.variables)
    run = problem.run(x)
    blocks = _residuals(problem, run)
    replay = path_derivatives._replay

    def displaced(*args):
        data = replay(*args)
        data[0][:, 0] += .01
        return data

    monkeypatch.setattr(path_derivatives, "_replay", displaced)
    assert path_derivatives.jacobian(problem, run) is None
    actual = _jacobian(problem, x, run, blocks)
    problem.path_derivatives = False
    np.testing.assert_allclose(actual, _jacobian(problem, x, run, blocks))


@pytest.mark.parametrize("radius", [0., .1])
def test_folded_path(radius):
    data = folded()
    data["optimize"]["targets"][1]["target"] = radius
    problem = _Problem(data)
    x = np.zeros(len(problem.variables))
    run = problem.run(x)
    blocks = _residuals(problem, run)
    assert problem.path_derivatives and blocks is not None
    calls = problem.run_many

    def no_probes(*args, **kwargs):
        pytest.fail("unexpected numerical probes")

    problem.run_many = no_probes
    jac = _jacobian(problem, x.tolist(), run, blocks)
    problem.run_many = calls
    for column, step in zip(jac.T, np.eye(len(x))*1e-5):
        high, low = [np.concatenate(_residuals(problem, problem.run(y))) for y in (x+step, x-step)]
        np.testing.assert_allclose(column, (high-low)/2e-5, atol=2e-7, rtol=2e-6)
