"""Scalar placement uses the first monitor crossing, including on folded paths."""

from math import sqrt
from pathlib import Path

import pytest
import yaml

from optomech.optimize.solver import optimize_dict


def _double_pass():
    data = yaml.safe_load(Path("examples/worst_field.yaml").read_text())
    camera = data["elements"][0]
    camera.update(position=[0, 0, -1], axis=[0, 0, -1], size=[20, 20])
    data["elements"].extend([
        dict(name="probe", type="monitor", position=[0, 0, 4], axis=[0, 0, 1], size=[20, 20]),
        dict(name="fold", type="mirror", position=[0, 0, 8], axis=[0, 0, 1], diameter=20),
    ])
    data["optimize"]["variables"] = [dict(of="probe", vary="z", min=2, max=6)]
    return data


def _first_radius(z):
    # The far fan limits the outward spot over [2, 6]. Its three offsets are 0 and ±0.2(12-z).
    return sqrt(2 / 3) * 0.2 * (12 - z)


def test_monitor_objective_uses_first_crossing_during_search_and_verification():
    data = _double_pass()
    data["optimize"]["objective"]["at"] = "probe"
    del data["optimize"]["constraints"]
    result, solved = optimize_dict(data, summarize=False)
    assert result["initial_objective"] == pytest.approx(_first_radius(4))
    assert result["converged"] and result["valid"] and result["feasible"]
    assert solved["elements"][1]["position"][2] == pytest.approx(6)
    assert result["objective"] == pytest.approx(_first_radius(6))


def test_monitor_constraint_moves_probe_when_camera_spot_is_constant():
    data = _double_pass()
    data["optimize"]["constraints"][0].update(at="probe", max=1.0)
    result, solved = optimize_dict(data, summarize=False)
    z = solved["elements"][1]["position"][2]
    assert result["converged"] and result["valid"] and result["feasible"]
    assert _first_radius(z) <= 1.0
    assert result["constraints"][0]["value"] == pytest.approx(_first_radius(z))
