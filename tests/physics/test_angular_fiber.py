"""Single coherent angular projection versus closed forms and resolved GPX12-018 fields."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech import scene_from_dict
from optomech.analysis.axisymmetric import _scan, fiber_scan
from optomech.scene import SceneError

EXAMPLE = Path(__file__).parents[2] / "examples/plates/fiber_scan.yaml"
optional = pytest.mark.skipif(importlib.util.find_spec("hcipy") is None, reason="optional HCIPy backend")


@optional
def test_spherical_aberration_balances_defocus_in_one_integral():
    from scipy.special import erfcx

    # Matched Gaussian angular amplitudes. Their product is exp(-u), u = beta sin²(theta).
    # The integral exp(-u + i*a*u² - i*b*u) on the positive half line has this erfcx form.
    a = .25
    beta = 1e6  # keep the difference between 1-cos(theta) and sin²(theta)/2 negligible
    lam = .0008
    k = 2*math.pi/lam
    u = np.linspace(0, 24, 12001)
    t = u/beta
    directions = np.stack([np.sqrt(t), np.zeros_like(t), np.sqrt(1-t)], axis=1)
    weights = np.exp(-u)
    weights[[0, -1]] *= .5
    defocus = [0., .7, 2.]
    rows = _scan(directions, a*u**2/k, weights, lam, math.sqrt(2*beta)/k, [2*beta*b/k for b in defocus])
    root = np.sqrt(-1j*a)
    for row, b in zip(rows, defocus, strict=True):
        expected = abs(math.sqrt(math.pi)/(2*root)*erfcx((1+1j*b)/(2*root)))**2
        assert row["coupling"] == pytest.approx(expected, abs=5e-6)
    assert rows[1]["coupling"] > rows[0]["coupling"] > rows[2]["coupling"]


@optional
@pytest.mark.parametrize("lens_x, expected", [(282.2114, (.295284, .486792)), (282.3115, (.649436, .673138))])
def test_fast_singlet_against_4600_ray_field(lens_x, expected):
    data = yaml.safe_load(EXAMPLE.read_text())
    data["elements"][0]["position"][0] = lens_x
    scene = scene_from_dict(data)
    for src, value in zip(scene.sources, expected, strict=True):
        result = fiber_scan(scene, "fiber", src.name, [-.05, 0, .05])
        row = result["samples"][1]
        assert row["coupling"] == pytest.approx(value, abs=.02)
        assert row["coupled_power"] == pytest.approx(row["coupling"]*result["received_power"])


@pytest.mark.parametrize("change, error", [
    ({"position": [282, .01, 75]}, "coaxial"), ({"axis": [1, .01, 0]}, "coaxial")])
def test_refuse_nonradial_beam(change, error):
    data = yaml.safe_load(EXAMPLE.read_text())
    data["elements"][0].update(change)
    with pytest.raises(SceneError, match=error):
        fiber_scan(scene_from_dict(data), "fiber", "beam_a")


@optional
def test_reject_phase_aliasing_and_clipping():
    data = yaml.safe_load(EXAMPLE.read_text())
    with pytest.raises(SceneError, match="phase"):
        fiber_scan(scene_from_dict(data), "fiber", "beam_a", [5])
    data["elements"][1]["diameter"] = .01
    with pytest.raises(SceneError, match="unclipped"):
        fiber_scan(scene_from_dict(data), "fiber", "beam_a")
