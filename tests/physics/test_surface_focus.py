"""Bounded axial focus of a perfect reflecting paraboloid."""

import math

import pytest

from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System


@pytest.mark.parametrize(("bounds", "expected"), [((-35, -10), -20), ((-35, -25), -25)])
def test_paraboloid_focus(bounds, expected):
    # Sag = -r²/(4f) sends every axial ray to z = -f.
    system = System(
        "paraboloid",
        6,
        [550],
        [
            Face(thickness=math.inf),
            Face(stop=True, semi_diameter=3, mirror=True, a2=-1 / 80, thickness=-30),
            Face(),
        ],
    )
    prepared = PreparedPrescription(system, rays=91)
    solved, result = prepared.focus(bounds, batch_size=17)
    assert solved.surfaces[1].thickness == pytest.approx(expected, abs=1e-12)
    assert system.surfaces[1].thickness == -30
    assert result["at_bound"] == (expected == -25)
    assert result["rms_mm"] < result["initial_rms_mm"]
    if expected == -20:
        assert result["rms_mm"] < 1e-12
