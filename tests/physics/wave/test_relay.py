"""Compare a mounted pair of aspheres with the unit-magnification Gaussian limit."""

import math
from pathlib import Path

import pytest

from optomech import load_scene, physical_optics


def test_fibre_relay_with_transverse_and_axial_mode_offsets():
    scene = load_scene(Path(__file__).parents[3] / "examples" / "fiber_to_fiber.yaml")
    report = physical_optics(scene, "fiber_out", source="fiber_in", samples=256, solver="auto").report
    assert report["solver"] == "surface"
    # Overlap of equal Gaussian waists separated by 30 µm axially and (1, 2) µm laterally.
    # Allow for residual aberration and the finite, nonparaxial pupils of the real lenses.
    waist = .0025
    rayleigh = math.pi * waist**2 / .000780
    spread = 1 + (.030 / (2 * rayleigh))**2
    expected = math.exp(-(.001**2 + .002**2) / (waist**2 * spread)) / spread
    assert report["coupling"] == pytest.approx(expected, abs=.001)
    assert report["power"] == pytest.approx(.995**4, abs=.0005)
    assert report["coupled_power"] == pytest.approx(report["reciprocal_power"], abs=.0002)

    # A vanishing alignment perturbation must approach the axial solution.
    mesh = physical_optics(scene, "fiber_out", source="fiber_in", samples=256, solver="mesh").report
    assert mesh["coupling"] == pytest.approx(report["coupling"], abs=5e-5)
    assert mesh["power"] == pytest.approx(report["power"], abs=2e-4)

    clipped = physical_optics(scene, "fiber_out", source="fiber_in", samples=128, output_width_mm=.005).report
    assert "coupling_error" in clipped and "coupling" not in clipped and "reciprocal_power" not in clipped
