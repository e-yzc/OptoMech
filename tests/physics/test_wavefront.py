"""Wavefront error from optical path: a plane wave in phase at a focus, defocus, tilt, a hyperbolic face."""

import math

import pytest
from physics_bench import CHIEF_ONLY, HYPERBOLA, det, ideal, run

# ---------------------------------------------------------------- wavefront


def test_ideal_lens_brings_a_plane_wave_to_its_focus_in_phase():
    f = 3.0
    d = run([ideal(10, f), det(10 + f, diameter=1)], source={**CHIEF_ONLY, "diameter": 4.9, "rays": 400})["detectors"]["det"]
    assert d["mean_opl_mm"] == pytest.approx(10 + f, abs=1e-9)  # every ray, so the mean too
    assert (d["wavefront_rms_waves"], d["wavefront_reference"]) == (pytest.approx(0, abs=1e-9), "focus")


def test_wavefront_error_of_a_defocused_spot():
    # A perfect wave converging on a point `shift` short of the detector. Against a wave converging on the detector,
    # a ray at angle t to the axis is off by shift * cos(t). With cos(t) = f / sqrt(f^2 + u) and u = h^2 spread
    # evenly over [0, a^2], the mean and mean square of cos(t) have closed forms.
    f, a, shift, wl = 100.0, 5.0, 0.5, 633.0
    d = run([ideal(10, f, diameter=12), det(10 + f + shift)],
            source={**CHIEF_ONLY, "diameter": 2 * a, "rays": 4000, "wavelength_nm": wl})["detectors"]["det"]
    mean = 2 * f / a ** 2 * (math.hypot(f, a) - f)
    mean_square = f ** 2 / a ** 2 * math.log(1 + a ** 2 / f ** 2)
    assert d["wavefront_reference"] == "focus"
    assert d["wavefront_rms_waves"] == pytest.approx(shift * math.sqrt(mean_square - mean ** 2) / (wl * 1e-6), rel=2e-3)


def test_wavefront_error_of_a_spherical_wave_against_a_plane():
    # A point source 20 m away is reported as collimated. Its wave is a sphere of that radius: at height h the path
    # is longer by h^2 / (2 R), up to terms (a / R)^2 smaller. With h^2 spread evenly over [0, a^2] that has an
    # RMS of a^2 / (2 R sqrt(12)): the textbook defocus term.
    R, a, wl = 20_000.0, 5.0, 633.0
    src = {"name": "src", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0],
           "half_angle_deg": math.degrees(math.atan(a / R)), "wavelength_nm": wl, "rays": 4000}
    d = run([det(R, diameter=20)], source=src)["detectors"]["det"]
    assert (d["collimated"], d["wavefront_reference"]) == (True, "plane")
    assert d["wavefront_rms_waves"] == pytest.approx(a ** 2 / (2 * R * math.sqrt(12)) / (wl * 1e-6), rel=2e-3)


def test_a_tilted_plane_wave_has_tilt_and_no_wavefront_error():
    angle = math.radians(1.5)
    src = {**CHIEF_ONLY, "axis": [math.cos(angle), math.sin(angle), 0], "diameter": 4, "rays": 300}
    d = run([det(50)], source=src)["detectors"]["det"]
    assert d["tilt_mrad"] == pytest.approx([1e3 * math.tan(angle), 0], abs=1e-6)
    assert (d["wavefront_rms_waves"], d["wavefront_reference"]) == (pytest.approx(0, abs=1e-6), "plane")


def test_hyperbolic_face_focuses_in_phase():
    r, n, t, x0 = HYPERBOLA["r"], HYPERBOLA["n"], HYPERBOLA["t"], 20.0
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": math.inf, "r2": -r, "conic2": -n * n}
    src = {**CHIEF_ONLY, "diameter": 16, "rays": 500}
    d = run([lens, det(x0 + t / 2 + r / (n - 1))], source=src)["detectors"]["det"]
    assert d["wavefront_rms_waves"] == pytest.approx(0, abs=1e-6)
    spherical = run([{**lens, "conic2": 0.0}, det(x0 + t / 2 + r / (n - 1))], source=src)["detectors"]["det"]
    assert spherical["wavefront_rms_waves"] > 1


def test_point_source_collects_the_area_fraction_of_a_projected_disk():
    source = {"name": "s", "type": "point", "position": [0, 0, 0], "axis": [1, 0, 0],
              "half_angle_deg": 57, "wavelength_nm": 633, "rays": 4000}
    radius = 10 * math.tan(math.radians(30))
    measured = run([det(10, diameter=2 * radius)], source=source)["detectors"]["det"]["power"]
    expected = (math.tan(math.radians(30)) / math.tan(math.radians(57))) ** 2
    assert measured == pytest.approx(expected, abs=1 / source["rays"])
