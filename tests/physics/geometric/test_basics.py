"""Geometric optics against closed forms: indices, a fold mirror, optical path, a tilted window, a thick lens, a
concave mirror, splitter power."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, run

from optomech.parts.materials import refractive_index


@pytest.mark.parametrize("material, nd", [("N-BK7", 1.5168), ("N-SF11", 1.78472), ("fused silica", 1.45846)])
def test_refractive_index_at_d_line(material, nd):
    n = refractive_index(material, np.array([0.5876], dtype=np.float64))
    assert n.item() == pytest.approx(nd, abs=2e-5)


def test_fold_mirror_turns_beam_90_degrees():
    out = run([
        {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4},
        det(100, 50, axis=(0, 1, 0)),
    ], source=CHIEF_ONLY)
    d = out["detectors"]["det"]
    assert d["power"] == pytest.approx(1.0)
    assert d["centroid_mm"] == pytest.approx([0, 0], abs=1e-9)
    assert d["mean_opl_mm"] == pytest.approx(150.0, abs=1e-3)


def test_optical_path_through_window():
    out = run([
        {"name": "W", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "r1": math.inf, "r2": math.inf,
         "thickness": 10, "diameter": 25, "material": 1.5},
        det(100),
    ])
    assert out["detectors"]["det"]["mean_opl_mm"] == pytest.approx(90 + 1.5 * 10, abs=1e-9)


def test_tilted_window_displaces_beam():
    theta, thick, n = math.radians(30), 10.0, 1.5
    out = run([
        {"name": "W", "type": "lens", "position": [50, 0, 0], "yaw_deg": 30, "r1": math.inf, "r2": math.inf,
         "thickness": thick, "diameter": 25, "material": n},
        det(100),
    ], source=CHIEF_ONLY)
    expected = thick * math.sin(theta) * (1 - math.cos(theta) / math.sqrt(n * n - math.sin(theta) ** 2))
    d = out["detectors"]["det"]
    assert abs(d["centroid_mm"][0]) == pytest.approx(expected, abs=1e-6)
    assert d["divergence_rms_mrad"] == pytest.approx(0, abs=1e-6)


def test_thick_lens_back_focal_length():
    r1, r2, t, n = 50.0, -50.0, 5.0, 1.5
    efl = 1 / ((n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2)))
    bfl = efl * (1 - (n - 1) * t / (n * r1))
    out = run([
        {"name": "L", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "r1": r1, "r2": r2,
         "thickness": t, "diameter": 25, "material": n},
        det(40),
    ])
    focus_x = 40 + out["detectors"]["det"]["best_focus_shift_mm"]
    assert focus_x - (20 + t / 2) == pytest.approx(bfl, abs=1e-4)


def test_concave_mirror_focuses_at_half_radius():
    src = {"name": "src", "type": "collimated", "position": [50, 0, 0], "axis": [1, 0, 0],
           "diameter": 0.02, "wavelength_nm": 633, "rays": 50}
    out = run([
        {"name": "M", "type": "mirror", "position": [100, 0, 0], "axis": [-1, 0, 0], "diameter": 25, "radius": 200},
        det(20, axis=(-1, 0, 0)),  # the reflected light travels -x
    ], source=src)
    assert out["detectors"]["det"]["best_focus_shift_mm"] == pytest.approx(20.0, abs=1e-4)  # focus at x = 0


def test_beamsplitter_conserves_power():
    out = run([
        {"name": "BS", "type": "beamsplitter", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4, "reflectance": 0.3},
        det(200, name="T"),
        det(100, 100, axis=(0, 1, 0), name="R"),
    ])
    assert out["detectors"]["T"]["power"] == pytest.approx(0.7)
    assert out["detectors"]["R"]["power"] == pytest.approx(0.3)


def test_lossy_beamsplitter_uses_vendor_split():
    out = run([
        {"name": "BS", "part": "BS013", "position": [100, 0, 0], "yaw_deg": 135},
        det(200, name="T"),
        det(100, 100, axis=(0, 1, 0), name="R"),
    ])
    assert out["detectors"]["T"]["power"] == pytest.approx(0.47)
    assert out["detectors"]["R"]["power"] == pytest.approx(0.47)
