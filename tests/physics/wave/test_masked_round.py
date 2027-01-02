"""The round-pupil moments by a Hankel transform (`wave.masked_round`) against the 2-D sum and the closed form."""

import math
import statistics
import time

import numpy as np
import pytest
from physics_bench import LAM
from test_wave_cut_beams import _cut_focus_iso, clipped_fibre

from optomech import scene_from_dict
from optomech.wave.launch import FieldError
from optomech.wave.masked import Pupil, focal_pupil, masked_moments
from optomech.wave.masked_round import bessel_j0, round_moments

KEYS = ("beam_diameter_mm", "waist_diameter_mm", "waist_shift_mm", "rayleigh_range_mm", "m2")


def _pupil(ratio, rays=4000):
    """The pupil `focal_pupil` selects for the round clipped-fibre scene, its aperture `ratio` local beam radii."""
    els, src, _ = clipped_fibre("position", ratio * math.hypot(1, 20 * LAM / math.pi), rays)
    pupil = focal_pupil(scene_from_dict({"elements": els, "sources": [src]}), "fibre")
    assert pupil is not None and pupil.knife_axis is None
    return pupil


def test_bessel_j0_against_tabulated_values():
    # Abramowitz and Stegun, table 9.1 (and the zeros of J0), to the 5e-8 of the polynomial fits.
    x = np.array([0, 0.5, 1, 2, 3, 5, 10, 20, 50, 100])
    expected = np.array([1.0, 0.9384698072, 0.7651976866, 0.2238907791, -0.2600519549, -0.1775967713, -0.2459357645,
                         0.1670246643, 0.0558123277, 0.0199858503])
    zeros = np.array([2.404825557695773, 5.520078110286311, 8.653727912911012, 30.634606468431976])
    assert np.allclose(bessel_j0(x), expected, atol=5e-8, rtol=0)
    assert np.allclose(bessel_j0(zeros), 0, atol=5e-8)
    assert np.allclose(bessel_j0(-x), expected, atol=5e-8, rtol=0)  # even
    assert abs(bessel_j0(np.array([3 - 1e-9]))[0] - bessel_j0(np.array([3 + 1e-9]))[0]) < 5e-8  # the two fits join
    grid = np.linspace(0, 700, 5000).reshape(50, 100)  # a 2-D array keeps its shape
    got = bessel_j0(grid)
    assert got.shape == grid.shape
    far = grid > 3  # J0 never exceeds its asymptotic envelope sqrt(2 / pi x) by more than the fit's error
    assert np.all(np.abs(got[far]) <= np.sqrt(2 / (np.pi * grid[far])) + 5e-8)


# A pupil cut at 0.7 and 1.0 beam radii has a staircase edge on the 2-D sum's 1024 grid, which moves its far planes by
# 2e-3 and its waist shift by a third (see the module docstring); there the two agree to that, and from 1.9 radii up,
# where the edge is in the Gaussian's tail, to 1e-4.
@pytest.mark.parametrize("a, rel", [
    pytest.param(0.7, 5e-3, marks=pytest.mark.slow), pytest.param(1.0, 5e-3, marks=pytest.mark.slow),
    (1.9, 1e-4), (3.0, 1e-4),
])
def test_round_moments_match_the_two_dimensional_sum(a, rel):
    pupil = _pupil(a)
    got, ref = round_moments(pupil), masked_moments(pupil)
    assert set(got) == set(ref) and got["axes_deg"] == ref["axes_deg"] == 0.0
    for key in KEYS:
        assert got[key].shape == ref[key].shape == (2,)
        if key == "waist_shift_mm":  # a small difference of the three planes: 3% of the Rayleigh range
            assert got[key] == pytest.approx(ref[key], abs=0.03 * ref["rayleigh_range_mm"][0])
        else:
            assert got[key] == pytest.approx(ref[key], rel=rel), key
    assert got["beam_diameter_mm"][0] == got["beam_diameter_mm"][1]  # round: the same along both axes


@pytest.mark.parametrize("a", [1.0] + [pytest.param(a, marks=pytest.mark.slow) for a in (0.7, 1.5, 2.0, 3.0)])
def test_round_moments_match_the_closed_form_of_a_cut_beam(a):  # the closed form takes 4 s itself
    # No distance from the waist to the stop and none to the lens: the closed form's own geometry.
    pupil = Pupil(1.0, LAM, 0.0, 0.0, 50.0, a, None)
    diameter, m2 = _cut_focus_iso(a)
    got = round_moments(pupil)
    assert got["beam_diameter_mm"] == pytest.approx(diameter, rel=0.02)
    assert got["m2"] == pytest.approx(m2, rel=0.02)


def test_round_moments_time_and_errors():
    pupil = _pupil(1.0)
    round_moments(pupil)  # one warm call: the Gauss-Legendre nodes are found once per size
    times = []
    for _ in range(5):
        start = time.perf_counter()
        round_moments(pupil)
        times.append(time.perf_counter() - start)
    # 20 to 30 ms here, against 3.5 s for the 2-D sum; 0.2 s leaves room for a loaded machine (-n auto)
    assert statistics.median(times) < 0.2, times
    with pytest.raises(FieldError, match="knife"):
        round_moments(Pupil(1.0, LAM, 0.0, 0.0, 50.0, 1.0, 0))
    with pytest.raises(FieldError, match="no opening"):
        round_moments(Pupil(1.0, LAM, 0.0, 0.0, 50.0, 0.0, None))
    assert math.isfinite(round_moments(Pupil(1.0, LAM, 0.0, 0.0, 50.0, 1.0, None))["m2"][0])
