"""The 1-D knife-edge moments (`wave.masked_knife`) against the 2-D Fresnel sum, the closed-form focus and the clock."""

import math
import statistics
import time

import numpy as np
import pytest
from physics_bench import LAM
from test_wave_cut_beams import _knife_focus, _knife_focus_iso

from optomech import scene_from_dict
from optomech.wave.masked import Pupil, focal_pupil, masked_moments
from optomech.wave.masked_knife import knife_moments

LOCAL_W = math.hypot(1, 19 * LAM / math.pi)  # beam radius at the stop of `_knife_focus` (19 mm from the waist)
KEYS = ("beam_diameter_mm", "waist_diameter_mm", "waist_shift_mm", "rayleigh_range_mm", "m2")


def _pupil(ratio, axis):
    return Pupil(1.0, LAM, 19.0, 1.0, 50.0, ratio * LOCAL_W, axis)


def _agree(ratio, axis):
    ref, got = masked_moments(_pupil(ratio, axis)), knife_moments(_pupil(ratio, axis))
    assert got.keys() == ref.keys() and got["axes_deg"] == ref["axes_deg"] == 0.0
    for key in KEYS:
        assert got[key].shape == ref[key].shape == (2,)
        assert got[key] == pytest.approx(ref[key], rel=1e-4), key


def test_the_knife_moments_are_the_two_dimensional_sum_on_the_cut_axis_and_the_other():
    _agree(0.5, 1)


@pytest.mark.slow
@pytest.mark.parametrize("ratio, axis", [(0.35, 0), (1.3, 1), (2.5, 0)])
def test_the_knife_moments_are_the_two_dimensional_sum_over_the_openings(ratio, axis):
    _agree(ratio, axis)


def test_a_pupil_from_a_scene_gives_the_same_moments():
    els, src = _knife_focus(0.5, 1000)
    pupil = focal_pupil(scene_from_dict({"elements": els, "sources": [src]}), "det")
    assert pupil is not None and pupil.knife_axis is not None
    got = knife_moments(pupil)
    assert got["beam_diameter_mm"] == pytest.approx(pupil.moments["beam_diameter_mm"], rel=1e-4)


@pytest.mark.parametrize("ratio", [
    pytest.param(0.35, marks=pytest.mark.slow), pytest.param(0.5, marks=pytest.mark.slow),
    pytest.param(1.0, marks=pytest.mark.slow), pytest.param(1.7, marks=pytest.mark.slow), 3.0])
def test_the_knife_focus_is_its_closed_form(ratio):
    # The closed-form reference is itself a slow 1-D sum (up to 25 s), so it is computed once per opening.
    diameter, m2 = _knife_focus_iso(ratio * LOCAL_W)
    for axis in (0, 1):
        got = knife_moments(_pupil(ratio, axis))
        uncut = 1 - axis
        assert got["beam_diameter_mm"][axis] == pytest.approx(diameter, rel=0.02)
        assert got["m2"][axis] == pytest.approx(m2, rel=0.02)
        assert got["beam_diameter_mm"][uncut] == pytest.approx(2 * LAM * 50 / math.pi, rel=0.02)
        assert got["m2"][uncut] == pytest.approx(1.0, abs=0.01)


def test_a_round_pupil_is_refused():
    from optomech.wave.launch import FieldError

    with pytest.raises(FieldError, match="knife"):
        knife_moments(Pupil(1.0, LAM, 19.0, 1.0, 50.0, 1.0, None))


def test_the_knife_moments_take_milliseconds_not_seconds():
    pupil = _pupil(0.5, 0)
    knife_moments(pupil)
    times = []
    for _ in range(5):
        start = time.perf_counter()
        knife_moments(pupil)
        times.append(time.perf_counter() - start)
    # about 36 ms here on a quiet machine, against 4 to 7 s for the 2-D sum; 0.2 s leaves room for a loaded one (-n auto)
    assert statistics.median(times) < 0.2, times
    assert np.isfinite(times).all()
