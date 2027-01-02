"""Share only compatible field fits, keeping returned arrays independent of future measurements."""

from importlib import import_module

import numpy as np
import pytest

from optomech import scene_from_dict, trace, wave
from optomech.analysis.report import fields, wave_report
from optomech.view.bench.profiles import profile

grids = import_module("optomech.wave.moments")


def _beam():
    return wave.Beamlets(np.zeros((1, 2)), np.array([[0.002, 0.]]), np.zeros(1), np.array([0.1j * np.eye(2)]),
                         np.ones(1, complex), 1000., np.ones(1))


def test_moment_cache_tracks_beam_changes_and_keeps_grids_distinct(monkeypatch):
    b = _beam()
    original = wave.moments(b, final=64)
    assert original.tilt[0] == pytest.approx(0.002)
    original.centre[:] = 99
    with monkeypatch.context() as m:
        m.setattr(grids, "field_at", lambda *a: pytest.fail("repeated the window fit"))
        m.setattr(grids, "field", lambda *a, **k: pytest.fail("repeated the final grid"))
        pos = wave.moments(b, final=64, grad=False)
        assert pos.centre == pytest.approx([0, 0])
        assert np.isnan(pos.tilt).all() and pos.u is None and pos.m is None
        pos.x2[:] = 99
        np.testing.assert_array_equal(wave.moments(b, final=64).x2, original.x2)
    b.axis_sign = -1
    assert wave.moments(b, final=64).tilt[0] == pytest.approx(-0.002)
    b.q[:, 0] += 3
    assert wave.moments(b, final=64).centre == pytest.approx([3, 0])
    for n in range(20, 25):
        wave.moments(b, final=n)
    assert b._moments is not None and set(b._moments.summaries) == {64}


def test_caustic_reuse_keeps_outputs_detached(monkeypatch):
    b = _beam()
    first = wave.caustic(b)
    width = first.here.copy()
    first.here[:] = 0
    with monkeypatch.context() as m:
        m.setattr(grids, "iso_window", lambda *a, **k: pytest.fail("recomputed a caustic"))
        np.testing.assert_array_equal(wave.caustic(b).here, width)
    b.c[:] *= 2
    assert wave.caustic(b).power == pytest.approx(4 * first.power)


def test_tiles_preserve_off_axis_image_and_moments(monkeypatch):
    # Two incoherent copies on a rotated grid. The outer tiles can carry almost no light.
    b = wave.Beamlets(np.array([[5., -3.], [5.13, -2.9]]), np.array([[.015, -.014], [.02, .015]]),
                      np.zeros(2), np.tile([[.1 + .5j, .02 + .12j], [.02 + .12j, .1 + .9j]], (2, 1, 1)),
                      np.array([.7, .9j]), 50., np.ones(2), pol=np.eye(2, dtype=complex), copy=np.arange(2))
    expected = wave.moments(b, final=47)
    image = wave.intensity(b, 5., -3., 1., 1., 47)
    monkeypatch.setattr(import_module("optomech.wave.field"), "_TILE", 19)
    actual = wave.moments(b, final=47)
    np.testing.assert_array_equal(wave.intensity(b, 5., -3., 1., 1., 47), image)
    for key in ("centre", "power", "tilt", "x2", "xt", "t2", "w", "m", "u"):
        np.testing.assert_allclose(getattr(actual, key), getattr(expected, key), rtol=1e-11, atol=1e-14)


def test_profile_and_report_share_the_trace_fit(monkeypatch):
    scene = scene_from_dict({
        "sources": [dict(name="laser", type="gaussian", position=[0, 0, 0], axis=[1, 0, 0],
                         rays=200, wavelength_nm=633, waist_diameter=1)],
        "elements": [dict(name="out", type="detector", position=[25, 0, 0], axis=[1, 0, 0], diameter=20)],
    })
    result = trace(scene, wave=True)
    grids_used = []
    measure = grids._measure_grid

    def record(b, fit, final, grad):
        grids_used.append((final, grad))
        return measure(b, fit, final, grad)

    monkeypatch.setattr(grids, "_measure_grid", record)
    out = profile(scene, result, "out", "laser", "both", "field")
    assert len(out["image"]) == 181
    assert out["wave"] == wave_report(result.detector_hits["out"], fields(result))
    assert grids_used == [(128, True)]
