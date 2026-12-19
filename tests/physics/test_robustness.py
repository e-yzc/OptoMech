"""No NaN and no silent fallback: power checks, dark detectors, grazing hits, unsolvable merits, ray minima."""

import json
import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, FIBRE, HYPERBOLA, _asphere_at_origin, det, fibre_pair, gaussian, run, solve

from optomech import SceneError, scene_from_dict, summarize, trace

# ---------------------------------------------------------------- no NaN, no silent fallback


@pytest.mark.parametrize("power", [0, -1.0, float("nan"), float("inf"), True, "1"])
def test_source_power_must_be_positive_and_finite(power):
    with pytest.raises(SceneError, match="'power' must be a positive finite number"):
        scene_from_dict({"sources": [{**CHIEF_ONLY, "power": power}], "elements": [det(10)]})


def test_light_without_power_gives_a_dark_detector_not_nan():
    # A mirror of reflectance 0 still sends its rays on, with no power: there is no beam to measure.
    out = run([
        {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4, "reflectance": 0},
        det(100, 50, axis=(0, 1, 0)),
    ])
    assert out["detectors"]["det"] == {"rays": 50, "power": 0.0, "dark": True}
    json.dumps(out, allow_nan=False)


def grazing_hits(dz):
    """Two rays in a detector plane whose mean direction lies (nearly) in that plane."""
    d = np.array([[1.0, 0.0, dz], [1.0, 0.0, -dz]], dtype=np.float64)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return {"x": np.array([0.0, 1.0], dtype=np.float64), "y": np.zeros(2, dtype=np.float64), "dir": d,
            "opl": np.array([10.0, 10.0], dtype=np.float64), "power": np.ones(2, dtype=np.float64),
            "wavelength_nm": np.full((2,), 633.0, dtype=np.float64), "ray": np.arange(2)}


def test_beam_measures_stay_finite_at_grazing_incidence():
    from optomech.analysis import report as analysis

    for dz in (0.0, 1e-20):
        h = grazing_hits(dz)
        assert np.isfinite(analysis.measure(h, "tilt_mrad")).all()
        assert np.isfinite(analysis.wavefront_waves(h, "plane")).all()
        json.dumps(analysis.detector_report(h), allow_nan=False)


def test_measures_of_dark_hits_refuse_rather_than_return_nan():
    from optomech.analysis import report as analysis

    h = {**grazing_hits(0.1), "power": np.zeros(2, dtype=np.float64)}
    assert not analysis.lit(h)
    assert float(analysis.measure(h, "power")[0]) == 0
    for name in ("centroid_mm", "tilt_mrad", "rms_radius_mm"):
        with pytest.raises(ValueError, match="no power"):
            analysis.measure(h, name)


def test_a_field_that_sums_to_nothing_is_reported_not_nan():
    from optomech import wave

    hits = trace(scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(100, diameter=10)]})).detector_hits["det"]
    b = wave.groups(hits)[0]
    b.c = np.zeros_like(b.c)
    with pytest.raises(wave.FieldError, match="cannot be measured"):
        wave.beam(b)
    with pytest.raises(wave.FieldError):
        wave.mode_overlaps(b, 0.5)


def test_coupling_residuals_keep_their_length_when_a_source_is_lost():
    from optomech import wave

    scene = scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780, rays=400)], "elements": fibre_pair()})
    hits = trace(scene).detector_hits["fibre"]
    alone = wave.coupling_residuals(hits)
    assert alone.shape == (wave.RESIDUALS_PER_SOURCE,)
    # Source 1 was there at the start of a solve and is gone now: its block is all missed light.
    both = wave.coupling_residuals(hits, [0, 1])
    assert both.shape == (2 * wave.RESIDUALS_PER_SOURCE,)
    assert np.array_equal(both[:wave.RESIDUALS_PER_SOURCE], alone) and np.isfinite(both).all()


def test_optimizer_does_not_call_non_finite_merits_a_minimum(monkeypatch):
    from optomech.optimize import solver as opt

    assert opt._merit([np.array([math.nan])]) == math.inf
    assert opt._finite(np.array([[1.0, math.nan], [math.inf, 2.0]]))[1] == 2
    real = opt._residuals
    calls = {"n": 0}

    def poisoned(problem, run):  # the scene as written measures fine; every trial after it gives NaN
        calls["n"] += 1
        blocks = real(problem, run)
        return blocks if calls["n"] == 1 else [b * math.nan for b in blocks]

    monkeypatch.setattr(opt, "_residuals", poisoned)
    r, n, t, x0 = HYPERBOLA["r"], HYPERBOLA["n"], HYPERBOLA["t"], 20.0
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": math.inf, "r2": -r, "conic2": -n * n}
    result, _ = solve([lens, det(x0 + t / 2 + r / (n - 1) - 3.7)], [{"of": "det", "vary": "x", "range": 10}],
                      [{"at": "det", "measure": "rms_radius_mm"}])
    assert result["status"] == "numerical_error" and not result["converged"]
    assert any("without finding a minimum" in d for d in result["diagnostics"])


def test_ray_count_overrides_keep_the_wave_minimum():
    from optomech.scene import WAVE_MIN_RAYS, set_rays

    scene = scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(100)]})
    with pytest.raises(SceneError, match=f"at least {WAVE_MIN_RAYS}"):
        set_rays(scene, 50)
    with pytest.raises(SceneError, match="positive integer"):
        set_rays(scene, 0)
    set_rays(scene, WAVE_MIN_RAYS)
    assert scene.sources[0].rays == WAVE_MIN_RAYS
    plain = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [det(100)]})
    set_rays(plain, 3)  # a source whose field is not traced may have any number


# ---------------------------------------------------------------- robustness


def test_asphere_ray_leaving_one_wall_finds_the_far_wall():
    # sag z = A4 r^4 about a flat base: a ray in the plane z = h along +x, starting just inside the near wall at x0,
    # meets the far wall at x = (h / A4)^(1/4). Newton from the vertex settles on the near wall, behind the ray; the
    # root ahead must still be found.
    from optomech.engine import kernels as K

    A4, h = 1e-3, 1.0
    _, (sf, si, sa, sp) = _asphere_at_origin(0.0, 0.0, (A4,), 20.0)
    for x0 in (-5.6, -5.0, -4.0):
        expected = (h / A4) ** 0.25 - x0
        t_kernel = K._surface(0, x0, 0.0, h, 1.0, 0.0, 0.0, 1e-9, sf, si, sa, sp)[0]
        assert t_kernel == pytest.approx(expected, abs=1e-9)


def test_dark_detector_with_pixels_reports_without_a_centroid():
    # A camera behind a mirror of reflectance 0: rays arrive with no power, and there is nothing to give in pixels.
    a = {**CHIEF_ONLY, "rays": 20}
    b = {**CHIEF_ONLY, "name": "src2", "rays": 20, "position": [0, 1, 0]}
    scene = scene_from_dict({"sources": [a, b], "elements": [
        {"name": "M", "type": "mirror", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4, "reflectance": 0},
        {"name": "cam", "type": "detector", "position": [100, 50, 0], "axis": [0, 1, 0], "size": [20, 6],
         "pixel_um": 5.0}]})
    out = summarize(scene, trace(scene), collisions="primitives")
    cam = out["detectors"]["cam"]
    assert cam["dark"] and cam["pixel_um"] == 5.0 and "centroid_px" not in cam
    assert all(d["dark"] for d in cam["by_source"].values())
    json.dumps(out, allow_nan=False)


def test_beamlets_without_power_are_measured_as_nothing():
    from optomech import wave
    from optomech.analysis import report as analysis

    hits = trace(scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(100, diameter=10)]})).detector_hits["det"]
    b = wave.groups(hits)[0]
    b.weight = np.zeros_like(b.weight)
    assert wave.expansion_error(b) == 0.0
    with pytest.raises(wave.FieldError, match="no power"):
        wave.moments(b)
    assert np.isfinite(wave.intensity(b, 0, 0, 1, 1, 9)).all()
    dark = {**hits, "power": np.zeros_like(hits["power"])}
    report = analysis.wave_report(dark)
    assert report["beamlets"] == hits["x"].size and "beam_diameter_mm" not in report
    json.dumps(report, allow_nan=False)


def test_unsolvable_merit_is_written_as_null():
    from optomech.optimize.solver import _finite_or_none

    assert _finite_or_none(math.inf) is None and _finite_or_none(math.nan) is None
    assert _finite_or_none(0.1234567) == 0.123457
