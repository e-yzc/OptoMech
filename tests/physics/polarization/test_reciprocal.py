"""Reciprocity in a transverse plane. Backward fields propagate physically toward the source."""

import math

import numpy as np
import pytest

from optomech import SceneError, scene_from_dict, trace
from optomech.analysis.reciprocal import reciprocal_coupling, reciprocal_overlap


@pytest.mark.parametrize("w,dx,kx,q", [(1., 0., 0., 0.), (.65, 0., 0., 0.), (1., .3, 0., 0.),
                                        (1., 0., 1.5, 0.), (1., 0., 0., .8)])
def test_gaussian_mismatch(w, dx, kx, q):
    axis = np.linspace(-6, 6, 181)
    x, y = np.meshgrid(axis, axis)
    r2 = x*x + y*y
    # Common curvature and circular polarization cancel only for a bilinear product.
    f = np.exp((-1 + .9j) * r2)[..., None] * np.array([1, -1j]) / math.sqrt(math.pi)
    b = np.exp(-((x-dx)**2 + y*y)/w**2 + 1j*((q-.9)*r2 + kx*x))
    back = b[..., None] * np.array([1, 1j]) / (math.sqrt(math.pi)*w)
    area = (axis[1] - axis[0])**2
    a = reciprocal_overlap(f, back, area)
    expected = (2*w/(1+w*w))**2 * math.exp(-dx*dx - kx*kx/4) / (1 + q*q/4)
    assert abs(a)**2 == pytest.approx(expected, abs=1e-12)
    assert abs(reciprocal_overlap(f, back.conj(), area)) < 1e-15
    if not dx and not kx:
        assert abs(reciprocal_overlap(f, back*x[..., None], area)) < 1e-15


def bench(*, analyzer=False, reverse=False, pupil_diameter=8, lens_diameter=10, offset=0., fc=False):
    src = dict(name="src", type="gaussian", position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=780,
               waist_diameter=1, rays=300, power=.7, polarization={"circular": "right"})
    pupil = dict(name="pupil", type="monitor", axis=[-1 if reverse else 1, 0, 0], position=[10, 0, 0], diameter=pupil_diameter)
    out = dict(name="out", type="detector", axis=[1, 0, 0], position=[40, 0, offset], diameter=8,
               mode_field_diameter=.000780*20*2/(.5*math.pi))
    if fc:
        out = dict(name="out", part="SM1FC", fiber="780HP", fiber_end={"fiber_index": 1.45},
                   axis=[1, 0, 0], position=[40, 0, 0])
    lens = dict(name="L", type="ideal_lens", position=[20, 0, 0], axis=[1, 0, 0],
                diameter=lens_diameter, housing_diameter=12, focal_length=20)
    pol = dict(name="P", type="polarizer", position=[15, 0, 0], axis=[1, 0, 0], diameter=10,
               transmission_axis_deg=0, transmittance=.8)
    return scene_from_dict(dict(sources=[src], elements=[pupil, lens, out] + ([pol] if analyzer else [])))


@pytest.mark.parametrize("analyzer,reverse", [(False, False), (True, False), (False, True)])
def test_direct_and_reciprocal_include_losses_and_keep_handedness(analyzer, reverse):
    scene = bench(analyzer=analyzer, reverse=reverse)
    result = reciprocal_coupling(scene, "src", "pupil", "out", width_mm=4, samples=64,
                                 direction="backward" if reverse else "forward")
    assert result["diagnostics"] == []
    assert result["pupil_power"] == pytest.approx(.7)
    assert result["coupled_power"] == pytest.approx(.28 if analyzer else .7, abs=.0001)
    assert result["direct_coupled_power"] == pytest.approx(result["coupled_power"], abs=.0001)
    for ex, ey in (result["amplitudes"], result["direct_amplitudes"]):
        assert ey/ex == pytest.approx(0 if analyzer else -1j, abs=1e-7)
    assert scene.elements[0].surfaces[0].monitor_direction == "both"


def test_wrong_crossing_and_bad_sampling_do_not_silently_report_a_null():
    scene = bench()
    with pytest.raises(SceneError, match="illuminated field"):
        reciprocal_coupling(scene, "src", "pupil", "out", width_mm=4, direction="backward")
    result = reciprocal_coupling(scene, "src", "pupil", "out", width_mm=.1, samples=16)
    assert any("grid" in note for note in result["diagnostics"])
    assert result["coupling"] < .01
    scene.sources[0].polarization = None
    with pytest.raises(SceneError, match="polarized"):
        reciprocal_coupling(scene, "src", "pupil", "out", width_mm=4)


def test_require_analyzer_upstream_of_pupil():
    with pytest.raises(SceneError, match="P then pupil"):
        reciprocal_coupling(bench(analyzer=True), "src", "pupil", "out", width_mm=4, analyzer="P")


def test_reverse_mode_inverts_detector_rotation_for_skew_rays():
    scene = bench()
    scene.elements = scene.elements[:1]
    src = scene.sources[0]
    src.waist_diameter = .005
    src.polarization = (1+0j, 0j)

    def detected():
        rows = trace(scene).detector_hits["pupil"]
        j = rows["jones"]
        return j[:, 1] / j[:, 0]

    # Ordinary launch projects x into the transverse plane. The receiver
    # instead aligns by shortest rotation, giving a distinct skew-ray basis.
    ordinary = detected()
    assert np.max(np.abs(ordinary)) > 1e-3
    src.reciprocal_basis = True
    assert np.max(np.abs(detected())) < 1e-13
    src.reciprocal_basis = False
    np.testing.assert_allclose(detected(), ordinary)


def test_partial_monitor_without_analyzer_is_rejected():
    # A passive monitor can miss light that still reaches the receiving fibre.
    with pytest.raises(SceneError, match="pupil then out"):
        reciprocal_coupling(bench(pupil_diameter=.5), "src", "pupil", "out", width_mm=4, samples=64)


def test_clipped_relay_propagates_quality_warnings_in_both_directions():
    result = reciprocal_coupling(bench(lens_diameter=.65), "src", "pupil", "out", width_mm=4, samples=64)
    for label in ("Forward", "Reverse x", "Reverse y"):
        assert any(note.startswith(label) and "blurred" in note for note in result["diagnostics"])


def test_weak_off_axis_collection_warns_on_relative_disagreement():
    result = reciprocal_coupling(bench(offset=.04), "src", "pupil", "out", width_mm=4, samples=64)
    assert max(result["coupled_power"], result["direct_coupled_power"]) < .001 * result["pupil_power"]
    assert any("powers disagree" in note for note in result["diagnostics"])


def test_fc_guided_powers_include_fresnel_transmission_once():
    result = reciprocal_coupling(bench(fc=True), "src", "pupil", "out", width_mm=8, samples=96)
    transmission = 4*1.45 / 2.45**2
    assert result["facet_transmission"] == pytest.approx(transmission)
    for prefix in ("", "direct_"):
        assert result[prefix + "guided_power"] == pytest.approx(transmission * result[prefix + "coupled_power"])


def test_overlap_promotes_before_multiplication_and_cancellation():
    f = np.array([[1+1j, 1-1j]], dtype=np.complex64)
    b = np.array([[1+1e-8j, -1j]], dtype=np.complex64)
    assert reciprocal_overlap(f, b, 1) == pytest.approx((-1+1j)*1e-8, abs=1e-15)
    integers = np.array([[300, 0]], dtype=np.int16)
    assert reciprocal_overlap(integers, integers, 1/90000) == pytest.approx(1.)


@pytest.mark.parametrize("diameter", [.001, .0019])
def test_reverse_mode_obeys_gaussian_divergence_limit(diameter):
    from dataclasses import replace

    scene = bench()
    receiver = scene.elements[2]
    receiver.mode_field = replace(receiver.mode_field, constant=diameter)
    with pytest.raises(SceneError, match="out.*diverges"):
        reciprocal_coupling(scene, "src", "pupil", "out", width_mm=4, samples=64)
