"""Gaussian beamlets against closed forms: free propagation, a focused waist, Airy, ISO caustic, field power."""

import math

import numpy as np
import pytest
from physics_bench import (
    CHIEF_ONLY,
    FIBRE,
    HYPERBOLA,
    LAM,
    det,
    fibre_pair,
    gaussian,
    run,
    spherically_aberrated_fibre,
    wave_at,
)

from optomech import SceneError, scene_from_dict, trace


@pytest.mark.parametrize("z, waist_position", [(100, 0), (1000, 0), (3000, 500), (100, 500)])
def test_gaussian_beam_grows_as_its_closed_form(z, waist_position):
    # w(z) = w0 sqrt(1 + (z / zR)^2), zR = pi w0^2 / lambda, about a waist at waist_position; M^2 = 1.
    w0 = 0.5
    zr = math.pi * w0**2 / LAM
    dz = z - waist_position
    got = wave_at([det(z, diameter=50)], gaussian(w0, waist_position))
    assert got["beam_diameter_mm"] == pytest.approx([2 * w0 * math.sqrt(1 + (dz / zr) ** 2)] * 2, rel=3e-4)
    assert got["waist_diameter_mm"] == pytest.approx([2 * w0] * 2, rel=3e-4)
    assert got["waist_shift_mm"] == pytest.approx([-dz] * 2, abs=5e-4 * zr)
    assert got["rayleigh_range_mm"] == pytest.approx([zr] * 2, rel=5e-4)
    assert got["m2"] == pytest.approx([1, 1], abs=3e-4)


def test_lens_focuses_a_gaussian_beam_to_its_closed_form_waist():
    # A waist w at the front focal plane of a perfect lens is imaged to a waist lambda f / (pi w) at the back
    # focal plane; 10 mm before it the beam is that waist's w(-10 mm).
    w, f = 1.0, 100.0
    w0 = LAM * f / (math.pi * w)
    zr = math.pi * w0**2 / LAM
    lens = {"name": "L", "type": "ideal_lens", "position": [100, 0, 0], "axis": [1, 0, 0], "focal_length": f, "diameter": 25.4}
    at_focus = wave_at([lens, det(200, diameter=10)], gaussian(w))
    assert at_focus["waist_diameter_mm"] == pytest.approx([2 * w0] * 2, rel=3e-4)
    assert at_focus["waist_shift_mm"] == pytest.approx([0, 0], abs=1e-3)
    before = wave_at([lens, det(190, diameter=10)], gaussian(w))
    assert before["beam_diameter_mm"] == pytest.approx([2 * w0 * math.sqrt(1 + (10 / zr) ** 2)] * 2, rel=3e-4)
    assert before["waist_shift_mm"] == pytest.approx([10, 10], abs=1e-3)


def test_cylindrical_line_focus_has_its_closed_form_waist_and_no_phase_error():
    # A round waist w at d1 = 2000 mm before a cylinder of focal length f = 100 mm (plane face first, the other a
    # hyperbola of conic -n^2: no aberration) is focused in one axis only, to a waist w / sqrt((1 - d1/f)^2 +
    # (zR/f)^2), about lambda f / (pi w), at f + f^2 (d1 - f) / ((d1 - f)^2 + zR^2) behind the lens (the lens maps
    # height to angle as the paraxial form only to (w / f)^2, 4e-4 here). Each beamlet there is wide along the
    # collimated axis and curved only along the focused one: summing it loses no phase (it read 7 rad when width and
    # curvature were taken each at its largest).
    r, n, t, x0, w = 50.0, HYPERBOLA["n"], HYPERBOLA["t"], 2000.0, 2.0
    f = r / (n - 1)
    zr = math.pi * w**2 / LAM
    w0 = w / math.sqrt((1 - x0 / f) ** 2 + (zr / f) ** 2)
    d2 = f + f**2 * (x0 - f) / ((x0 - f) ** 2 + zr**2)
    lens = {"name": "L", "type": "lens", "position": [x0, 0, 0], "axis": [1, 0, 0], "thickness": t, "diameter": 20,
            "material": n, "r1": math.inf, "r2": -r, "conic2": -n * n, "cylinder_deg": 0}
    got = wave_at([lens, det(x0 + t / 2 + d2, diameter=10)], gaussian(w))
    assert "beamlet_phase_error_rad" not in got
    focused = int(np.argmin(got["waist_diameter_mm"]))
    assert got["waist_diameter_mm"][focused] == pytest.approx(2 * w0, rel=1e-3)
    assert w0 == pytest.approx(LAM * f / (math.pi * w), rel=5e-3)
    assert got["waist_shift_mm"][focused] == pytest.approx(0, abs=0.01 * math.pi * w0**2 / LAM)
    assert got["waist_diameter_mm"][1 - focused] == pytest.approx(2 * w, rel=1e-3)


def test_focused_flat_top_beam_is_an_airy_pattern():
    # A uniform beam of diameter D focused by a perfect lens f: I(r) = (2 J1(v) / v)^2, v = pi D r / (lambda f),
    # first dark ring at 1.22 lambda f / D. The beamlets blur the beam's edge, which shows at the percent level.
    from optomech import wave

    D, f = 10.0, 100.0
    src = {**CHIEF_ONLY, "diameter": D, "rays": 1000, "wavelength_nm": 633, "diffraction": True}
    lens = {"name": "L", "type": "ideal_lens", "position": [50, 0, 0], "axis": [1, 0, 0], "focal_length": f, "diameter": 25}
    scene = scene_from_dict({"sources": [src], "elements": [lens, det(150, diameter=5)]})
    b = wave.groups(trace(scene).detector_hits["det"])[0]
    r = np.linspace(1e-6, 1.5 * 1.22 * LAM * f / D, 200, dtype=np.float64)
    I = np.abs(wave.field(b, np.stack([r, 0 * r], -1))[0]) ** 2
    I = I / float(np.abs(wave.field(b, np.zeros((1, 2), dtype=np.float64))[0])[0] ** 2)
    v = math.pi * D * r / (LAM * f)
    tau = np.linspace(0, math.pi, 2001)  # J1(v) = (1 / pi) int_0^pi cos(tau - v sin tau) dtau, by the trapezoid rule
    integrand = np.cos(tau - v[:, None] * np.sin(tau))
    j1 = (integrand.sum(-1) - (integrand[:, 0] + integrand[:, -1]) / 2) / (tau.size - 1)
    airy = (2 * j1 / v) ** 2
    assert float(np.abs(I - airy).max()) < 0.01
    first_zero = float(r[np.argmin(I[:170])])
    assert first_zero == pytest.approx(1.22 * LAM * f / D, rel=0.01)


def test_flat_top_wave_report_gives_no_gaussian_beam_numbers():
    src = {**CHIEF_ONLY, "diameter": 4, "rays": 500, "wavelength_nm": 633, "diffraction": True}
    got = wave_at([det(100, diameter=10)], src)
    assert got["beamlets"] == 500 and "m2" not in got


def test_the_iso_caustic_of_a_gaussian_beam_is_its_closed_form():
    # Over three widths a Gaussian beam loses e^-18 of its moments: the ISO caustic (the planes it measures at, the
    # far field 20 Rayleigh ranges out) gives the closed-form width, waist and M^2 = 1, as the whole field does.
    from optomech import wave

    w0, z = 0.5, 1000.0
    zr = math.pi * w0 ** 2 / LAM
    scene = scene_from_dict({"sources": [gaussian(w0)], "elements": [det(z, diameter=50)]})
    b = wave.groups(trace(scene).detector_hits["det"])[0]
    ca = wave.caustic(b)
    assert ca.angle == 0.0
    assert 4 * np.sqrt(ca.here) == pytest.approx([2 * w0 * math.sqrt(1 + (z / zr) ** 2)] * 2, rel=3e-4)
    u = ca.u
    assert 4 * np.sqrt(ca.a - ca.x ** 2 / u) == pytest.approx([2 * w0] * 2, rel=3e-4)
    assert ca.z_c - ca.x / u == pytest.approx([-z] * 2, abs=5e-4 * zr)
    assert 2 * b.k * np.sqrt(ca.a * u - ca.x ** 2) == pytest.approx([1, 1], abs=3e-4)


def test_field_power_is_the_exact_integral_of_the_beamlets():
    # The power of a sum of Gaussian beamlets is the double sum of their overlap integrals; field_power keeps every
    # pair that overlaps, so it equals the full double sum, and for a Gaussian beam in free space the launch
    # field's power, pi w^2 / 2 times its peak intensity, which the beamlets reproduce.
    from optomech import wave

    els, src = spherically_aberrated_fibre(1.0, 600)
    hits = trace(scene_from_dict({"sources": [src], "elements": els})).detector_hits["fibre"]
    b = wave.groups(hits)[0]
    n = b.q.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    every = float(wave._pair_overlaps(b, i.flatten(), j.flatten()).real.sum())
    assert float(wave.field_power(b)) == pytest.approx(every, rel=1e-9)
    free = trace(scene_from_dict({"sources": [gaussian(0.5, rays=600)], "elements": [det(200, diameter=20)]}))
    b = wave.groups(free.detector_hits["det"])[0]
    peak = float(np.abs(wave.field(b, np.array([[0.0, 0.0]], dtype=np.float64))[0])[0] ** 2)
    w = 0.5 * math.sqrt(1 + (200 / (math.pi * 0.25 / LAM)) ** 2)
    assert float(wave.field_power(b)) == pytest.approx(math.pi * w * w / 2 * peak, rel=2e-3)


@pytest.mark.usefixtures("field_coupling")
def test_light_without_a_beamlet_counts_as_not_coupled():
    # A perfectly imaged fibre couples 1. Take the beamlets off every tenth ray: the field of the rest is still the
    # beam's (the beamlets overlap many neighbours), so what they carry still couples, but the light of those rays
    # arrives and does not: the coupling is the share of the power that keeps its beamlets.
    from optomech import wave

    scene = scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780, rays=1000)], "elements": fibre_pair()})
    hits = trace(scene).detector_hits["fibre"]
    assert float(wave.total_coupling(hits)[0]) == pytest.approx(1, abs=2e-4)
    drop = np.arange(hits["x"].shape[0]) % 10 == 3
    hits["beam_source"][drop] = -2
    share = float(hits["power"][~drop].sum() / hits["power"].sum())
    assert share < 0.95
    assert float(wave.total_coupling(hits)[0]) == pytest.approx(share, abs=3e-3)
    (b,) = wave.groups(hits)
    assert b.missing == pytest.approx(float(hits["power"][drop].sum()))
    assert float(wave.coupling(b, FIBRE)) == pytest.approx(share, abs=3e-3)


def test_gaussian_rays_carry_the_beam_profile():
    # The rays of a Gaussian source are weighted by its intensity, so their RMS radius at the waist is w / sqrt(2).
    out = run([det(1e-3, diameter=10)], source=gaussian(0.5))["detectors"]["det"]
    assert out["rms_radius_mm"] == pytest.approx(0.5 / math.sqrt(2), rel=1e-3)
    assert out["collimated"]



def test_wave_errors_say_what_to_change():
    with pytest.raises(SceneError, match="paraxial"):
        scene_from_dict({"sources": [gaussian(0.0002)], "elements": [det(10)]})
    with pytest.raises(SceneError, match="at least 200 rays"):
        scene_from_dict({"sources": [gaussian(0.5, rays=50)], "elements": [det(10)]})
    with pytest.raises(SceneError, match="mode_field_diameter"):
        scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(10)], "optimize": {
            "variables": [{"of": "det", "vary": "x", "range": 1}], "targets": [{"at": "det", "measure": "coupling"}]}})
    with pytest.raises(SceneError, match="in mm"):
        scene_from_dict({"sources": [gaussian(0.5)], "elements": [{**det(10), "mode_field_diameter": 5}]})


def test_gaussian_rays_are_the_same_whether_or_not_the_field_is_traced():
    scene = scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(500, diameter=10)]})
    with_field, without = trace(scene).detector_hits["det"], trace(scene, wave=False).detector_hits["det"]
    assert np.array_equal(with_field["x"], without["x"]) and "beam_c" not in without


@pytest.mark.parametrize("sign", [1, -1])
def test_monitor_waist_shift_is_along_the_monitor_axis(sign):
    from physics_bench import monitor

    from optomech import wave
    from optomech.analysis.report import wave_report

    # The same diverging beam from either side of a monitor facing +x.
    x = -10 * sign
    src = gaussian(0.04, rays=500, position=[x, 0, 0], axis=[sign, 0, 0])
    scene = scene_from_dict({"sources": [src], "elements": [monitor(0)]})
    hits = trace(scene).detector_hits["back"]
    assert wave_report(hits)["waist_shift_mm"] == pytest.approx([x, x], abs=0.001)
    (b,) = wave.groups(hits)
    waist = b.propagate(x)
    assert wave.beam(waist)["beam_diameter_mm"] == pytest.approx([0.08, 0.08], abs=0.0001)
    assert wave.beam(waist)["waist_shift_mm"] == pytest.approx([0, 0], abs=0.001)
    assert waist.propagate(-x).opl == pytest.approx(b.opl, abs=1e-12)


def test_native_free_space_power_in_a_round_detector(tmp_path):
    from optomech import geometric_trace

    path = tmp_path / "gaussian.yaml"
    path.write_text("""
sources:
  - {name: s, type: gaussian, waist_diameter: 0.16, wavelength_nm: 532, position: [0,0,0], axis: [1,0,0]}
elements:
  - {name: cam, type: detector, diameter: 1, position: [120,0,0], axis: [1,0,0]}
""", encoding="utf-8")
    wave = geometric_trace(path)["detectors"]["cam"]["wave"]
    w = math.hypot(0.08, 120 * 532e-6 / (math.pi * 0.08))
    assert wave["incident_radius_mm"] == pytest.approx(w, rel=1e-13)
    assert wave["port_power"] == pytest.approx(1 - math.exp(-2 * (0.5 / w)**2), rel=1e-13)
