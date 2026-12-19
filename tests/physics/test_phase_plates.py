"""Phase plates: ramps, quadratic phases, vortices, Noll's Zernike terms, the spectrometer and SLM examples."""

import math
from pathlib import Path

import numpy as np
import pytest
from physics_bench import LAM, _grating_scene, _leaving, _toward, det, gaussian, wave_at

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech import load_scene as load_scene_file


@pytest.mark.parametrize("dispersion", ["diffractive", "refractive"])
def test_a_phase_ramp_deflects_by_the_wavelength_over_its_period(dispersion):
    # A ramp of 2 pi per 20 um, rising along local x turned 30 deg toward local y: order 1 leaves at sin = lambda /
    # period in that direction, at each wavelength for a diffractive plate, at the design wavelength (1064 nm) for
    # a refractive one (an optical path: the same deflection at every wavelength).
    period, a = 0.02, math.radians(30)
    plate = {"type": "phase_plate", "reflects": False, "dispersion": dispersion, "design_wavelength_nm": 1064,
             "phase": {"ramp": {"period_um": 20, "angle_deg": 30}}}
    for wl in (532.0, 1064.0):
        res = trace(_grating_scene(plate, [_toward("s", (1, 0, 0), wl)]))
        s = (wl if dispersion == "diffractive" else 1064.0) * 1e-6 / period
        tx, ty = s * math.cos(a), s * math.sin(a)
        assert _leaving(res, "s") == pytest.approx([math.sqrt(1 - tx * tx - ty * ty), tx, ty], abs=1e-12)


@pytest.mark.parametrize("wl", [633.0, 1266.0])
def test_a_quadratic_phase_bends_each_ray_by_its_closed_form(wl):
    # phi = -pi r^2 / (lambda0 f) (f = 100 mm at 633 nm): a ray at height r leaves with s = -(lambda / lambda0) r / f
    # across the axis (a sine, not a slope), so at the plane f beyond the plate it is at r (1 - g / sqrt(1 - g^2 r^2 /
    # f^2)), g = lambda / lambda0: a focus at f lambda0 / lambda with the spherical aberration of a thin phase lens.
    f, lam0 = 100.0, 633.0
    plate = {"type": "phase_plate", "reflects": False, "phase": {"lens": {"focal_length": f}},
             "design_wavelength_nm": lam0}
    res = trace(_grating_scene(plate, [_toward("s", (1, 0, 0), wl, diameter=8, rays=60)], [det(f)]))
    hits = res.detector_hits["det"]
    on = res.seg_bounce == 1  # each ray leaving the plate: its height there
    at = dict(zip(res.seg_ray[on].tolist(), res.seg_start[on][:, 1:].tolist()))
    h = np.array([at[r] for r in hits["ray"].tolist()])
    g = wl / lam0
    scale = 1 - g / np.sqrt(1 - g * g * (h ** 2).sum(1) / f ** 2)
    assert hits["x"] == pytest.approx(h[:, 0] * scale, abs=1e-10)
    assert hits["y"] == pytest.approx(h[:, 1] * scale, abs=1e-10)


def test_a_quadratic_phase_focuses_a_gaussian_beam_to_its_closed_form_waist():
    # w0 = 1 mm on the plate, f = 100 mm: the waist is lambda f / (pi w0) / sqrt(1 + (f / z_R)^2), M^2 = 1. The field
    # is summed from the path each ray carries, so this holds that path's sign to the deflection's: with the other
    # sign the beamlets would add a diverging wavefront to converging rays.
    f, w0 = 100.0, 1.0
    plate = {"name": "G", "position": [0, 0, 0], "yaw_deg": 0, "diameter": 25, "type": "phase_plate",
             "reflects": False, "phase": {"lens": {"focal_length": f}}, "design_wavelength_nm": 633}
    wave = wave_at([plate, det(f, diameter=8)], {**gaussian(w0, waist_position=50, rays=400), "position": [-50, 0, 0]})
    zr = math.pi * w0 ** 2 / LAM
    waist = LAM * f / (math.pi * w0) / math.sqrt(1 + (f / zr) ** 2)
    assert wave["waist_diameter_mm"] == pytest.approx([2 * waist] * 2, rel=5e-3)
    assert wave["m2"] == pytest.approx([1, 1], abs=5e-3)


def test_a_vortex_phase_turns_each_ray_about_the_axis_by_its_charge():
    # phi = l atan2(y, x): a ray at radius r gains l lambda / (2 pi r) across the axis, along the azimuth.
    charge, wl = 2, 633.0
    plate = {"type": "phase_plate", "reflects": True, "phase": {"vortex": {"charge": charge}}}
    res = trace(_grating_scene(plate, [_toward("s", (1, 0, 0), wl, diameter=4, rays=40)]))
    on = res.seg_bounce == 1
    start, end = res.seg_start[on], res.seg_end[on]
    d = (end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)
    x, y = start[:, 1], start[:, 2]
    r2 = x * x + y * y
    k = charge * wl * 1e-6 / (2 * math.pi)
    off = r2 > 1e-9  # the ray on the axis is not turned
    assert d[off, 1] == pytest.approx(-k * y[off] / r2[off], abs=1e-12)
    assert d[off, 2] == pytest.approx(k * x[off] / r2[off], abs=1e-12)
    assert d[~off].tolist() == [[-1.0, 0.0, 0.0]]


@pytest.mark.parametrize("j", range(1, 29))
def test_zernike_terms_are_nolls_polynomials(j):
    # Noll's ordering and normalisation: Z_j = N R_n^|m|(rho) cos(m theta) (sin(|m| theta) for m < 0), N = sqrt(n + 1)
    # for m = 0 and sqrt(2 (n + 1)) otherwise, over the radius; the polynomial in x, y equals it at every point.
    from optomech.scene import noll, zernike_terms

    table = {1: (0, 0), 2: (1, 1), 3: (1, -1), 4: (2, 0), 5: (2, -2), 6: (2, 2), 7: (3, -1), 8: (3, 1), 11: (4, 0),
             22: (6, 0)}
    n, m = noll(j)
    if j in table:
        assert (n, m) == table[j]
    radius = 3.0
    rng = np.random.default_rng(j)
    x, y = rng.uniform(-radius, radius, (2, 50))
    rho, th = np.hypot(x, y) / radius, np.arctan2(y, x)
    am = abs(m)
    rad = sum((-1) ** k * math.factorial(n - k) / (math.factorial(k) * math.factorial((n + am) // 2 - k)
                                                    * math.factorial((n - am) // 2 - k)) * rho ** (n - 2 * k)
              for k in range((n - am) // 2 + 1))
    want = (math.sqrt(n + 1) if m == 0 else math.sqrt(2 * (n + 1))) * rad * (np.cos(m * th) if m >= 0 else
                                                                              np.sin(am * th))
    got = sum(c * x ** i * y ** jj for (i, jj), c in zernike_terms(j, radius).items())
    assert got == pytest.approx(want, abs=1e-10)


def test_zernike_noll_indices_may_be_written_as_text_as_json_must():
    # JSON keys are text: {"4": 0.5} is the same phase as YAML's {4: 0.5}; anything but a whole number, or one index
    # given twice, is refused with the form to write.
    def plate(waves):
        return {"type": "phase_plate", "reflects": False, "design_wavelength_nm": 633,
                "phase": {"zernike": {"radius_mm": 4, "waves": waves}}}

    def terms(waves):
        return _grating_scene(plate(waves), [_toward("s", (1, 0, 0), 633.0)]).elements[0].surfaces[0].phase_terms

    assert terms({"4": 0.5, "11": -0.1}) == terms({4: 0.5, 11: -0.1}) != ()
    for bad in ({"4.5": 0.5}, {"defocus": 0.5}, {"4": 0.5, 4: 0.1}, {"29": 0.1}, {"0": 0.1}):
        with pytest.raises(SceneError, match=r"as JSON, the index as text"):
            terms(bad)


def test_a_phase_surface_needs_what_its_phase_is_given_in():
    plate = {"type": "phase_plate", "reflects": False, "phase": {"lens": {"focal_length": 100}}}
    with pytest.raises(SceneError, match="design_wavelength_nm"):
        _grating_scene(plate, [_toward("s", (1, 0, 0), 633.0)])
    with pytest.raises(SceneError, match="'order'"):
        _grating_scene({"type": "grating", "lines_per_mm": 600, "reflects": True}, [_toward("s", (1, 0, 0), 633.0)])
    with pytest.raises(SceneError, match="lines_per_mm"):
        _grating_scene({"type": "grating", "order": 1, "reflects": True}, [_toward("s", (1, 0, 0), 633.0)])
    with pytest.raises(SceneError, match="table covers"):
        _grating_scene({"type": "grating", "lines_per_mm": 600, "order": 1, "reflects": True,
                        "efficiency": {"wavelengths_nm": [400, 600], "values": [0.5, 0.6]}},
                       [_toward("s", (1, 0, 0), 633.0)])
    # a catalog grating's efficiency is that of its first orders; the scene chooses the order and the groove turn
    part = {"name": "G", "part": "GGR25-1200V", "position": [0, 0, 0], "yaw_deg": 0, "groove_deg": 90}
    scene = scene_from_dict({"sources": [_toward("s", (1, 0, 0), 633.0)], "elements": [{**part, "order": -1}]})
    assert scene.elements[0].surfaces[0].kind == "phase_mirror"
    with pytest.raises(SceneError, match="first orders"):
        scene_from_dict({"sources": [_toward("s", (1, 0, 0), 633.0)], "elements": [{**part, "order": 2}]})


def test_the_spectrometer_example_resolves_the_sodium_doublet_by_its_linear_dispersion():
    # f m dlambda / (d cos beta): the camera mirror 198 mm from the sensor, order -1 of 1200 lines/mm, 0.6 nm, beta
    # 28.0 deg from the grating normal (yaw 20.875 deg) to the camera mirror (yaw -7.125 deg).
    scene = load_scene_file(Path(__file__).parents[2] / "examples" / "spectrometer.yaml")
    out = summarize(scene, trace(scene, ghost_order=2), collisions="primitives")
    assert out["diagnostics"] == []
    lines = out["detectors"]["sensor"]["by_source"]
    sep = lines["D1"]["centroid_mm"][0] - lines["D2"]["centroid_mm"][0]
    beta = math.radians(20.875 + math.degrees(math.atan2(25, 200)))
    assert abs(sep) == pytest.approx(198 * 1200e-6 * 0.6 / math.cos(beta), rel=1e-2)
    assert lines["D1"]["power"] == lines["D2"]["power"] == pytest.approx(0.7)


def test_the_slm_steering_example_moves_the_spot_by_the_ramp():
    # 2 f_obj tan(asin(lambda / period)) below the axis (the relay turns the image over); order 0 stopped by the block.
    scene = load_scene_file(Path(__file__).parents[2] / "examples" / "slm_steering.yaml")
    out = summarize(scene, trace(scene, ghost_order=2), collisions="primitives")
    assert out["diagnostics"] == []
    spot = out["detectors"]["focal_plane"]
    assert spot["centroid_mm"][1] == pytest.approx(-20 * math.tan(math.asin(1064e-6 / 0.032)), rel=1e-4)
    assert spot["power"] == pytest.approx(0.85)
    assert spot["wave"]["m2"] == pytest.approx([1, 1], abs=0.02)


@pytest.mark.parametrize("reverse", [False, True])
def test_seams_are_local_to_a_wavelength(reverse):
    # A 500 nm optical path step over half the beam is invisible to green. Red has a
    # 5 pi/3 phase step, giving cos²(5 pi/6) coupling even in the presence of green.
    from optomech import wave

    green = {**gaussian(1, wavelength_nm=500, power=1e-8), "name": "green"}
    red = {**gaussian(1, wavelength_nm=600), "name": "red"}
    elements = [
        {"name": "P", "type": "phase_plate", "position": [20, 0, 0], "axis": [1, 0, 0], "reflects": False,
         "aperture": {"polygon": [[0, -20], [20, -20], [20, 20], [0, 20]]}, "dispersion": "refractive",
         "design_wavelength_nm": 500, "phase": {"polynomial": [[0, 0, 2 * math.pi]]}},
        {"name": "L", "type": "ideal_lens", "position": [50, 0, 0], "axis": [1, 0, 0],
         "focal_length": 100, "diameter": 20},
        {"name": "fibre", "type": "detector", "position": [150, 0, 0], "axis": [1, 0, 0], "diameter": 2,
         "mode_field_diameter": {"wavelengths_nm": [500, 600], "values": [0.1 / math.pi, 0.12 / math.pi]}}]
    if reverse:
        # Including a passive monitor also enables the separate optical path keys.
        elements.append({"name": "probe", "type": "monitor", "position": [30, 0, 0], "axis": [1, 0, 0],
                         "diameter": 10})
    sources = [red, green] if reverse else [green, red]
    scene = scene_from_dict({"sources": sources, "elements": elements, "coupling": {"model": "field"}})
    hits = trace(scene).detector_hits["fibre"]
    from optomech.analysis.report import wavefront_paths

    for i, (source, b) in enumerate(zip(sources, wave.groups(hits))):
        whole = source["name"] == "green"
        # A geometric fit removes each branch's piston even if the field joins the pieces.
        assert len(np.unique(wavefront_paths(hits)[hits["beam_source"] == i])) == 2
        assert wave.path_count(b) == (1 if whole else 2)
        assert wave.coupling(b, wave.mode_radius(hits, b)) == pytest.approx(1 if whole else 0.75, abs=2e-4)
