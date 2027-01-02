"""Graded-transmission filters (apodizers, soft apertures): a filter's transmission_profile T(r) multiplies its
transmittance at each ray's hit (kernels._profile); a Gaussian beam through a Gaussian profile, in power and field."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, gaussian, run

from optomech import scene_from_dict, trace

LAM = 633e-6  # mm


def graded(profile=None, transmittance=1.0, x=50.0, **kw):
    f = {"name": "F", "type": "filter", "position": [x, 0, 0], "axis": [1, 0, 0], "diameter": 25.4,
         "transmittance": transmittance, **kw}
    if profile is not None:
        f["transmission_profile"] = profile
    return f


def per_ray(profile, transmittance=1.0, wavelength_nm=633.0, **kw):
    """Each ray's distance from the filter's axis and the power it passes over what it passes without the profile
    (transmittance 1): a collimated beam, so a detector 10 mm on sees each ray where it met the filter."""
    src = {**CHIEF_ONLY, "diameter": 10.0, "rays": 400, "wavelength_nm": wavelength_nm}

    def hits(f):
        scene = scene_from_dict({"sources": [src], "elements": [f, det(60, diameter=30)]})
        return trace(scene).detector_hits["det"]

    a, b = hits(graded(profile, transmittance, **kw)), hits(graded(None, 1.0, **kw))
    assert a["ray"].tolist() == b["ray"].tolist()
    return np.hypot(a["x"], a["y"]), a["power"] / b["power"]


TABLE = {"r_mm": [0.0, 1.0, 2.0, 3.0], "t": [1.0, 0.8, 0.3, 0.0]}


@pytest.mark.parametrize("profile, closed_form", [
    ({"gaussian": {"radius": 2.0}}, lambda r: np.exp(-2 * r**2 / 4.0)),
    ({"super_gaussian": {"radius": 2.0, "order": 6}}, lambda r: np.exp(-2 * (r / 2.0) ** 6)),
    ({"inverse_gaussian": {"radius": 3.0, "floor": 0.2}}, lambda r: np.minimum(1.0, 0.2 * np.exp(2 * r**2 / 9.0))),
    ({"table": TABLE}, lambda r: np.interp(r, TABLE["r_mm"], TABLE["t"])),
])
def test_each_ray_passes_the_transmittance_times_the_profile_at_its_hit(profile, closed_form):
    r, ratio = per_ray(profile, transmittance=0.9)
    assert r.max() > 4.5  # the beam reaches past every profile's change
    assert ratio == pytest.approx(0.9 * closed_form(r), rel=1e-12, abs=1e-300)


def test_the_profile_is_centred_on_the_filter_axis_and_tilts_with_it():
    # Moved 1 mm across the beam, the profile follows: T at the ray's distance from the moved axis. Turned 30 deg
    # about z: r in its own plane from where its axis crosses it. (The detectors' local x is world y, local y world z.)
    src = {**CHIEF_ONLY, "diameter": 10.0, "rays": 400}
    f = graded({"gaussian": {"radius": 2.0}}, position=[50, 1.0, 0])
    hits = trace(scene_from_dict({"sources": [src], "elements": [f, det(60, diameter=30)]})).detector_hits["det"]
    ref = trace(scene_from_dict({"sources": [src], "elements": [graded(None, position=[50, 1.0, 0]),
                                                                det(60, diameter=30)]})).detector_hits["det"]
    rr = np.hypot(hits["x"] - 1.0, hits["y"])
    assert hits["power"] / ref["power"] == pytest.approx(np.exp(-2 * rr**2 / 4.0), rel=1e-12)
    a = math.radians(30.0)
    f = graded({"gaussian": {"radius": 2.0}}, axis=[math.cos(a), math.sin(a), 0])
    hits = trace(scene_from_dict({"sources": [src], "elements": [f, det(60, diameter=30)]})).detector_hits["det"]
    ref = trace(scene_from_dict({"sources": [src], "elements": [graded(None, axis=[math.cos(a), math.sin(a), 0]),
                                                                det(60, diameter=30)]})).detector_hits["det"]
    # a ray at world (y, z) meets the plane (x - 50) cos a + y sin a = 0 at local x (along (-sin a, cos a, 0))
    # y / cos a, local y z
    rr = np.hypot(hits["x"] / math.cos(a), hits["y"])
    assert hits["power"] / ref["power"] == pytest.approx(np.exp(-2 * rr**2 / 4.0), rel=1e-12)


def test_a_spectrum_and_the_profile_multiply():
    edge = {"edge_nm": 600, "below": 0.1, "above": 0.9, "width_nm": 20}
    for wl, t in ((532.0, 0.1), (700.0, 0.9)):
        r, ratio = per_ray({"gaussian": {"radius": 2.0}}, transmittance=edge, wavelength_nm=wl)
        assert ratio == pytest.approx(t * np.exp(-2 * r**2 / 4.0), rel=1e-12)


def test_a_coating_that_treats_s_and_p_apart_takes_the_profile_on_both():
    # A polarized scene (the field goes through _pol_coating): the profile multiplies Ts and Tp alike, so each ray's
    # power over the same coating without it is T(r), whatever its polarization.
    sp = {"s": 0.8, "p": 0.5}
    src = {**CHIEF_ONLY, "diameter": 10.0, "rays": 300, "polarization": {"linear_deg": 30}}

    def hits(profile):
        f = graded(profile, transmittance=sp, axis=[math.cos(0.3), math.sin(0.3), 0])
        scene = scene_from_dict({"sources": [src], "elements": [f, det(60, diameter=30)]})
        assert scene.polarized
        return trace(scene).detector_hits["det"]

    a, b = hits({"gaussian": {"radius": 2.0}}), hits(None)
    r = np.hypot(a["x"] / math.cos(0.3), a["y"])
    assert a["power"] / b["power"] == pytest.approx(np.exp(-2 * r**2 / 4.0), rel=1e-9)


def test_a_table_reproduces_the_gaussian_to_its_interpolation_error():
    # Linear interpolation on spacing h errs by at most h^2 / 8 max|T''|; for exp(-2 r^2 / w^2), max|T''| = 4 / w^2
    # (at the axis), so h^2 / (2 w^2). Beyond the table's last radius (2 w) it holds exp(-8).
    w, n = 2.0, 17
    rs = np.linspace(0.0, 2 * w, n)
    table = {"table": {"r_mm": rs.tolist(), "t": np.exp(-2 * rs**2 / w**2).tolist()}}
    r, ratio = per_ray(table)
    bound = (rs[1] - rs[0]) ** 2 / (2 * w * w)
    err = np.abs(ratio - np.exp(-2 * r**2 / w**2))
    assert err.max() <= bound and err.max() > 0.1 * bound  # the bound is reached in order of magnitude
    # and through a Gaussian beam the powers agree to that
    src = gaussian(1.0, waist_position=50, rays=1000)
    p_table = run([graded(table), det(51, diameter=20)], source=src)["detectors"]["det"]["power"]
    p_gauss = run([graded({"gaussian": {"radius": w}}), det(51, diameter=20)], source=src)["detectors"]["det"]["power"]
    assert p_table == pytest.approx(p_gauss, abs=bound)


@pytest.mark.parametrize("wt", [0.5, 1.0, 2.0])
def test_a_gaussian_beam_through_a_gaussian_profile_passes_wt2_over_w2_plus_wt2(wt):
    # The beam's irradiance 2 / (pi w^2) exp(-2 r^2 / w^2) times exp(-2 r^2 / wt^2), integrated: wt^2 / (w^2 + wt^2).
    # The rays sample the beam, so the sum is a quadrature of it (5e-5 at 3000 rays for w = wt).
    w = 1.0
    out = run([graded({"gaussian": {"radius": wt}}), det(51, diameter=20)], source=gaussian(w, 50, rays=3000))
    assert out["detectors"]["det"]["power"] == pytest.approx(wt**2 / (w**2 + wt**2), rel=2e-4)


def test_the_beam_after_a_gaussian_profile_is_gaussian_of_the_product_width():
    # Field exp(-r^2 / w^2) times amplitude exp(-r^2 / wt^2): a Gaussian of 1/w'^2 = 1/w^2 + 1/wt^2, at its waist
    # where the filter is (the beam's waist), so beyond it w(z) = w' sqrt(1 + (z / zR')^2), zR' = pi w'^2 / lambda.
    # Each beamlet takes its own ray's transmission (wave.Beamlets): approximate, to about 50 (b / scale)^2 % on the
    # size, b the beamlet radius (report.graded_filter_beamlets); here b / scale = 0.1, within 0.6%.
    w, wt = 1.0, 2.0
    wp = 1 / math.sqrt(1 / w**2 + 1 / wt**2)
    zr = math.pi * wp**2 / LAM
    for dz in (1.0, 2 * zr):
        out = run([graded({"gaussian": {"radius": wt}}), det(50 + dz, diameter=60)], source=gaussian(w, 50, rays=3000))
        got = out["detectors"]["det"]["wave"]
        assert got["beam_diameter_mm"] == pytest.approx([2 * wp * math.sqrt(1 + (dz / zr) ** 2)] * 2, rel=7e-3)
        assert got["waist_diameter_mm"] == pytest.approx([2 * wp] * 2, rel=7e-3)
        assert got["m2"] == pytest.approx([1, 1], abs=2e-3)
        # the waist at the filter: dz before the detector, to 0.5% of zR' (the beamlets' own spread since launch)
        assert np.array(got["waist_shift_mm"]) == pytest.approx([-dz] * 2, abs=5e-3 * zr)
        assert not [d for d in out["diagnostics"] if "'F'" in d and "approximate" in d]


def test_a_profile_steep_against_the_beamlets_is_named_with_the_rays_that_resolve_it():
    # 300 rays: beamlets of at least 0.51 mm against a profile that changes over 0.82 mm (wt = 1 mm).
    out = run([graded({"gaussian": {"radius": 1.0}}), det(51, diameter=20)], source=gaussian(1.0, 50, rays=300))
    said = [d for d in out["diagnostics"] if "after 'F' is approximate" in d]
    assert len(said) == 1 and "changes over 0.824 mm" in said[0] and "'rays: 5135'" in said[0]
    # the field reads as the message says: 17% wide here (19% estimated)
    got = out["detectors"]["det"]["wave"]["waist_diameter_mm"][0]
    assert got / (2 / math.sqrt(2)) - 1 == pytest.approx(0.17, abs=0.02)
