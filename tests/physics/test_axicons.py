"""Axicons: the radial phase -2 pi sin(beta) r / lambda0 of a phase plate (kernels._phase), its Bessel zone, a vortex on
top of it, the glass cone it stands for, and the beamlets of the ray through its apex."""

import math

import numpy as np
import pytest
from physics_bench import _grating_scene, _toward, det, gaussian, run

from optomech import SceneError, trace
from optomech.parts import materials

LAM0 = 633.0


def axicon(angle_deg=2.0, dispersion="refractive", **phase):
    return {"type": "phase_plate", "reflects": False, "dispersion": dispersion, "design_wavelength_nm": LAM0,
            "phase": {"axicon": {"angle_deg": angle_deg}, **phase}}


def leaving(res):
    """Each ray's start on the plate (world y, z: the plate's x, y up to a turn about the axis) and its unit
    direction after it."""
    on = res.seg_bounce == 1
    start, end = res.seg_start[on], res.seg_end[on]
    return start, (end - start) / np.linalg.norm(end - start, axis=1, keepdims=True)


@pytest.mark.parametrize("dispersion, wl, scale", [("refractive", LAM0, 1.0), ("refractive", 2 * LAM0, 1.0),
                                                   ("diffractive", LAM0, 1.0), ("diffractive", 2 * LAM0, 2.0)])
def test_every_ray_is_turned_towards_the_axis_by_the_design_angle(dispersion, wl, scale):
    # grad(phi) = -2 pi sin(beta) / lambda0 r_hat: every ray but the one through the apex leaves with sin(beta) towards
    # the axis (times lambda / lambda0 for a diffractive axicon), whatever its radius.
    beta = math.radians(2.0)
    res = trace(_grating_scene(axicon(2.0, dispersion), [_toward("s", (1, 0, 0), wl, diameter=10, rays=200)]))
    start, d = leaving(res)
    r = np.hypot(start[:, 1], start[:, 2])
    off = r > 1e-12
    s = scale * math.sin(beta)
    assert d[off, 1] == pytest.approx(-s * start[off, 1] / r[off], abs=1e-12)
    assert d[off, 2] == pytest.approx(-s * start[off, 2] / r[off], abs=1e-12)
    assert d[~off].tolist() == [[1.0, 0.0, 0.0]]  # the apex adds nothing


def test_a_negative_angle_turns_the_rays_away_from_the_axis():
    res = trace(_grating_scene(axicon(-1.0), [_toward("s", (1, 0, 0), LAM0, diameter=10, rays=50)]))
    start, d = leaving(res)
    r = np.hypot(start[:, 1], start[:, 2])
    off = r > 1e-12
    assert d[off, 1] * start[off, 1] + d[off, 2] * start[off, 2] == pytest.approx(math.sin(math.radians(1)) * r[off],
                                                                                    abs=1e-12)


@pytest.mark.parametrize("beta_deg", [0.5, 5.0])
def test_the_bessel_zone_ends_at_the_beam_radius_over_tan_beta(beta_deg):
    # A collimated beam of radius w: the ray from radius r crosses the axis at r / tan(beta), so the rays meet on the
    # axis from the plate out to z_max = w / tan(beta) (the zone of a Bessel beam). In a plane at z each ray is at
    # |r - z tan(beta)| from the axis: inside the zone some ray reaches the axis, beyond it none comes nearer than
    # z tan(beta) - w.
    w, t = 5.0, math.tan(math.radians(beta_deg))
    zmax = w / t
    for z in (0.5 * zmax, 1.5 * zmax):
        res = trace(_grating_scene(axicon(beta_deg), [_toward("s", (1, 0, 0), LAM0, diameter=2 * w, rays=400)],
                                   [det(z, diameter=4 * w + 2 * z * t)]))
        hits = res.detector_hits["det"]
        start, _ = leaving(res)
        r0 = dict(zip(res.seg_ray[res.seg_bounce == 1].tolist(), np.hypot(start[:, 1], start[:, 2]).tolist()))
        r = np.array([r0[i] for i in hits["ray"].tolist()])
        off = r > 0  # the ray through the apex goes straight on
        at = np.hypot(hits["x"], hits["y"])[off]
        assert at == pytest.approx(np.abs(r[off] - z * t), abs=1e-9)
        nearest = float(at.min())
        if z < zmax:
            assert nearest < 0.1 * w
        else:
            assert nearest == pytest.approx(z * t - w, abs=1e-9)  # the edge ray, launched at r = w
    crossing = np.array(list(r0.values())) / t
    assert crossing.max() == pytest.approx(zmax, rel=1e-12)


def test_a_vortex_on_an_axicon_keeps_its_deflection_towards_the_axis():
    # The gradients add: -2 pi sin(beta) / lambda0 r_hat + l / r phi_hat. Each ray still goes towards the axis with
    # sin(beta), and turns about it by l lambda / (2 pi r): a skew ray, which passes the axis at l lambda / (2 pi) /
    # sqrt(sin^2 beta + (l lambda / (2 pi r))^2) (the dark core of a higher-order Bessel beam).
    charge, beta = 2, math.radians(1.0)
    res = trace(_grating_scene(axicon(1.0, vortex={"charge": charge}),
                               [_toward("s", (1, 0, 0), LAM0, diameter=10, rays=100)]))
    start, d = leaving(res)
    y, z = start[:, 1], start[:, 2]
    r = np.hypot(y, z)
    off = r > 1e-12
    y, z, r, d = y[off], z[off], r[off], d[off]
    radial = (d[:, 1] * y + d[:, 2] * z) / r
    around = (d[:, 2] * y - d[:, 1] * z) / r  # world y, z are the plate's local axes up to a turn: the sense of the
    a = charge * LAM0 * 1e-6 / (2 * math.pi)  # turn depends on that frame, its size does not
    assert radial == pytest.approx(-math.sin(beta) * np.ones_like(r), abs=1e-12)
    assert np.abs(around) == pytest.approx(a / r, abs=1e-12)
    closest = np.abs(y * d[:, 2] - z * d[:, 1]) / np.hypot(d[:, 1], d[:, 2])
    assert closest == pytest.approx(a / np.sqrt(math.sin(beta) ** 2 + (a / r) ** 2), abs=1e-12)


def test_a_glass_cone_deflects_as_its_refraction_does():
    # A cone of base angle alpha, light entering the flat face: it leaves the cone face at asin(n sin alpha) from its
    # normal, so turned by beta = asin(n sin alpha) - alpha.
    alpha = 10.0
    n = float(materials.refractive_index("fused silica", LAM0 / 1000))
    beta = math.asin(n * math.sin(math.radians(alpha))) - math.radians(alpha)
    plate = {**axicon(), "phase": {"axicon": {"cone_deg": alpha, "material": "fused silica"}}}
    res = trace(_grating_scene(plate, [_toward("s", (1, 0, 0), LAM0, diameter=10, rays=30)]))
    _, d = leaving(res)
    assert np.sort(d[:, 0])[:-1] == pytest.approx(math.cos(beta), abs=1e-12)


@pytest.mark.parametrize("spec, says", [
    ({"type": "phase_plate", "reflects": False, "phase": {"axicon": {"angle_deg": 1}}}, "design_wavelength_nm"),
    ({**axicon(), "phase": {"axicon": {"angle_deg": 1, "cone_deg": 1}}}, "'axicon' is"),
    ({**axicon(), "phase": {"axicon": {"cone_deg": 60, "material": "N-SF11"}}}, "reflects all the light"),
    ({**axicon(), "phase": {"axicon": {"cone_deg": 1, "material": "unobtainium"}}}, "unobtainium")])
def test_an_axicon_that_cannot_be_built_is_refused(spec, says):
    with pytest.raises(SceneError, match=says):
        _grating_scene(spec, [_toward("s", (1, 0, 0), LAM0)])


def test_the_ray_through_the_apex_has_no_beamlet():
    # The neighbour traces of the ray on the axis leave on either side of the cone: its ray map has no derivative
    # there, so it gets no beamlet (a kink, named in the report) and the rest of the field is unaffected by it.
    plate = {"name": "A", "position": [10, 0, 0], "yaw_deg": 0, "diameter": 25, **axicon(0.5)}
    out = run([plate, det(60, diameter=10)], source=gaussian(1.0, waist_position=10, rays=400))
    wave = out["detectors"]["det"]["wave"]
    assert wave["kinked_beamlets"] == 1 and "degenerate_beamlets" not in wave
    assert wave["beamlet_phase_error_rad"] < 100  # the apex ray's own error (about 1e14 rad) is left out
    assert any("kink" in d and "'det'" in d for d in out["diagnostics"])


def test_a_gaussian_beam_through_an_axicon_has_the_second_moments_of_its_closed_form():
    # The second moments of a field propagate exactly: sigma_x^2(z) = <x^2> + 2 z <x theta_x> + z^2 <theta_x^2>. After
    # the axicon theta = -sin(beta) r_hat (and the Gaussian's own spread, 1e-8 here): <x^2> = w^2 / 4,
    # 2 <x theta_x> = -sin(beta) <r> with <r> = w sqrt(pi / 8), <theta_x^2> = sin^2(beta) / 2. The beamlets near the
    # apex bend unevenly, so the field converges slowly in rays (about 1% at 10000 rays).
    w, z, beta = 1.0, 50.0, math.radians(0.5)
    plate = {"name": "A", "position": [10, 0, 0], "yaw_deg": 0, "diameter": 25, **axicon(0.5)}
    out = run([plate, det(10 + z, diameter=10)], source=gaussian(w, waist_position=10, rays=10000))
    var = w * w / 4 - z * math.sin(beta) * w * math.sqrt(math.pi / 8) + z * z * math.sin(beta) ** 2 / 2
    assert out["detectors"]["det"]["wave"]["beam_diameter_mm"] == pytest.approx([4 * math.sqrt(var)] * 2, rel=0.015)
