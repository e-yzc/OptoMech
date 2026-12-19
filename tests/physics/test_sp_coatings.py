"""Coatings that treat s and p light apart: a mirror's, splitter's or filter's `reflectance` and `transmittance` as
{s: ..., p: ...} and a reflection's retardance `sp_phase_deg` (kernels._pol_coating), against closed forms.

The bench: light along +x meets a plane whose normal lies in the table plane, so the plane of incidence is the table
plane: the source's local x (horizontal) is p light, its local y (up) s light."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY

from optomech import SceneError, scene_from_dict, trace
from optomech.parts.catalog import element_params
from optomech.scene import Spectrum

S_LIGHT, P_LIGHT = {"linear_deg": 90}, {"linear_deg": 0}


def src(polarization=None):
    return {**CHIEF_ONLY, **({"polarization": polarization} if polarization is not None else {})}


def plate(kind="mirror", yaw=135.0, x=50.0, name="M", **params):
    """A plane at 45 deg (yaw 135): what it reflects goes along +y, what it passes along +x."""
    return {"name": name, "type": kind, "position": [x, 0, 0], "yaw_deg": yaw, "diameter": 25, **params}


def det(name, position, axis):
    return {"name": name, "type": "detector", "position": position, "axis": axis, "diameter": 10}


REFLECTED, PASSED = det("r", [50, 30, 0], [0, 1, 0]), det("t", [100, 0, 0], [1, 0, 0])


def traced(elements, polarization=None):
    scene = scene_from_dict({"sources": [src(polarization)], "elements": elements})
    return scene, trace(scene)


def power(res, name):
    hits = res.detector_hits.get(name)
    return 0.0 if hits is None else float(hits["power"].sum())


def stokes(res, name):
    """S1, S2, S3 over S0 of the one ray at a detector, in its local x (horizontal) and y (up)."""
    ex, ey = (complex(c) for c in res.detector_hits[name]["jones"][0])
    s0 = abs(ex) ** 2 + abs(ey) ** 2
    c = ex * ey.conjugate()
    return np.array([abs(ex) ** 2 - abs(ey) ** 2, 2 * c.real, 2 * c.imag]) / s0


@pytest.mark.parametrize("rs, rp", [(0.9, 0.4), (0.99, 0.6), (0.3, 0.95)])
def test_mirror_with_rs_not_rp_turns_linear_light_by_the_amplitude_ratio(rs, rp):
    """Light at 45 deg between s and p leaves with its s and p amplitudes in the ratio sqrt(Rs) : sqrt(Rp): linear, at
    an angle from p (horizontal) whose tangent is sqrt(Rs / Rp) (from s: sqrt(Rp / Rs)); it carries (Rs + Rp) / 2."""
    _, res = traced([plate(reflectance={"s": rs, "p": rp}), REFLECTED], {"linear_deg": 45})
    assert power(res, "r") == pytest.approx((rs + rp) / 2, abs=1e-12)
    ex, ey = res.detector_hits["r"]["jones"][0]
    assert abs(ey) / abs(ex) == pytest.approx(math.sqrt(rs / rp), rel=1e-12)
    assert stokes(res, "r")[2] == pytest.approx(0, abs=1e-12)  # still linear
    assert np.linalg.norm(res.detector_hits["r"]["jones"][0]) == pytest.approx(1, abs=1e-12)


def test_cavity_input_coupler_passes_its_s_and_p_transmittance():
    """A splitter specified at 45 deg with Tp = 4.3% and Ts = 0.35% (a cavity's input coupler) and R = 1 - T: s light
    passes Ts and reflects Rs, p light Tp and Rp, unpolarized light the means; and what passes p light stays p."""
    ts, tp = 0.0035, 0.043
    coupler = plate("beamsplitter", reflectance={"s": 1 - ts, "p": 1 - tp}, transmittance={"s": ts, "p": tp})
    for pol, t, r, s1 in ((S_LIGHT, ts, 1 - ts, -1.0), (P_LIGHT, tp, 1 - tp, 1.0)):
        _, res = traced([coupler, REFLECTED, PASSED], pol)
        assert power(res, "t") == pytest.approx(t, abs=1e-12)
        assert power(res, "r") == pytest.approx(r, abs=1e-12)
        assert stokes(res, "t")[0] == pytest.approx(s1, abs=1e-12)
    scene, res = traced([coupler, REFLECTED, PASSED])
    assert scene.polarized  # s and p apart: traced polarized, as two copies of the unpolarized light
    assert power(res, "t") == pytest.approx((ts + tp) / 2, abs=1e-12)
    assert power(res, "r") == pytest.approx(1 - (ts + tp) / 2, abs=1e-12)


def test_tilted_filter_passes_its_s_and_p_transmittance():
    """An absorbing filter at 45 deg with Ts and Tp: s, p and unpolarized light pass Ts, Tp and their mean, and light at
    45 deg leaves linear with amplitudes in the ratio sqrt(Ts) : sqrt(Tp)."""
    ts, tp = 0.2, 0.8
    f = plate("filter", transmittance={"s": ts, "p": tp})
    for pol, t in ((S_LIGHT, ts), (P_LIGHT, tp), (None, (ts + tp) / 2)):
        _, res = traced([f, PASSED], pol)
        assert power(res, "t") == pytest.approx(t, abs=1e-12)
    _, res = traced([f, PASSED], {"linear_deg": 45})
    ex, ey = res.detector_hits["t"]["jones"][0]
    assert abs(ey) / abs(ex) == pytest.approx(math.sqrt(ts / tp), rel=1e-12)


def test_two_mirrors_take_the_mean_of_the_products_not_the_product_of_the_means():
    """Unpolarized light off two mirrors in one plane of incidence keeps (Rs1 Rs2 + Rp1 Rp2) / 2: the first one
    polarizes it in part, which is why such a scene is traced polarized."""
    m1 = plate(reflectance={"s": 0.9, "p": 0.3})
    m2 = {**plate(reflectance={"s": 0.8, "p": 0.5}, name="M2", yaw=-45.0), "position": [50, 40, 0]}
    out = det("out", [80, 40, 0], [1, 0, 0])
    _, res = traced([m1, m2, out])
    assert power(res, "out") == pytest.approx((0.9 * 0.8 + 0.3 * 0.5) / 2, abs=1e-12)


@pytest.mark.parametrize("delta", [30.0, 90.0, -90.0, 150.0])
def test_retardance_on_reflection_makes_linear_light_elliptical(delta):
    """A mirror reflecting s and p alike in power but p delayed by delta against s: light at 45 deg leaves with
    Ex Ey* = (sigma / 2) exp(i delta) in the detector's frame (sigma = +-1 the sign the frames give, read at delta 0):
    S2 = sigma cos(delta), S3 = sigma sin(delta), S1 = 0. A quarter wave (90 deg) makes it circular."""
    _, res = traced([plate(reflectance=0.98, sp_phase_deg=0.0), REFLECTED], {"linear_deg": 45})
    sigma = math.copysign(1.0, stokes(res, "r")[1])
    _, res = traced([plate(reflectance=0.98, sp_phase_deg=delta), REFLECTED], {"linear_deg": 45})
    d = math.radians(delta)
    assert stokes(res, "r") == pytest.approx([0, sigma * math.cos(d), sigma * math.sin(d)], abs=1e-12)
    assert power(res, "r") == pytest.approx(0.98, abs=1e-12)


def test_splitter_retardance_within_the_energy_bound():
    """A splitter's reflected p light takes the phase phase_deg + sp_phase_deg: a lossless one allows only 0 or 180
    (both +-90 against t), a lossy one the span splitter_phase_range gives; the light passed has no retardance."""
    with pytest.raises(SceneError, match="p light"):
        scene_from_dict({"sources": [src()], "elements": [plate("beamsplitter", reflectance=0.5, sp_phase_deg=30)]})
    lossy = plate("beamsplitter", reflectance=0.3, transmittance=0.3, sp_phase_deg=30)
    _, res = traced([lossy, REFLECTED, PASSED], {"linear_deg": 45})
    assert stokes(res, "r")[2] == pytest.approx(math.copysign(math.sin(math.radians(30)), stokes(res, "r")[2]),
                                                abs=1e-12)
    assert stokes(res, "t")[2] == pytest.approx(0, abs=1e-12)


def test_s_and_p_spectra_move_with_the_angle_by_their_own_n_eff():
    """A filter whose s and p transmittance are edges of their own n_eff (as a maker quotes them: about 2.08 for s, 1.62
    for p), met off its design angle: each light passes its own curve at lambda / s(theta) (Spectrum.at_angle)."""
    t_s = {"edge_nm": 600, "below": 0.0, "above": 0.9, "width_nm": 40, "n_eff": 2.08, "aoi_deg": 45}
    t_p = {"edge_nm": 610, "below": 0.0, "above": 0.9, "width_nm": 40, "n_eff": 1.62, "aoi_deg": 45}
    f = plate("filter", yaw=120.0, transmittance={"s": t_s, "p": t_p})  # met at 60 deg
    scene = scene_from_dict({"sources": [src()], "elements": [f]})
    surface = scene.elements[0].surfaces[0]
    for pol, spectrum in ((S_LIGHT, surface.transmittance), (P_LIGHT, surface.transmittance_p)):
        assert isinstance(spectrum, Spectrum)
        _, res = traced([f, PASSED], pol)
        want = float(spectrum.at_angle(CHIEF_ONLY["wavelength_nm"], 60.0)[0])
        assert 0.05 < want < 0.85  # on the edge, where the angle matters
        assert power(res, "t") == pytest.approx(want, abs=1e-12)


def test_alike_s_and_p_trace_as_one_coating_bit_for_bit():
    """{s: x, p: x} is one coating: the scene is not polarized and traces as the plain value does, bit for bit."""
    plain = scene_from_dict({"sources": [src()], "elements": [plate(reflectance=0.7), REFLECTED]})
    alike = scene_from_dict({"sources": [src()], "elements": [plate(reflectance={"s": 0.7, "p": 0.7}), REFLECTED]})
    assert not alike.polarized and not alike.elements[0].surfaces[0].sp_coated
    a, b = trace(plain), trace(alike)
    assert np.array_equal(a.detector_hits["r"]["power"], b.detector_hits["r"]["power"])


@pytest.mark.parametrize("elements, match", [
    ([plate(reflectance={"s": 0.9})], r"\{s: \.\.\., p: \.\.\.\}"),
    ([plate(reflectance={"s": 0.9, "p": 1.2})], "reflectance.p"),
    ([plate("beamsplitter", reflectance={"s": 0.9, "p": 0.5}, transmittance={"s": 0.2, "p": 0.1})],
     "reflectance.s \\+ transmittance.s"),
    ([plate("beamsplitter", polarizing=True, cube_side=10, sp_phase_deg=10)], "polarizing"),
    ([plate(sp_phase_deg="a lot")], "sp_phase_deg"),
])
def test_sp_errors_say_what_to_change(elements, match):
    with pytest.raises(SceneError, match=match):
        scene_from_dict({"sources": [src()], "elements": elements})


def test_generic_sp_parts_build_polarized():
    """The Generic input couplers and thin-film polarizers (GIC- and GTFP-) give s and p apart and build as such."""
    from optomech.parts import catalog

    parts = [r["part_number"] for r in catalog.list_parts() if r["part_number"].startswith(("GIC", "GTFP"))]
    assert parts
    for part in parts:
        params = element_params(part)
        assert isinstance(params["reflectance"], dict) or isinstance(params.get("transmittance"), dict)
        scene = scene_from_dict({"sources": [src()], "elements": [
            {"name": "C", "part": part, "position": [50, 0, 0], "yaw_deg": 135}]})
        assert scene.elements[0].surfaces[0].sp_coated and scene.polarized
