"""Spectral R and T: dichroics, filters, tables, and interference coatings whose curve moves with the angle."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, det, fold

from optomech import SceneError, scene_from_dict, summarize, trace

# ------------------------------------------------------------------ dichroics and filters: R and T by wavelength

LONGPASS_R = {"edge_nm": 600, "below": 0.9, "above": 0.05, "width_nm": 20}
LONGPASS_T = {"edge_nm": 600, "below": 0.08, "above": 0.93, "width_nm": 20}


def two_colours(elements, wavelengths=(532.0, 700.0), rays=20):
    """Collimated sources on one line, one per wavelength, each of power 1, traced and summarized."""
    sources = [{**CHIEF_ONLY, "name": f"s{w:g}", "wavelength_nm": w, "diameter": 2.0, "rays": rays}
               for w in wavelengths]
    scene = scene_from_dict({"sources": sources, "elements": elements})
    return summarize(scene, trace(scene))


def test_spectral_forms_are_piecewise_linear_in_wavelength():
    from optomech.scene import _spectrum

    edge = _spectrum(LONGPASS_R, "reflectance", "t")
    # The 50% point of the two plateaus at the edge, linear over the 20 nm transition, flat beyond it.
    assert edge.at([500, 590, 600, 605, 610, 900]) == pytest.approx([0.9, 0.9, 0.475, 0.2625, 0.05, 0.05])
    step = _spectrum({"edge_nm": 600, "below": 0.0, "above": 1.0}, "transmittance", "t")
    assert step.at([599.999, 600, 600.001]).tolist() == [0.0, 0.5, 1.0]
    band = _spectrum({"band_nm": [500, 550], "inside": 0.9, "outside": 0.1, "width_nm": 10}, "transmittance", "t")
    assert band.at([400, 495, 500, 525, 550, 555, 600]) == pytest.approx([0.1, 0.1, 0.5, 0.9, 0.5, 0.1, 0.1])
    notch = _spectrum({"band_nm": [520, 545], "inside": 1e-6, "outside": 0.95}, "transmittance", "t")
    assert notch.at([532, 600]) == pytest.approx([1e-6, 0.95])


def test_a_reflectance_table_is_interpolated_linearly():
    table = {"wavelengths_nm": [500, 600, 800], "values": [0.2, 0.8, 0.4]}
    out = two_colours([fold("M", "mirror", reflectance=table), det(100, 100, axis=(0, 1, 0))],
                      wavelengths=(525.0, 600.0, 700.0))
    by = out["detectors"]["det"]["by_source"]
    assert [by[f"s{w}"]["power"] for w in (525, 600, 700)] == pytest.approx([0.35, 0.8, 0.6])


def test_a_wavelength_outside_a_table_is_refused_naming_the_element_and_the_band():
    table = {"wavelengths_nm": [500, 600], "values": [0.2, 0.8]}
    with pytest.raises(SceneError, match=r"'DM'.*'reflectance' table covers 500-600 nm.*'s700' is at 700 nm"):
        two_colours([fold("DM", "beamsplitter", reflectance=table)])
    with pytest.raises(SceneError, match=r"'F'.*'transmittance' table covers 500-600 nm"):
        two_colours([fold("F", "filter", transmittance=table, reflects=True)])


@pytest.mark.parametrize("spec, words", [
    ({"edge_nm": 600, "below": 0.9}, "an edge"),
    ({"edge_nm": 600, "below": 1.2, "above": 0.0}, "'below' is a power fraction"),
    ({"wavelengths_nm": [600, 500], "values": [0.1, 0.2]}, "increase strictly"),
    ({"wavelengths_nm": [500], "values": [0.1]}, "at least two"),
    ({"band_nm": [550, 500], "inside": 0.9, "outside": 0.0}, "0 < min < max"),
    ({"band_nm": [500, 510], "inside": 0.9, "outside": 0.0, "width_nm": 20}, "band's width"),
])
def test_spectral_mistakes_are_refused_with_what_to_change(spec, words):
    with pytest.raises(SceneError, match=words):
        two_colours([fold("DM", "beamsplitter", reflectance=spec)])


def test_reflectance_plus_transmittance_above_one_is_refused_at_its_wavelength():
    with pytest.raises(SceneError, match=r"'DM'.*1\.03 at 610 nm.*at most 1 at every wavelength"):
        two_colours([fold("DM", "beamsplitter", reflectance={"edge_nm": 600, "below": 0.9, "above": 0.1,
                                                            "width_nm": 20}, transmittance=LONGPASS_T)])


@pytest.mark.parametrize("reflects", [False, True])
def test_a_filter_without_a_transmittance_is_refused_with_a_message(reflects):
    """`transmittance: null` on a filter that reflects was an AttributeError (which the MCP server hides); it is a
    SceneError naming the element."""
    d = {"sources": [{"name": "s", "type": "collimated", "position": [0, 0, 50], "wavelength_nm": 633, "yaw_deg": 0,
                      "diameter": 2}],
         "elements": [{"name": "f", "type": "filter", "position": [50, 0, 50], "diameter": 10, "yaw_deg": 180,
                       "transmittance": None, "reflects": reflects}]}
    with pytest.raises(SceneError, match="element 'f': 'transmittance'"):
        scene_from_dict(d)


def test_a_filter_passes_its_transmittance_and_absorbs_or_reflects_the_rest():
    lp = {"edge_nm": 600, "below": 1e-6, "above": 0.93, "width_nm": 8}
    out = two_colours([fold("F", "filter", transmittance=lp), det(200)])
    by = out["detectors"]["det"]["by_source"]
    assert by["s532"]["power"] == pytest.approx(1e-6, rel=1e-9)  # OD 6
    assert by["s700"]["power"] == pytest.approx(0.93)
    assert out["detectors"]["det"]["power"] == pytest.approx(0.93 + 1e-6)
    assert out["elements"]["F"]["rays_hit"] == 40  # no reflected child rays: what it does not pass is absorbed
    # Reflecting the rest: R = 1 - T at every wavelength.
    out = two_colours([fold("F", "filter", transmittance=lp, reflects=True), det(200, name="T"),
                       det(100, 100, axis=(0, 1, 0), name="R")])
    T, R = out["detectors"]["T"]["by_source"], out["detectors"]["R"]["by_source"]
    for s, t in (("s532", 1e-6), ("s700", 0.93)):
        assert T[s]["power"] == pytest.approx(t, rel=1e-9) and R[s]["power"] == pytest.approx(1 - t)


def test_energy_is_accounted_for_at_a_lossy_dichroic():
    """What a split passes and reflects at each wavelength, plus its loss 1 - R - T, is what arrived: on the
    plateaus and inside the transition."""
    from optomech.scene import _spectrum

    out = two_colours([fold("DM", "beamsplitter", reflectance=LONGPASS_R, transmittance=LONGPASS_T),
                       det(200, name="T"), det(100, 100, axis=(0, 1, 0), name="R")], wavelengths=(532.0, 595.0, 700.0))
    r, t = _spectrum(LONGPASS_R, "r", "x"), _spectrum(LONGPASS_T, "t", "x")
    assert (r.at(595)[0], t.at(595)[0]) == pytest.approx((0.9 - 0.85 * 0.25, 0.08 + 0.85 * 0.25))
    for w in (532, 595, 700):
        got_t = out["detectors"]["T"]["by_source"][f"s{w}"]["power"]
        got_r = out["detectors"]["R"]["by_source"][f"s{w}"]["power"]
        assert got_t == pytest.approx(t.at(w)[0]) and got_r == pytest.approx(r.at(w)[0])
        assert got_t + got_r + (1 - r.at(w)[0] - t.at(w)[0]) == pytest.approx(1.0)
    # Without a transmittance a split passes 1 - R at each wavelength.
    out = two_colours([fold("DM", "beamsplitter", reflectance=LONGPASS_R), det(200, name="T")])
    assert out["detectors"]["T"]["by_source"]["s532"]["power"] == pytest.approx(0.1)
    assert out["detectors"]["T"]["by_source"]["s700"]["power"] == pytest.approx(0.95)


def test_a_plain_number_is_the_same_fraction_at_every_wavelength():
    """The kernels read R and T per wavelength; a number fills every wavelength column with itself."""
    from optomech.engine import kernels

    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [
        fold("BS", "beamsplitter", reflectance=0.3), {**fold("M", "mirror", reflectance=0.97), "position": [200, 0, 0]}]})
    surfaces = [s for el in scene.elements for s in el.surfaces]
    tab = kernels.index_table(surfaces, np.array([400.0, 633.0, 1064.0]))
    assert tab[0, :, kernels.NT_REFL].tolist() == [0.3] * 3 and tab[0, :, kernels.NT_TRANS].tolist() == [1 - 0.3] * 3
    assert tab[1, :, kernels.NT_REFL].tolist() == [0.97] * 3


# ----------------------------------------------- interference coatings: the curve moves with the angle of incidence


def _shift(theta_deg, n_eff=2.0, aoi_deg=0.0):
    """Closed form: the curve met at theta is the design curve at lambda / s."""
    return (math.sqrt(1 - math.sin(math.radians(theta_deg)) ** 2 / n_eff ** 2)
            / math.sqrt(1 - math.sin(math.radians(aoi_deg)) ** 2 / n_eff ** 2))


def _through_filter(theta_deg, wavelength_nm, transmittance, rays=1):
    """Power a filter at theta_deg to the beam passes (a beam of power 1)."""
    a = math.radians(theta_deg)
    scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "wavelength_nm": wavelength_nm, "rays": rays}], "elements": [
        {"name": "F", "type": "filter", "position": [50, 0, 0], "axis": [math.cos(a), math.sin(a), 0],
         "diameter": 25.4, "transmittance": transmittance}, det(150, diameter=40)]})
    return float(trace(scene).detector_hits["det"]["power"].sum())


def test_a_filters_edge_moves_to_shorter_wavelengths_as_it_is_tilted():
    """The smallest case of the former KNOWN_ISSUES entry: a long-pass edge at 600 nm (n_eff 2) blocks a 597 nm ray at normal incidence and
    passes it at 20 deg, where its edge lies at 600 sqrt(1 - sin^2(20 deg) / 4) = 591.2 nm."""
    lp = {"edge_nm": 600, "below": 1e-6, "above": 0.93, "n_eff": 2.0}
    assert _through_filter(0, 597, lp) == pytest.approx(1e-6, rel=1e-9)
    assert _through_filter(20, 597, lp) == pytest.approx(0.93)
    edge = 600 * _shift(20)
    assert edge == pytest.approx(591.2, abs=0.05)
    assert _through_filter(20, edge + 0.05, lp) == pytest.approx(0.93)
    assert _through_filter(20, edge - 0.05, lp) == pytest.approx(1e-6, rel=1e-9)
    # On a ramp the value is that of the design curve at lambda / s(theta), to rounding.
    ramp = {**lp, "width_nm": 10}
    for theta in (0, 5, 10, 15):
        want = 1e-6 + (0.93 - 1e-6) * min(max((597 / _shift(theta) - 600) / 10 + 0.5, 0), 1)
        assert _through_filter(theta, 597, ramp) == pytest.approx(want, rel=1e-12)
    # A curve that does not move with the angle (n_eff null) passes the same at every angle.
    flat = {**lp, "n_eff": None}
    assert _through_filter(20, 597, flat) == pytest.approx(1e-6, rel=1e-9)


def test_a_dichroic_is_its_curve_at_45_deg_and_moves_when_turned_to_50():
    """A long-pass dichroic given at 45 deg (the default for a beamsplitter): at 45 deg its curve as given, at 50 deg
    the curve at lambda / s(50 deg), s relative to 45 deg. A 565 nm ray sits on its 10 nm ramp at 567 nm."""
    refl = {"edge_nm": 567, "below": 0.95, "above": 0.03, "width_nm": 10}

    def passed(yaw_deg, spec):
        scene = scene_from_dict({"sources": [{**CHIEF_ONLY, "wavelength_nm": 565.0}], "elements": [
            {"name": "DM", "type": "beamsplitter", "position": [100, 0, 0], "yaw_deg": yaw_deg, "diameter": 25.4,
             "reflectance": spec}, det(200, diameter=40)]})
        return float(trace(scene).detector_hits["det"]["power"].sum())

    def ramp(wl):
        return 0.95 + (0.03 - 0.95) * min(max((wl - 567) / 10 + 0.5, 0), 1)

    # yaw 135: the normal at 45 deg to the beam; yaw 130 and 230: at 50 deg, on either side; yaw 140: at 40 deg.
    assert passed(135, refl) == pytest.approx(1 - ramp(565), rel=1e-12)
    s = _shift(50, aoi_deg=45)
    assert s < 1
    for yaw in (130, 230):
        assert passed(yaw, refl) == pytest.approx(1 - ramp(565 / s), rel=1e-12)
    assert passed(130, refl) > passed(135, refl) + 0.05  # its edge moved below 565 nm: more of the ray passes
    assert passed(140, refl) == pytest.approx(1 - ramp(565 / _shift(40, aoi_deg=45)), rel=1e-12)
    assert passed(140, refl) < passed(135, refl) - 0.05  # met less steeply: the edge moved up, less passes
    # Given at normal incidence instead, the same curve at 45 deg is already shifted.
    assert passed(135, {**refl, "aoi_deg": 0}) == pytest.approx(1 - ramp(565 / _shift(45)), rel=1e-12)


def test_spectrum_angle_shift_matches_its_closed_form_and_its_samples_are_the_curve():
    from optomech.scene import Spectrum, _spectrum

    edge = _spectrum({**LONGPASS_R, "n_eff": 1.8, "aoi_deg": 45}, "reflectance", "t", 45.0)
    assert (edge.n_eff, edge.aoi_deg) == (1.8, 45.0)
    assert edge.shift([45])[0] == pytest.approx(1.0, abs=1e-15)
    assert edge.shift([0, 60]) == pytest.approx([_shift(0, 1.8, 45), _shift(60, 1.8, 45)])
    wl = np.linspace(400, 800, 401)
    for spec in (LONGPASS_R, {"edge_nm": 600, "below": 0.0, "above": 1.0},
                 {"band_nm": [500, 550], "inside": 0.9, "outside": 0.1, "width_nm": 10},
                 {"band_nm": [520, 545], "inside": 1e-6, "outside": 0.95},
                 {"wavelengths_nm": [400, 600, 800], "values": [0.2, 0.8, 0.4]}):
        sp = _spectrum(spec, "transmittance", "t", 0.0)
        nodes, values = sp.samples()
        assert np.interp(wl, nodes, values) == pytest.approx(sp.at(wl), abs=1e-12)
        assert Spectrum.at_angle(sp, wl, 0.0) == pytest.approx(sp.at(wl), abs=1e-12)
    # A grating's efficiency does not take an angle.
    assert _spectrum(LONGPASS_R, "efficiency", "t").n_eff is None


@pytest.mark.parametrize("spec, words", [
    ({**LONGPASS_R, "n_eff": 0.8}, "'n_eff' is the coating's effective index"),
    ({**LONGPASS_R, "aoi_deg": 95}, "'aoi_deg' is the angle of incidence"),
])
def test_angle_mistakes_are_refused_with_what_to_change(spec, words):
    with pytest.raises(SceneError, match=words):
        two_colours([fold("DM", "beamsplitter", reflectance=spec)])


def test_one_coating_has_one_angle_and_a_grating_takes_none():
    with pytest.raises(SceneError, match="same 'n_eff' and 'aoi_deg'"):
        two_colours([fold("DM", "beamsplitter", reflectance={**LONGPASS_R, "n_eff": 1.8}, transmittance=LONGPASS_T)])
    with pytest.raises(SceneError, match="does not take 'n_eff'"):
        two_colours([{"name": "G", "type": "grating", "position": [100, 0, 0], "yaw_deg": 135, "diameter": 25.4,
                      "lines_per_mm": 600, "order": 1, "reflects": True, "efficiency": {**LONGPASS_R, "n_eff": 2}}])


def test_catalog_dichroic_and_filter_carry_their_spectra_into_the_trace():
    """The generated long-pass dichroic (edge 585 nm) and filter (cut-on 597 nm, OD 5): 532 nm is reflected by the
    one and blocked by the other, 700 nm passes both, as their records' edges say."""
    out = two_colours([{"name": "DM", "part": "GDM25-585V", "position": [100, 0, 0], "yaw_deg": 135},
                       {"name": "F", "part": "GLP25-597V", "position": [150, 0, 0], "axis": [1, 0, 0]},
                       det(200, name="T"), det(100, 100, axis=(0, 1, 0), name="R")])
    T, R = out["detectors"]["T"]["by_source"], out["detectors"]["R"]["by_source"]
    assert R["s532"]["power"] == pytest.approx(0.95) and R["s700"]["power"] == pytest.approx(0.04)
    assert T["s532"]["power"] == pytest.approx(0.03 * 1e-5, rel=1e-9)
    assert T["s700"]["power"] == pytest.approx(0.93 * 0.92)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rays", [1, 300])
def test_an_extinguished_colour_counts_crossings_but_does_not_enlarge_the_spot(reverse, rays):
    beam = dict(CHIEF_ONLY, name="red", rays=rays, wavelength_nm=700, diameter=2)
    rejected = dict(beam, name="green", position=[0, 8, 0], wavelength_nm=532, rays=300)
    sources = [beam, rejected]
    if reverse:
        sources.reverse()
    stop = fold("F", "filter", yaw_deg=180, transmittance={"edge_nm": 600, "below": 0, "above": 1})
    scene = scene_from_dict({"sources": sources, "elements": [stop, det(200, diameter=24)]})
    result = trace(scene)
    report = summarize(scene, result)["detectors"]["det"]
    assert report["rays"] == rays + 300 and report["power"] == 1
    assert report["by_source"]["green"] == {"rays": 300, "power": 0, "dark": True}
    red = report["by_source"]["red"]
    for key in ("max_radius_mm", "centroid_mm", "collimated", "wavefront_reference", "wavefront_rms_waves"):
        assert report[key] == red[key]
    assert report["max_radius_mm"] == pytest.approx(1 if rays > 1 else 0, abs=0.01)
    assert report["wavefront_rms_waves"] == (0 if rays > 1 else None)
