"""Single-mode fibres: Marcuse's mode model, catalog MFDs, coupling closed forms, Self's waist, mode spread."""

import math

import numpy as np
import pytest
from physics_bench import FIBRE, det, fibre_pair, gaussian, wave_at

from optomech import SceneError, scene_from_dict, trace
from optomech.parts.catalog import list_parts


def test_lens_moves_the_image_waist_as_selfs_formula_says():
    # Self (1983): a waist of Rayleigh range zR at s before a lens f is imaged to s' = f + f^2 (s - f) / ((s - f)^2
    # + zR^2), with waist w f / sqrt((s - f)^2 + zR^2). Here a fibre's collimated beam, whose waist is at the first
    # lens's back focal plane, meets a second lens 75 mm past it.
    f, w1 = 25.0, 780e-6 * 25 / (math.pi * FIBRE)
    zr1 = math.pi * w1**2 / 780e-6
    s = 75.0
    shift = f * f * (s - f) / ((s - f) ** 2 + zr1**2)
    lenses = [{"name": f"L{i}", "type": "ideal_lens", "position": [x, 0, 0], "axis": [1, 0, 0], "focal_length": f,
               "diameter": 15} for i, x in ((1, 25), (2, 125))]
    got = wave_at([*lenses, det(150, diameter=2.5)], gaussian(FIBRE, wavelength_nm=780))
    assert got["waist_shift_mm"] == pytest.approx([shift] * 2, rel=2e-3)
    assert got["waist_diameter_mm"] == pytest.approx([2 * w1 * f / math.sqrt((s - f) ** 2 + zr1**2)] * 2, rel=5e-4)


def test_fibre_coupling_matches_the_closed_forms():
    src = gaussian(FIBRE, wavelength_nm=780)
    zr = math.pi * FIBRE**2 / 780e-6
    assert wave_at(fibre_pair(), src, "fibre")["coupling"] == pytest.approx(1, abs=2e-4)
    # lateral offset d: exp(-d^2 / w^2)
    assert wave_at(fibre_pair(dy=0.02), src, "fibre")["coupling"] == pytest.approx(math.exp(-(0.02 / FIBRE) ** 2), abs=1e-3)
    # defocus dz: 1 / (1 + (dz / (2 zR))^2)
    assert wave_at(fibre_pair(dx=2.0), src, "fibre")["coupling"] == pytest.approx(1 / (1 + (2.0 / (2 * zr)) ** 2), abs=1e-3)
    # mismatched mode radii w1, w2 at a common waist: (2 w1 w2 / (w1^2 + w2^2))^2
    w2 = 1.5 * FIBRE
    expect = (2 * FIBRE * w2 / (FIBRE**2 + w2**2)) ** 2
    assert wave_at(fibre_pair(mfd=2 * w2), src, "fibre")["coupling"] == pytest.approx(expect, abs=1e-3)


def test_fibre_mode_follows_marcuses_formula():
    # w / a = 0.65 + 1.619 V^-1.5 + 2.879 V^-6 (Marcuse 1977), V = 2 pi a NA / lambda = 2.405 lambda_c / lambda.
    from optomech.parts import fiber

    a, na = 2.0, 0.13  # um
    cutoff = 2 * math.pi * a * na / 2.405 * 1e3  # nm
    for wl in (780.0, 850.0, 980.0):
        v = 2 * math.pi * a * na / (wl * 1e-3)
        assert fiber.mfd_um(a, cutoff, wl) == pytest.approx(2 * a * (0.65 + 1.619 * v**-1.5 + 2.879 * v**-6), rel=1e-12)
    assert fiber.w_over_a(2.405) == pytest.approx(1.10, abs=2e-3)  # at the cutoff the mode is 10% wider than the core
    # Two MFD points fix both numbers: the fit gives back the fibre that made them.
    record = {"part_number": "T", "optical": {"wavelength_range_nm": [800, 1000], "mode_field_diameter_um": [
        {"wavelength_nm": w, "value": fiber.mfd_um(a, cutoff, w)} for w in (800.0, 1000.0)]}}
    got = fiber.fit(record)
    assert got.core_radius_um == pytest.approx(a, rel=1e-6) and got.cutoff_nm == pytest.approx(cutoff, rel=1e-6)
    assert got.na == pytest.approx(na, rel=1e-6)


@pytest.mark.parametrize("part", [p["part_number"] for p in list_parts("fiber")])
def test_fibre_model_reproduces_the_stated_mode_field_diameters(part):
    # Every MFD the record states (the vendor's for a real fibre), within its tolerance or range; the model's MFD
    # grows with the wavelength across the band.
    from optomech.parts import catalog, fiber

    mode = fiber.mode(part)
    for wl, nominal, lo, hi in fiber.spec_points(catalog.load_part(part)):
        assert lo <= mode.mfd_um(wl) <= hi
        assert mode.mfd_um(wl) == pytest.approx(nominal, abs=0.05)  # a fit, not just inside the tolerance
    band = np.linspace(*mode.band_nm, 9)
    assert np.all(np.diff([mode.mfd_um(w) for w in band]) > 0)
    with pytest.raises(ValueError, match="single-mode"):
        mode.mfd_um(mode.band_nm[0] - 1)


def test_780hp_mode_grows_from_780_to_970_nm():
    # The vendor states 5.0 +/- 0.5 um at 850 nm (cutoff 730 nm); the model carries it across the band.
    from optomech.parts import fiber

    mode = fiber.mode("780HP")
    assert mode.mfd_um(850) == pytest.approx(5.0, abs=1e-9)
    assert 4.6 < mode.mfd_um(780) < 4.8 and 5.6 < mode.mfd_um(970) < 5.8


def test_fibre_coupling_uses_the_mode_at_each_sources_wavelength():
    # Beams of waist radius w at the fibre face couple fully where the mode matches them and, where it is w2, as
    # (2 w w2 / (w^2 + w2^2))^2; the coupling of both is the power-weighted mean.
    from optomech import wave
    from optomech.parts import fiber

    w2 = 1.5 * FIBRE
    face = {"name": "f", "type": "detector", "position": [0.001, 0, 0], "axis": [1, 0, 0], "diameter": 2,
            "mode_field_diameter": {"wavelengths_nm": [700, 900], "values": [2 * FIBRE, 2 * w2]}}
    mismatch = (2 * FIBRE * w2 / (FIBRE**2 + w2**2)) ** 2
    sources = [gaussian(FIBRE, wavelength_nm=700, name="a"), gaussian(FIBRE, wavelength_nm=900, name="b")]
    for src, expect in zip(sources, (1.0, mismatch)):
        hits = trace(scene_from_dict({"sources": [src], "elements": [face]})).detector_hits["f"]
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(expect, abs=1e-3)
    both = trace(scene_from_dict({"sources": sources, "elements": [face]})).detector_hits["f"]
    assert float(wave.total_coupling(both)[0]) == pytest.approx((1 + mismatch) / 2, abs=1e-3)
    r, c = wave.coupling_residuals(both, with_coupling=True)
    assert c == pytest.approx((1 + mismatch) / 2, abs=1e-3) and float((r**2).sum()) == pytest.approx(1 - c, abs=1e-6)
    # A catalog fibre: the beam made to the 780HP mode at 850 nm couples fully at 850 nm only.
    mode = fiber.mode("780HP")
    w, w950 = mode.mfd_mm(850) / 2, mode.mfd_mm(950) / 2
    fibre_face = {k: v for k, v in face.items() if k != "mode_field_diameter"} | {"fiber": "780HP"}
    for wl, expect in ((850, 1.0), (950, (2 * w * w950 / (w * w + w950 * w950)) ** 2)):
        hits = trace(scene_from_dict({"sources": [gaussian(w, wavelength_nm=wl)],
                                      "elements": [fibre_face]})).detector_hits["f"]
        assert float(wave.total_coupling(hits)[0]) == pytest.approx(expect, abs=1e-3)
    assert expect < 0.99


def test_fibre_errors_say_what_to_change():
    face = {"name": "f", "type": "detector", "position": [10, 0, 0], "axis": [1, 0, 0], "diameter": 2}
    with pytest.raises(SceneError, match=r"'780HP' is single-mode and specified from 780 to 970 nm.*630HP"):
        scene_from_dict({"sources": [gaussian(0.5, wavelength_nm=633)], "elements": [{**face, "fiber": "780HP"}]})
    with pytest.raises(SceneError, match="Catalog fibres: .*780HP"):
        scene_from_dict({"sources": [gaussian(0.5, wavelength_nm=850)], "elements": [{**face, "fiber": "LA1951"}]})
    with pytest.raises(SceneError, match="not both"):
        scene_from_dict({"sources": [gaussian(0.5, wavelength_nm=850)],
                         "elements": [{**face, "fiber": "780HP", "mode_field_diameter": 0.005}]})
    table = {"wavelengths_nm": [800, 900], "values": [0.005, 0.0055]}
    with pytest.raises(SceneError, match="table covers 800-900 nm only.*never extrapolated"):
        scene_from_dict({"sources": [gaussian(0.5, wavelength_nm=780)], "elements": [{**face, "mode_field_diameter": table}]})
    with pytest.raises(SceneError, match="in mm"):
        scene_from_dict({"sources": [gaussian(0.5, wavelength_nm=850)],
                         "elements": [{**face, "mode_field_diameter": {**table, "values": [5, 5.5]}}]})


@pytest.mark.usefixtures("field_coupling")
def test_light_of_an_offset_beam_spreads_over_the_modes_as_poisson():
    # A Gaussian beam offset by d from a fibre mode of the same size has a share e^-a a^n / n! in the n-th
    # Hermite-Gauss mode along the offset, a = d^2 / w^2.
    from optomech import wave

    d = 0.02
    scene = scene_from_dict({"sources": [gaussian(FIBRE, wavelength_nm=780)], "elements": [
        {"name": "f", "type": "detector", "position": [0.001, d, 0], "axis": [1, 0, 0], "diameter": 2,
         "mode_field_diameter": 2 * FIBRE}]})
    hits = trace(scene).detector_hits["f"]
    shares = (np.abs(wave.mode_overlaps(wave.groups(hits)[0], FIBRE)) ** 2).tolist()  # 00, 10, 01, 20, 11, 02
    a = (d / FIBRE) ** 2
    assert shares[0] == pytest.approx(math.exp(-a), abs=1e-3)
    assert shares[1] == pytest.approx(math.exp(-a) * a, abs=1e-3)
    assert shares[3] == pytest.approx(math.exp(-a) * a * a / 2, abs=1e-3)
    assert max(shares[2], shares[4], shares[5]) < 1e-6
    residuals = wave.coupling_residuals(hits)
    assert float((residuals**2).sum()) == pytest.approx(1 - shares[0], abs=1e-9)
    same, coupled = wave.coupling_residuals(hits, with_coupling=True)
    assert np.array_equal(same, residuals) and coupled == pytest.approx(shares[0], rel=1e-12)
