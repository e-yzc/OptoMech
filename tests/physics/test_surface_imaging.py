"""Reference-sphere diffraction on ordered optical surfaces."""

import math

import numpy as np
import pytest

from optomech.scene import SceneError, load_prescription
from optomech.sequential.design import PreparedPrescription
from optomech.sequential.exchange import Face, System


def _paraboloid():
    # A parabola z = -r²/(4f) has a perfect reflected focus at z = -f.
    return System(
        "mirror",
        4.0,
        [550.0],
        [
            Face(thickness=math.inf),
            Face(thickness=-100.0, mirror=True, stop=True, semi_diameter=2.0, a2=-1 / 400),
            Face(),
        ],
    )


def test_paraboloid_diffraction():
    prepared = PreparedPrescription(_paraboloid())
    pupil = prepared.exit_pupil(550.0)
    assert pupil["image_distance_mm"] == 100.0
    np.testing.assert_allclose(pupil["opd_mm"][pupil["valid"]], 0.0, atol=1e-12)
    image = prepared.imaging(samples=288, defocus_mm=[0.0, 1.0])
    assert image["power"] == pytest.approx(1.0)
    assert image["strehl"] == pytest.approx(1.0, abs=1e-12)
    assert image["through_focus"][0]["mtf"] == image["mtf"]
    assert image["through_focus"][1]["strehl"] < 0.8
    # Incoherent diffraction MTF of a circular pupil. At small NA, the
    # residual nonuniform apodization of the parabola is negligible.
    na = 2 / (100 + 4 / 400)
    cutoff = 2 * na / 550e-6
    f = np.minimum(1.0, np.array(image["frequency_lp_mm"]) / cutoff)
    mtf = (2 / np.pi) * (np.arccos(f) - f * np.sqrt(1 - f * f))
    np.testing.assert_allclose(image["mtf"], mtf, atol=0.007)
    np.testing.assert_allclose(image["sagittal_mtf"], mtf, atol=0.007)


def test_chromatic_defocused_doublet():
    spec = load_prescription("examples/sequential/doublet.yaml")
    solved, _ = PreparedPrescription(spec).focus([10, 200])
    prepared = PreparedPrescription(solved)
    report = prepared.imaging(samples=128, field_deg=[1.0, -2.0])
    assert report["weights"] == [0.25, 0.5, 0.25]
    assert report["power"] == pytest.approx(np.sum(report["psf_per_mm2"]) * report["pixel_mm"] ** 2)
    assert report["power"] == pytest.approx(sum(s["power"] for s in report["by_source"].values()))
    assert len(report["by_source"]) == 3
    expected = prepared.trace(field_deg=[1.0, -2.0], detailed=True)["by_source"]
    np.testing.assert_allclose(report["reference_image_mm"], expected["source_2"]["rays"][0, :2], atol=1e-12)
    mixed = sum(
        s["power"] * (np.array(s["otf"]["real"]) + 1j * np.array(s["otf"]["imag"]))
        for s in report["by_source"].values()
    )
    np.testing.assert_allclose(abs(mixed) / report["power"], report["mtf"], atol=1e-12)
    assert 0 < report["strehl"] <= 1.0


def test_field_and_detector_crop():
    system = System(
        "positive lens",
        4.0,
        [550.0],
        [
            Face(thickness=math.inf),
            Face(stop=True, semi_diameter=2.0, thickness=1),
            Face(radius=50, thickness=3, material=1.5),
            Face(thickness=98),
            Face(semi_diameter=0.1),
        ],
        fields_deg=[[0.0, 2.0]],
        aiming="iterative",
    )
    prepared = PreparedPrescription(system)
    assert prepared.trace()["by_source"]["source_1"]["hits"] == 0
    result = prepared.imaging(samples=128)
    assert result["before_sensor_crop"]
    assert result["reference_image_mm"][1] > 3
    assert result["tangential_axis"] == [0.0, 1.0]
    assert result["mtf"][0] == pytest.approx(1.0)
    assert result["sagittal_mtf"][0] == pytest.approx(1.0)


def test_reject_bad_inputs():
    p = PreparedPrescription(_paraboloid())
    for opts in (
        dict(samples=31),
        dict(weights=[0]),
        dict(defocus_mm=[math.nan]),
        dict(field_deg=[0.0, 90.0]),
        dict(samples=64, defocus_mm=[50.0]),
    ):
        with pytest.raises(SceneError):
            p.imaging(**opts)
    with pytest.raises(SceneError, match="wavelength"):
        p.exit_pupil(555.0)
