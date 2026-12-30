"""Fixed prescriptions share the benchmark ray, aperture and power conventions."""

import numpy as np
import pytest

from optomech.analysis.irradiance import irradiance
from optomech.engine.trace import trace
from optomech.scene import load_prescription, prescription_from_dict
from optomech.sequential.design import PreparedPrescription


def test_normal_plate_and_total_internal_reflection():
    plate = dict(name="plate", r1=".inf", r2=".inf", thickness=6, diameter=10, material=1.5, gap_after=12)
    data = dict(kind="sequential", name="plate", lenses=[plate], wavelengths_nm=[589], entrance_pupil_mm=10)
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=3, detailed=True)["by_source"]["source_1"]
    assert result["power"] == pytest.approx((1 - (0.5 / 2.5)**2)**2)
    assert result["mean_opl_mm"] == pytest.approx(10 + 1.5*6 + 12)
    np.testing.assert_allclose(result["rays"][:, :2] ** 2 @ np.ones(2), np.linspace(0, 25, 7))
    # At the spherical exit sin(i) = pupil radius / |R|, critical radius = 4 mm.
    plate["r2"] = -6
    p = PreparedPrescription(prescription_from_dict(data), rays=7)
    result = p.trace(batch_size=1)["by_source"]["source_1"]
    assert result["tir"] == 3 and result["hits"] == 4


def test_ordered_hits_and_direct_image_match_bench():
    p = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"), rays=103)
    t = trace(p.scene, block=False)
    h = t.detector_hits[p.detector]
    result = p.trace(batch_size=29, detailed=True)
    rows = np.concatenate([block["rays"] for block in result["by_source"].values()])
    expected = np.column_stack([h["x"], h["y"], h["dir"], h["power"], h["opl"]])
    np.testing.assert_allclose(rows[:, :7], expected, rtol=1e-13, atol=1e-13)
    opts = {"source": "source_2", "bins": (15, 21), "size_mm": (0.2, 0.2)}
    actual = p.irradiance(batch_size=31, **opts)
    reference = irradiance(p.scene, t, p.detector, **opts)
    np.testing.assert_allclose(actual["irradiance_per_mm2"], reference["irradiance_per_mm2"], rtol=1e-13)
