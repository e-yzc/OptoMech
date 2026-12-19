"""Fixed-plane scalar imaging against the Airy disc, the circular pupil MTF and pure defocus."""

import importlib.util
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.sequential.imaging import analyze_image
from optomech.sequential.model import Lens, Prescription

pytestmark = pytest.mark.skipif(importlib.util.find_spec("optiland") is None, reason="requires the verify group")

# In air at n = 1.5 the curved face has power 1/100 and the glass translates the focus by 3/1.5.
LENS = Lens("plano", 50, math.inf, 3, 15, 1.5, 98)


def test_airy_and_circular_pupil_mtf_at_two_colours():
    from scipy.special import j1

    # f/500 suppresses spherical aberration and the nonlinear angular mapping.
    out = analyze_image(Prescription("airy", (LENS,), (500.0, 700.0), 0.2))
    json.dumps(out, allow_nan=False)
    assert [r["wavelength_nm"] for r in out["wavelengths"]] == [500.0, 700.0]
    for row in out["wavelengths"]:
        wavelength = row["wavelength_nm"] / 1000  # µm
        u = 2 * np.pi * 0.001 * np.array(row["radius_um"][1:]) / wavelength
        assert row["psf"][0] == pytest.approx(1, abs=1e-7)
        np.testing.assert_allclose(row["psf"][1:], (2 * j1(u) / u) ** 2, atol=3e-6)
        cutoff = 2 * 0.001 * 1000 / wavelength
        assert row["cutoff_lp_mm"] == pytest.approx(cutoff, rel=2e-6)
        assert row["frequency_lp_mm"][-1] == row["cutoff_lp_mm"]
        f = np.clip(np.array(row["frequency_lp_mm"]) / cutoff, 0, 1)
        np.testing.assert_allclose(row["mtf"], 2 / np.pi * (np.arccos(f) - f * np.sqrt(1 - f**2)), atol=3e-6)
        assert row["mtf"][-1] == 0


def test_defocus_and_spherical_aberration_are_retained():
    # A 20 mm displacement at NA .005 gives half a wave edge to centre. The intensity is sinc²(1/2).
    shifted = replace(LENS, gap_after=118)
    row = analyze_image(Prescription("defocus", (shifted,), (500.0,), 1.0))["wavelengths"][0]
    assert row["on_axis_relative_intensity"] == pytest.approx((2 / math.pi) ** 2, abs=0.001)
    # At the paraxial focus an f/10 spherical singlet loses contrast relative to an ideal pupil.
    fast = analyze_image(Prescription("aberration", (LENS,), (500.0,), 10.0))["wavelengths"][0]
    assert 0 < fast["psf"][0] < 0.8
    assert fast["mtf"][len(fast["mtf"]) // 2] < 0.3


@pytest.mark.parametrize(("lens", "error"), [
    (replace(LENS, r1=math.inf), "converging"),
    (replace(LENS, diameter=2), "pupil samples lost"),
    (replace(LENS, gap_after=300), "phase slope"),
])
def test_unsupported_pupils_fail_explicitly(lens, error):
    with pytest.raises(SceneError, match=error):
        analyze_image(Prescription("bad", (lens,), (500.0,), 4.0))
