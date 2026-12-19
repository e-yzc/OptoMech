"""Meridional CPU autodiff against central differences, Optiland and the paraxial thick lens."""

import json
import math
import os
from dataclasses import replace

import pytest

from optomech.scene import SceneError
from optomech.sequential.autodiff import _value_gradient, optimize
from optomech.sequential.model import Lens, Prescription


@pytest.fixture(autouse=True)
def require_torch():
    # CI's extras job sets OPTOMECH_REQUIRE_TORCH=1, so that a missing PyTorch fails there instead of skipping.
    if os.environ.get("OPTOMECH_REQUIRE_TORCH") == "1":
        import torch  # noqa: F401
    else:
        pytest.importorskip("torch")


def _pair():
    return Prescription("pair", (
        Lens("L", 45.0, -65.0, 5.0, 20.0, "N-BK7", 15.0),
        Lens("M", math.inf, -80.0, 5.0, 20.0, 1.6, 35.0),
    ), (486.1, 656.3), 8.0)


def test_autodiff_matches_radius_and_spacing_differences():
    spec = _pair()
    keys = [("L", "r1"), ("L", "r2"), ("L", "gap_after"), ("M", "gap_after")]
    _, derivatives = _value_gradient(spec, keys)
    for (name, attr), derivative in zip(keys, derivatives):
        def shifted(step):
            lenses = tuple(replace(lens, **{attr: getattr(lens, attr) + step}) if lens.name == name else lens
                           for lens in spec.lenses)
            return _value_gradient(replace(spec, lenses=lenses), keys)[0]
        for h in (1e-4, 1e-5):
            assert derivative == pytest.approx((shifted(h) - shifted(-h)) / (2 * h), rel=1e-7)


def test_autodiff_improvement_matches_optiland():
    pytest.importorskip("optiland")
    from optomech.sequential.optiland import analyze

    spec = _pair()
    best, report = optimize(spec, [("L", "r1", 30, 60), ("M", "gap_after", 10, 50)], max_iterations=10)
    json.dumps(report, allow_nan=False)
    assert report["after_rms_spot_mm"] < report["before_rms_spot_mm"]
    for design, key in ((spec, "before_rms_spot_mm"), (best, "after_rms_spot_mm")):
        rows = analyze(design)["wavelengths"]
        assert all(row["pupil_fraction"] == 1 for row in rows)
        assert report[key] ** 2 == pytest.approx(sum(row["rms_spot_radius_mm"] ** 2 for row in rows) / len(rows),
                                               rel=1e-8)


def test_focus_gap_matches_paraxial_back_focus_and_respects_bounds():
    # Plano-convex singlet with power (n-1)/R, rear principal plane t/n before the rear vertex.
    lens = Lens("L", 25.0, math.inf, 6.0, 15.0, 1.5, 30.0)
    spec = Prescription("focus", (lens,), (550.0,), 0.02)
    best, _ = optimize(spec, [("L", "gap_after", 20, 60)])
    assert best.lenses[0].gap_after == pytest.approx(25 / 0.5 - 6 / 1.5, abs=1e-4)
    limited, _ = optimize(spec, [("L", "gap_after", 20, 40)])
    assert limited.lenses[0].gap_after == 40


def test_clipping_and_intersecting_glass_are_rejected():
    spec = _pair()
    a, b = spec.lenses
    with pytest.raises(SceneError, match="clips"):
        optimize(replace(spec, lenses=(a, replace(b, diameter=2))), [("L", "r1", 30, 50)])
    with pytest.raises(SceneError, match="clearance"):
        optimize(replace(spec, lenses=(replace(a, r2=45, gap_after=0.1), b)), [("L", "r1", 30, 50)])
