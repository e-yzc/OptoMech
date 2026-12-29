"""Validate the native YAML-to-report path against ordinary scene construction and trace."""

from pathlib import Path

import numpy as np
import pytest

from optomech import geometric_trace, load_scene, trace

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.mark.parametrize("name", ["worst_field", "beam_expander", "clipped_beam", "achromat"])
def test_geometric_report(name):
    path = EXAMPLES / f"{name}.yaml"
    result = trace(load_scene(path))
    report = geometric_trace(path, hits=True)
    assert report["rays_launched"] == result.rays_launched
    assert report["rays_escaped"] == result.escaped
    assert report["rays_blocked"] == sum(b["rays"] for b in result.blockers)
    assert [s["hits"] for s in report["surfaces"]] == result.surface_hits
    assert report["collisions"] is None
    assert set(report["detectors"]) == set(result.detector_hits)
    for detector, ref in result.detector_hits.items():
        hits = [h for h in report["hits"] if h["detector"] == detector]
        np.testing.assert_array_equal([h["ray"] for h in hits], ref["ray"])
        for field in ("x", "y", "dir", "power", "opl", "wavelength_nm"):
            np.testing.assert_allclose([h[field] for h in hits], ref[field], atol=1e-11, rtol=1e-12)
        spot = report["detectors"][detector]
        assert spot["power"] == pytest.approx(ref["power"].sum(), rel=1e-12)
        if name == "worst_field":
            assert spot["by_source"]["near"]["best_focus_shift_mm"] == pytest.approx(-2)
            assert spot["by_source"]["far"]["best_focus_shift_mm"] == pytest.approx(2)
    if name == "beam_expander":
        assert report["mechanics"]["assemblies"]["L1"]["bolt_hole_mm"] == [50, -25]


def test_geometric_never_downgrades_unsupported_physics(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        geometric_trace(EXAMPLES / "fiber_to_fiber.yaml")
    path = tmp_path / "duplicate.yaml"
    path.write_text("elements: []\nelements: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        geometric_trace(path)
