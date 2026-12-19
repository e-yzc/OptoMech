"""A report takes the field's coupling where the paraxial one is rough, and only there."""

from optomech.analysis import report


def _stub(monkeypatch, rough):
    paraxial = {"model": "paraxial", "coupling": 0.11, "coupled_power": 0.11, **({"rough": True} if rough else {})}
    monkeypatch.setattr(report, "fiber_report", lambda hits, paths=None: dict(paraxial))
    monkeypatch.setattr(report.wave.paraxial, "arrived", lambda hits: 0.5)


def test_a_rough_paraxial_coupling_reports_the_field(monkeypatch):
    _stub(monkeypatch, rough=True)
    out = report.fiber_block({}, {"coupling": 0.65})
    assert out["model"] == "field" and out["coupling"] == 0.65 and out["paraxial_coupling"] == 0.11
    assert out["coupled_power"] == 0.325


def test_a_smooth_coupling_or_no_field_keeps_the_paraxial(monkeypatch):
    _stub(monkeypatch, rough=False)
    assert report.fiber_block({}, {"coupling": 0.65})["coupling"] == 0.11
    _stub(monkeypatch, rough=True)
    assert report.fiber_block({}, None)["model"] == "paraxial"


def test_fiber_report_fits_each_path_once(monkeypatch):
    import numpy as np

    # The two fitted paths carry 0.7 of the power. The remaining 0.3 has no chief beam.
    hits = {"chief_source": np.array([0, 0, 0]), "chief_ok": np.array([True, True, False]),
            "power": np.array([0.5, 0.2, 0.3])}
    calls = []

    def fit(hits):
        calls.append(hits)
        return [dict(power=0.5, coupling=0.6, paraxial=0.8, aberration_waves=0.02, passed=0.75),
                dict(power=0.2, coupling=0.1, paraxial=0.2, aberration_waves=0.3, passed=1.0)]

    monkeypatch.setattr(report.wave.paraxial, "path_couplings", fit)
    result = report.fiber_report(hits)
    assert len(calls) == 1
    assert result["coupling"] == result["coupled_power"] == 0.32
    assert result["beam_coupling"] == 0.8 and result["paths"] == 2 and result["rough"]
    assert result["power_without_chief_beam"] == 0.3


def test_combined_fiber_report_reuses_the_sources_fits(monkeypatch):
    import pytest
    from physics_bench import FIBRE, fibre_pair, gaussian

    from optomech import scene_from_dict, summarize, trace

    a = gaussian(FIBRE, rays=250, wavelength_nm=780)
    b = dict(a, name="wide", waist_diameter=4 * FIBRE, power=0.5)
    scene = scene_from_dict({"sources": [a, b], "elements": fibre_pair()})
    result = trace(scene, wave=False)
    fits = []
    fit = report.wave.paraxial.aberration

    def count(hits, m):
        fits.append(int(hits["chief_source"][m][0]))
        return fit(hits, m)

    monkeypatch.setattr(report.wave.paraxial, "aberration", count)
    out = summarize(scene, result)["detectors"]["fibre"]
    assert sorted(fits) == [0, 1]
    assert out["by_source"]["src"]["fiber"]["coupling"] == pytest.approx(1, abs=1e-6)
    assert out["by_source"]["wide"]["fiber"]["coupling"] == pytest.approx(0.64, abs=1e-6)
    assert out["fiber"]["coupling"] == pytest.approx(0.88, abs=1e-6)
