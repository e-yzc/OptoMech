"""A relative arm piston changes a Michelson fringe while each wavefront stays flat."""

import json
import math

import pytest
from physics_bench import LAM, TABLE, _michelson_data, gaussian, monitor

from optomech import scene_from_dict, summarize, trace, wave
from optomech.scene import C_MM_MHZ


def _report(data):
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene), collisions="primitives")
    json.dumps(report, allow_nan=False)
    return report


@pytest.mark.parametrize(("move", "fringe"), [(0.0, 1.0), (LAM / 4, 0.0)])
def test_michelson_piston_changes_the_port_without_aberration(move, fringe):
    data = _michelson_data(d1=move, back=False)
    data["table"] = TABLE
    for item in data["sources"] + data["elements"]:
        item["position"][2] = 75
    data["sources"][0]["body"] = {"size": [20, 10, 10]}
    report = _report(data)
    out = report["detectors"]["out"]
    assert out["wave"]["port_power"] == pytest.approx(fringe, abs=1e-6)
    assert out["power"] == pytest.approx(0.5)
    assert out["power_basis"] == "ray_counted"
    assert "wave.port_power" in out["power_note"]
    assert out["wavefront_rms_waves"] is None and out["wavefront_reference"] is None
    arms = out["wavefront_by_path"]
    assert len(arms) == 2
    assert {arm["direction"] for arm in arms} == {"forward"}
    assert len({arm["path"] for arm in arms}) == 2
    assert abs(arms[1]["mean_opl_mm"] - arms[0]["mean_opl_mm"]) == pytest.approx(2 * move, abs=1e-6)
    for arm in arms:
        assert arm["power"] == pytest.approx(0.25)
        assert arm["wavefront_reference"] == "plane"
        assert arm["wavefront_rms_waves"] == pytest.approx(0, abs=1e-6)
    box = next(b for b in report["blocked"] if b["role"] == "laser")
    assert box["power"] == pytest.approx(0.5)
    assert box["power_basis"] == "ray_counted"
    assert any("ray-counted" in msg and "interference" in msg for msg in report["diagnostics"])


def test_mixed_monitor_crossings_do_not_sum_a_single_field(monkeypatch):
    from optomech.analysis import detector_report
    from optomech.analysis import report as analysis

    def no_sum(*args, **kwargs):
        pytest.fail("opposing monitor fields must not be summed")

    monkeypatch.setattr(analysis, "measured_beam", no_sum)
    monkeypatch.setattr(detector_report, "field_stokes", no_sum)
    data = {"sources": [gaussian(0.5, rays=200, polarization={"linear_deg": 0})],
            "elements": [monitor(25), {"name": "mirror", "type": "mirror", "position": [50, 0, 0],
                                       "yaw_deg": 180, "diameter": 20}]}
    report = _report(data)
    back = report["detectors"]["back"]
    assert back["wavefront_rms_waves"] is None
    assert "both directions" in back["wave"]["skipped"]
    assert any("back" in msg and "both directions" in msg for msg in report["diagnostics"])
    assert {row["direction"] for row in back["wavefront_by_path"]} == {"forward", "backward"}
    assert [row["wavefront_rms_waves"] for row in back["wavefront_by_path"]] == [0, 0]


def test_two_sources_have_independent_arm_fits():
    data = _michelson_data(d1=LAM / 4, back=False, rays=200)
    data["sources"].append({**data["sources"][0], "name": "other", "wavelength_nm": 532})
    out = _report(data)["detectors"]["out"]
    assert out["wavefront_rms_waves"] is None and "wavefront_by_path" not in out
    assert set(out["by_source"]) == {"src", "other"}
    for source in out["by_source"].values():
        assert source["wavefront_rms_waves"] is None
        assert [row["wavefront_rms_waves"] for row in source["wavefront_by_path"]] == [0, 0]


def test_zero_power_return_preserves_forward_measurements():
    data = {"sources": [gaussian(0.5, rays=200, polarization={"linear_deg": 0})],
            "elements": [monitor(25), {"name": "mirror", "type": "mirror", "position": [50, 0, 0],
                                       "yaw_deg": 180, "diameter": 20, "reflectance": 0}]}
    both = _report(data)["detectors"]["back"]
    data["elements"][0]["direction"] = "forward"
    forward = _report(data)["detectors"]["back"]
    assert both["rays"] == 2 * forward["rays"]
    assert both["collimated"] == forward["collimated"] is True
    assert both["wave"]["beam_diameter_mm"] == forward["wave"]["beam_diameter_mm"]
    assert both["polarization"]["field"] == forward["polarization"]["field"]


@pytest.mark.parametrize("length, expected", [(0.1, 0.), (2., 0.5)])
def test_orthogonal_michelson_arms_depolarize_with_delay(length, expected):
    # A quarter-wave plate traversed twice turns the light of one arm by 90 degrees.
    # For equal intensities and the same profile, DOP = |gamma|. Set a Lorentzian
    # coherence length giving half contrast for a 2 mm round-trip delay.
    data = _michelson_data(d1=1, back=False, polarization={"linear_deg": 0}, line_shape="lorentzian",
                           linewidth_mhz=C_MM_MHZ * math.log(2) / (math.pi * length))
    data["elements"].append({"name": "Q", "type": "waveplate", "position": [75, 0, 0], "axis": [1, 0, 0],
                             "diameter": 20, "retardance": "quarter", "fast_axis_deg": 45,
                             "design_wavelength_nm": 633})
    d = _report(data)["detectors"]["out"]
    assert d["wave"]["degree_of_coherence"] == pytest.approx(expected, abs=1e-5)
    assert d["polarization"]["field"]["dop"] == pytest.approx(expected, abs=1e-4)


def test_too_many_paths_skip_field_and_polarization_together(monkeypatch):
    monkeypatch.setattr(wave.beamlets, "MAX_PATHS", 1)
    data = _michelson_data(back=False, polarization={"linear_deg": 0})
    report = _report(data)
    assert any("out" in msg and "2 paths" in msg for msg in report["diagnostics"])
    d = report["detectors"]["out"]
    assert "2 paths" in d["wave"]["skipped"]
    assert "field" not in d["polarization"]
    assert d["power"] == pytest.approx(0.5)
