"""A wavefront target over several beams (sources, or paths of one source) takes each beam's own fit, as the detector
report does: a constant delay between independent beams is no aberration."""

import math

import numpy as np
import pytest
from physics_bench import _michelson_data, det, gaussian

from optomech import scene_from_dict, summarize, trace, wave
from optomech.analysis import report as analysis
from optomech.optimize.residuals import _residual, measure, target_hits
from optomech.optimize.solver import optimize_dict

WAVEFRONT = {"at": "det", "measure": "wavefront_rms_waves", "reference": "plane", "target": 0, "tolerance": 0.01}


def _two_source_data(**target):
    # Two collimated 500 nm beams along +x, one launched 1 mm behind the other: 1 mm, 2000 waves, of path between
    # them on the detector, and no aberration in either.
    src = {"type": "collimated", "axis": [1, 0, 0], "diameter": 2, "wavelength_nm": 500, "rays": 50}
    data = {"sources": [{**src, "name": "a", "position": [0, 0, 0]},
                        {**src, "name": "b", "position": [-1, 0, 0]}],
            "elements": [det(100)],
            "optimize": {"variables": [{"of": "det", "vary": "y", "range": 1}], "targets": [{**WAVEFRONT, **target}]}}
    return data


def _two_sources(**target):
    scene = scene_from_dict(_two_source_data(**target))
    return scene, trace(scene)


def test_a_delay_between_two_sources_is_no_wavefront_error():
    scene, res = _two_sources()
    (t,) = scene.optimize.targets
    h = target_hits(scene, res, t)
    assert float(analysis.measure(h, "wavefront_rms_waves", "plane")[0]) == pytest.approx(1000, rel=1e-6)  # pooled
    assert float(measure(h, t.measure, t.reference)[0]) == pytest.approx(0, abs=1e-6)
    assert float(np.abs(_residual(t, h)).max()) == pytest.approx(0, abs=1e-4)
    by_source = summarize(scene, res)["detectors"]["det"]["by_source"]
    assert [s["wavefront_rms_waves"] for s in by_source.values()] == pytest.approx([0, 0], abs=1e-6)


def test_one_beam_is_measured_as_the_report_has_it():
    # A single source on the detector: the target's measure is analysis.measure's, digit for digit.
    scene, res = _two_sources(**{"source": "b"})
    (t,) = scene.optimize.targets
    h = target_hits(scene, res, t)
    assert measure(h, t.measure, t.reference).tolist() == analysis.measure(h, t.measure, t.reference).tolist()


def test_an_interferometer_port_takes_each_arm_on_its_own():
    # A Michelson whose arms differ by 0.3 mm (0.6 mm of path, 948 waves at 633 nm): the port's two paths are fitted
    # one by one, as the report's wavefront_by_path; the fringe is port_power's and visibility's to measure.
    data = _michelson_data(d1=0.3, rays=200, back=False)
    data["optimize"] = {"variables": [{"of": "M1", "vary": "x", "range": 1}],
                        "targets": [{**WAVEFRONT, "at": "out", "tolerance": 0.1}]}
    scene = scene_from_dict(data)
    res = trace(scene)
    (t,) = scene.optimize.targets
    h = target_hits(scene, res, t)
    assert float(analysis.measure(h, "wavefront_rms_waves", "plane")[0]) > 100  # pooled: the arms' delay
    rows = summarize(scene, res)["detectors"]["out"]["wavefront_by_path"]
    assert len(rows) == 2
    mean_square = sum(r["power"] * r["wavefront_rms_waves"] ** 2 for r in rows) / sum(r["power"] for r in rows)
    assert float(measure(h, t.measure, t.reference)[0]) == pytest.approx(np.sqrt(mean_square), abs=1e-5)
    assert float((_residual(t, h) ** 2).sum()) == pytest.approx(mean_square / t.tolerance**2, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("polarized", [False, True])
def test_partial_monitors_do_not_fit_away_a_half_wave_step(polarized):
    # The inner rays start half a wavelength ahead of the outer pair. Removing the mean
    # leaves +/- 1/4 wave, with zero tilt by symmetry. Only the inner pair crosses M.
    src = {"name": "s", "type": "rays", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 633,
           "launch": [{"offset": [x, 0, 0.0003165 if abs(x) == 1 else 0], "direction": [0, 0, 1]}
                      for x in (-2, -1, 1, 2)]}
    if polarized:
        src["polarization"] = "unpolarized"
    monitor = dict(det(20), type="monitor", name="M", diameter=3)
    for elements in ([det(100)], [monitor, det(100)]):
        scene = scene_from_dict({"sources": [src], "elements": elements,
                                 "optimize": {"variables": [{"of": "det", "vary": "y", "range": 1}],
                                              "targets": [WAVEFRONT]}})
        result = trace(scene, wave=False, record_segments=False)
        t, = scene.optimize.targets
        h = target_hits(scene, result, t)
        assert measure(h, t.measure, t.reference)[0] == pytest.approx(0.25)
        assert np.linalg.norm(_residual(t, h)) == pytest.approx(25)
        report = summarize(scene, result, collisions="primitives")["detectors"]["det"]
        assert report["wavefront_rms_waves"] == pytest.approx(0.25)
        assert "wavefront_by_path" not in report


@pytest.mark.parametrize("field", [False, True])
def test_half_monitor_before_a_michelson_preserves_both_arms(field):
    data = _michelson_data(d1=0.3, rays=200, back=False)
    data["elements"].append(dict(det(20), type="monitor", name="M", diameter=0.5))
    scene = scene_from_dict(data)
    res = trace(scene, wave=field)
    h = res.detector_hits["out"]
    assert len(np.unique(h["path"])) >= 4
    arms = summarize(scene, res, collisions="primitives")["detectors"]["out"]["wavefront_by_path"]
    assert len(arms) == 2
    assert abs(arms[0]["mean_opl_mm"] - arms[1]["mean_opl_mm"]) == pytest.approx(0.6, abs=1e-4)


@pytest.mark.parametrize("monitor", [False, True])
def test_a_whole_wave_step_has_the_same_wavefront_with_or_without_a_field_target(monitor):
    plate = {"name": "P", "type": "phase_plate", "position": [20, 0, 0], "axis": [1, 0, 0], "reflects": False,
             "aperture": {"polygon": [[0, -20], [20, -20], [20, 20], [0, 20]]}, "dispersion": "refractive",
             "design_wavelength_nm": 500, "phase": {"polynomial": [[0, 0, 2 * math.pi]]}}
    data = {"sources": [gaussian(1, rays=200, wavelength_nm=500)], "elements": [plate, det(100)],
            "optimize": {"variables": [{"of": "det", "vary": "y", "range": 1}], "targets": [WAVEFRONT]}}
    if monitor:
        data["elements"].append(dict(det(30), type="monitor", name="M", diameter=1))
    # One field, yet two geometrical paths. Pooling their raw OPL introduces 0.304 waves RMS.
    hits = trace(scene_from_dict(data)).detector_hits["det"]
    assert wave.path_count(wave.groups(hits)[0]) == 1
    paths = analysis.detector_report(hits)["wavefront_by_path"]
    assert len(paths) == 2
    assert abs(paths[0]["mean_opl_mm"] - paths[1]["mean_opl_mm"]) == pytest.approx(0.0005)
    assert [p["wavefront_rms_waves"] for p in paths] == [0, 0]
    for with_field in (False, True):
        if with_field:
            data["optimize"]["targets"].append({"at": "det", "measure": "port_power", "target": 1, "tolerance": 0.01})
        result, _ = optimize_dict(data, max_iterations=0, summarize=False)
        assert result["targets"][0]["value"] == pytest.approx(0, abs=1e-7)
        assert all(t["met"] for t in result["targets"])


def test_optimization_png_shows_the_same_grouped_wavefront_as_the_target(monkeypatch, tmp_path):
    import yaml

    from optomech.optimize.solver import optimize
    from optomech.view.shared import render

    titles = []

    def inspect(plt, fig, path):
        titles.extend(ax.get_title() for ax in fig.axes[:2])
        plt.close(fig)
        return path

    monkeypatch.setattr(render, "_save_figure", inspect)
    result, _ = optimize(yaml.safe_dump(_two_source_data()), max_iterations=0, png=str(tmp_path / "wavefront.png"))
    assert result["targets"][0]["value"] == 0
    assert len(titles) == 2
    for title in titles:
        assert "Geometric RMS radius" in title
        assert "Power-weighted wavefront (plane) 0 waves RMS" in title
