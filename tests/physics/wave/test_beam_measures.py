"""The beam-size measures a target may ask of the traced field (scene.BEAM_MEASURES) against the Gaussian closed form:
w(z) = w0 sqrt(1 + (z / zR)^2), zR = pi w0^2 / lambda, and the optimizer setting a beam's size with a lens."""

import math

import numpy as np
import pytest
from physics_bench import LAM, det, gaussian, solve

from optomech import SceneError, scene_from_dict, trace, wave
from optomech.analysis import report as analysis
from optomech.optimize.residuals import target_error
from optomech.scene import _build_target


def _measure(elements, sources, name, at="det", source=None):
    scene = scene_from_dict({"sources": sources, "elements": elements})
    res = trace(scene, record_segments=False)
    spec = {"at": at, "measure": name, "target": 1.0, **({"source": source} if source else {})}
    t = _build_target(spec, scene.sources, scene.elements, 0)
    return target_error(scene, res, t)[0], res.detector_hits[at], analysis.fields(res)


@pytest.mark.parametrize("z, waist_position", [(1000, 0), (3000, 500)])
def test_beam_and_waist_diameters_are_the_closed_form(z, waist_position):
    w0 = 0.5
    zr = math.pi * w0**2 / LAM
    want = 2 * w0 * math.sqrt(1 + ((z - waist_position) / zr) ** 2)
    src = [gaussian(w0, waist_position)]
    for name, value in (("beam_diameter_mm", want), ("beam_diameter_min_mm", want), ("waist_diameter_mm", 2 * w0)):
        got, _, _ = _measure([det(z, diameter=50)], src, name)
        assert got[0] == pytest.approx(value, rel=3e-4), name


def test_the_larger_and_the_smaller_diameter_of_an_elliptical_beam():
    # A plano-convex cylinder lens focuses one axis only: far past its focus the beam is wider across the curved axis
    # than along the flat one, which spreads as free space does, w0 sqrt(1 + (z / zR)^2).
    w0 = 1.0
    lens = {"name": "C", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "r1": 51.68, "r2": math.inf,
            "thickness": 4, "diameter": 25.4, "material": "N-BK7", "cylinder_deg": 0}
    big, hits, fields = _measure([lens, det(450, diameter=50)], [gaussian(w0)], "beam_diameter_mm")
    small, _, _ = _measure([lens, det(450, diameter=50)], [gaussian(w0)], "beam_diameter_min_mm")
    both = analysis.wave_report(hits, fields)["beam_diameter_mm"]
    assert big[0] == pytest.approx(max(both), rel=1e-6) and small[0] == pytest.approx(min(both), rel=1e-6)
    zr = math.pi * w0**2 / LAM
    assert small[0] == pytest.approx(2 * w0 * math.sqrt(1 + (450 / zr) ** 2), rel=3e-4) and big[0] > 2.5 * small[0]


def test_two_beams_on_one_detector_need_a_source():
    a, b = gaussian(0.5, name="a"), gaussian(0.3, name="b", position=[0, 1, 0])
    scene = scene_from_dict({"sources": [a, b], "elements": [det(500, diameter=50)]})
    res = trace(scene, record_segments=False)
    with pytest.raises(wave.FieldError, match="give the target a 'source'"):
        analysis.measure(res.detector_hits["det"], "beam_diameter_mm", None, analysis.fields(res))
    got, _, _ = _measure([det(500, diameter=50)], [a, b], "waist_diameter_mm", source="b")
    assert got[0] == pytest.approx(0.6, rel=3e-4)


def test_a_beam_measure_needs_a_gaussian_source_and_a_target():
    ray = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 1,
           "wavelength_nm": 633, "rays": 50}
    scene = scene_from_dict({"sources": [ray], "elements": [det(100)]})
    with pytest.raises(SceneError, match="'gaussian' source"):
        _build_target({"at": "det", "measure": "beam_diameter_mm", "target": 1}, scene.sources, scene.elements, 0)
    scene = scene_from_dict({"sources": [gaussian(0.5)], "elements": [det(100)]})
    with pytest.raises(SceneError, match="needs a 'target'"):
        _build_target({"at": "det", "measure": "waist_diameter_mm"}, scene.sources, scene.elements, 0)


def _diameter(w, f, lens_x, det_x):
    """2 w(z) at det_x of a Gaussian beam with its waist w at the source (x = 0), through a thin lens f at lens_x."""
    q = complex(lens_x, math.pi * w * w / LAM)
    q = q / (1 - q / f) + (det_x - lens_x)
    return 2 * math.sqrt(-LAM / (math.pi * (1 / q).imag))


def test_the_optimizer_sets_a_beam_diameter_by_moving_a_lens():
    w, f, det_x, want = 1.0, 100.0, 250.0, 1.2
    lens = {"name": "L", "type": "ideal_lens", "position": [100, 0, 0], "axis": [1, 0, 0], "focal_length": f,
            "diameter": 25}
    result, solved = solve([lens, det(det_x, diameter=20)], [{"of": "L", "vary": "x", "range": 20}],
                           [{"at": "det", "measure": "beam_diameter_mm", "target": want, "tolerance": 1e-3}],
                           source=gaussian(w, rays=400))
    assert result["all_targets_met"], result["targets"]
    x = solved["elements"][0]["position"][0]
    # the closed form's lens position for that diameter (the beam narrows past the focus side: one root in range)
    xs = np.linspace(80.0, 120.0, 40001)
    d = np.array([_diameter(w, f, xi, det_x) for xi in xs])
    best = float(xs[np.argmin(np.abs(d - want))])
    assert x == pytest.approx(best, abs=0.05)
    assert _diameter(w, f, x, det_x) == pytest.approx(want, abs=2e-3)


def _size_problem(sources, **target):
    return {"sources": sources, "elements": [det(100, diameter=20)],
            "optimize": {"variables": [{"of": "det", "vary": "x", "range": 1}],
                         "targets": [{"at": "det", "measure": "beam_diameter_mm", "target": 1, **target}]}}


def test_invalid_beam_target_is_a_scene_error_in_python_cli_and_mcp(tmp_path, capsys):
    import json

    import yaml
    from physics_bench import call

    from optomech import cli
    from optomech.optimize.solver import optimize_dict

    a, b = gaussian(0.5, rays=200), gaussian(0.3, rays=200, name="b")
    data = _size_problem([a, b])
    with pytest.raises(SceneError, match="beam_diameter_mm at 'det'.*'source'") as exc:
        optimize_dict(data, max_iterations=0)
    path, out = tmp_path / "scene.yaml", tmp_path / "solved.yaml"
    path.write_text(yaml.safe_dump(data))
    assert cli.main(["optimize", str(path), "-o", str(out)]) == 2
    assert str(exc.value) in json.loads(capsys.readouterr().out)["error"]
    with capsys.disabled():
        result = call("optimize_scene", {"scene_path": str(path), "output_path": str(out)})
    assert result.is_error and str(exc.value) in result.content[0].text
    assert not out.exists()


def test_check_beam_sources_by_type_and_by_contribution_to_the_detector():
    from optomech.optimize.solver import optimize_dict

    flat = {"name": "flat", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 1,
            "wavelength_nm": 633, "rays": 200, "diffraction": True}
    beam = gaussian(0.5, rays=200)
    for data in (_size_problem([flat]), _size_problem([flat, beam], source="flat")):
        with pytest.raises(SceneError, match="beam_diameter_mm at 'det'.*'gaussian' source"):
            scene_from_dict(data)
    # A non-wave source is still light on this detector. If it misses, no selection is needed.
    flat["diffraction"] = False
    with pytest.raises(SceneError, match="beam_diameter_mm at 'det'.*'source'"):
        optimize_dict(_size_problem([flat, beam]), max_iterations=0)
    chosen, _ = optimize_dict(_size_problem([flat, beam], source="src"), max_iterations=0, summarize=False)
    flat["position"][1] = 100
    only, _ = optimize_dict(_size_problem([flat, beam]), max_iterations=0, summarize=False)
    assert chosen["targets"][0]["value"] == pytest.approx(only["targets"][0]["value"])


def test_a_failed_beam_measurement_identifies_the_optimization_target(monkeypatch):
    from optomech.analysis import measures
    from optomech.optimize.solver import optimize_dict

    def fail(*args):
        raise wave.FieldError("no measurable field")

    monkeypatch.setattr(measures, "measured_beam", fail)
    with pytest.raises(SceneError, match="beam_diameter_mm at 'det'.*no measurable field"):
        optimize_dict(_size_problem([gaussian(0.5, rays=200)]), max_iterations=0, summarize=False)
