"""Field targets need one propagation direction. Ray targets may use both."""

import pytest
from physics_bench import gaussian, monitor

from optomech import SceneError, scene_from_dict, trace, wave
from optomech.analysis.measures import measure
from optomech.optimize.solver import optimize_dict
from optomech.scene import WAVE_MEASURES


def _return(measure_name, target=1):
    return dict(sources=[gaussian(.5, rays=200)],
                elements=[monitor(10), dict(name="M", type="mirror", position=[20, 0, 0], axis=[-1, 0, 0],
                                            diameter=30)],
                optimize=dict(variables=[dict(of="M", vary="x", range=1)],
                              targets=[dict(at="back", measure=measure_name, target=target)]))


@pytest.mark.parametrize("name", WAVE_MEASURES)
def test_measure_needs_one_propagation_direction(name):
    hits = trace(scene_from_dict(_return("power"))).detector_hits["back"]
    with pytest.raises(wave.FieldError, match="one propagation direction"):
        measure(hits, name)


@pytest.mark.parametrize(("name", "target"), [("port_power", 0), ("port_power", 1), ("visibility", 1),
                                              ("beam_diameter_mm", 1), ("waist_diameter_mm", 1)])
def test_two_way_monitor_rejected_for_field_targets_including_special_residuals(name, target):
    with pytest.raises(SceneError, match=rf"{name} at 'back'.*both directions.*forward or backward"):
        optimize_dict(_return(name, target))


def test_monitor_allows_geometric_targets_and_ignores_zero_power_returns():
    data = _return("power", 2)
    data["optimize"]["targets"].append(dict(at="back", measure="wavefront_rms_waves", reference="plane"))
    report, _ = optimize_dict(data, max_iterations=0)
    assert report["targets"][0]["value"] == pytest.approx(2.)
    data = _return("beam_diameter_mm", 1.)
    data["elements"][1]["reflectance"] = 0
    report, _ = optimize_dict(data, max_iterations=0)
    assert report["targets"][0]["value"] == pytest.approx(1., abs=.005)


def test_monitor_checks_direction_after_target_source_selection():
    data = _return("beam_diameter_mm", 1.)
    data["elements"].pop()
    data["sources"].append(gaussian(.5, rays=200, name="other", axis=[-1, 0, 0], position=[20, 0, 0]))
    data["optimize"]["variables"][0]["of"] = "src"
    data["optimize"]["targets"][0]["source"] = "src"
    report, _ = optimize_dict(data, max_iterations=0)
    assert report["targets"][0]["value"] == pytest.approx(1., abs=.005)
