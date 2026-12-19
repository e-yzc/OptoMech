"""A coupling target judges every wave source from the start: a source whose light reaches the fibre only after a
move counts in the search's objective as in the report."""

import math

import pytest
from physics_bench import _michelson_data, fibre_pair, gaussian, solve

from optomech.optimize.solver import optimize_dict
from optomech.scene import SceneError
from optomech.wave import beamlets


def test_a_source_that_comes_onto_the_fibre_counts_in_the_objective():
    # A 4f relay images two equal Gaussians (waist 0.1 mm, the mode's radius) 0.4 mm apart onto a 0.9 mm face. The
    # face starts 0.35 mm off the first one's image (coupling 5e-6), with the second's light all outside it; moved to
    # the first, it takes the second's light too, which couples next to nothing (4 mode radii off), so the
    # coupling cannot pass about 1/2. The search's merit is sqrt(ln c / ln(1 - tolerance)) of the coupling it sees:
    # that coupling is the one reported.
    w = 0.1
    elements = fibre_pair(dy=-0.35, mfd=2 * w)
    elements[-1]["diameter"] = 0.9
    a = gaussian(w, wavelength_nm=780, rays=300)
    b = {**gaussian(w, wavelength_nm=780, rays=300), "name": "b", "position": [0, -0.4, 0]}
    result, _ = solve(elements, [{"of": "fibre", "vary": "y", "range": 1.0}],
                      [{"at": "fibre", "measure": "coupling", "target": 1}], sources=[a, b])
    t = result["targets"][0]
    assert t["start"] < 1e-4
    assert 0.3 < t["value"] < 0.7
    seen = math.exp(-result["merit"]["end"] ** 2 * -math.log(1 - t["tolerance"]))
    assert seen == pytest.approx(t["value"], abs=1e-6)


@pytest.mark.parametrize("measure, target", [("port_power", 0), ("visibility", 1), ("coupling", 1), ("coupling", 0.5)])
def test_optimizer_reports_the_target_exceeding_the_field_budget(monkeypatch, measure, target):
    data = _michelson_data(back=False)
    data["coupling"] = {"model": "field"}
    data["elements"][-1]["mode_field_diameter"] = 1.0
    data["optimize"] = {"variables": [{"of": "M1", "vary": "x", "range": 3e-4}],
                        "targets": [{"at": "out", "measure": measure, "target": target, "tolerance": 1e-3}]}
    monkeypatch.setattr(beamlets, "MAX_PATHS", 1)
    with pytest.raises(SceneError, match=rf"{measure} at 'out'.*2 paths"):
        optimize_dict(data, prealign=True)


@pytest.mark.parametrize("tilt", [-0.003, 0.0, 0.003])
def test_visibility_sensitivity_is_the_physical_slope(tilt):
    from optomech import scene_from_dict, trace, wave

    data = _michelson_data(back=False, tilt_deg=tilt)
    data["optimize"] = {"variables": [{"of": "M1", "vary": "yaw_deg", "range": 0.2}],
                        "targets": [{"at": "out", "measure": "visibility", "target": 1, "tolerance": 0.1}]}
    result, _ = optimize_dict(data, max_iterations=0, summarize=False)
    row = result["sensitivity"]["variables"][0]

    def visibility(deg):
        scene = scene_from_dict(_michelson_data(back=False, tilt_deg=deg))
        return wave.visibility(trace(scene).detector_hits["out"])[0]

    slope = (visibility(tilt + 1e-6) - visibility(tilt - 1e-6)) / 2e-6
    assert row["slopes_per_unit"]["visibility at 'out'"] == pytest.approx(slope, rel=1e-4, abs=1e-5)
    # The tolerance window is still in the optimizer's residual coordinates.
    for delta in row["holds_targets"]:
        assert visibility(tilt + delta) == pytest.approx(0.9, abs=1e-4)


def test_partial_monitor_preserves_the_chief_beams_of_both_michelson_arms():
    import numpy as np
    from physics_bench import det

    from optomech import scene_from_dict, trace

    data = _michelson_data(d1=0.3, rays=200, back=False)
    data["elements"][-1]["mode_field_diameter"] = 1.0
    data["optimize"] = {"variables": [{"of": "M1", "vary": "x", "range": 1}],
                        "targets": [{"at": "out", "measure": "coupling", "target": 1, "tolerance": 0.01}]}
    plain, _ = optimize_dict(data, max_iterations=0, summarize=False)
    data["elements"].append(dict(det(20), type="monitor", name="M", diameter=0.5))
    # Every arm and polarization copy keeps all 200 samples. Pooling bypass rays in
    # one arm used to look like 639 waves of aberration, giving just 8.5% coupling.
    h = trace(scene_from_dict(data), wave=False).detector_hits["out"]
    assert np.unique(h["chief_group"], return_counts=True)[1].tolist() == [200] * 4
    monitored, _ = optimize_dict(data, max_iterations=0, summarize=False)
    target = monitored["targets"][0]
    assert target["met"] and target["value"] > 0.99
    assert target["value"] == pytest.approx(plain["targets"][0]["value"], abs=1e-8)
