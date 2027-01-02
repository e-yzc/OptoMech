"""Sampling and absolute fibre throughput in polarization measurements."""

from pathlib import Path

import pytest
import yaml

from optomech import extinction, scene_from_dict
from optomech.scene import set_rays

EXAMPLES = Path(__file__).parents[3] / "examples"


def test_constant_extinction_does_not_certify_an_unresolved_spot():
    # Move only the receiver by five mode radii. Both analyzer settings see
    # essentially the same displaced field, scaled in amplitude by 1000.
    data = yaml.safe_load((EXAMPLES / "jones_circular.yaml").read_text())
    data["elements"][-1]["position"][2] = .0125
    scene = scene_from_dict(data)
    set_rays(scene, 200)
    result = extinction(scene, "input", "analyzer", "pupil", "output", width_mm=10, samples=64, refine=True)
    checks = result["refinement"]
    assert result["fiber_db"] == pytest.approx(60, abs=1e-5)
    assert checks["ratios_stable"]
    assert not checks["powers_stable"] and not checks["efficiencies_stable"]
    assert not result["converged"]
    for label in ("desired", "leakage"):
        assert checks["span_db"][f"{label}.coupled_power"] > 1
        assert any(f"{label}.coupled_power" in note for note in result["diagnostics"])


def test_fc_pc_power_includes_the_receiving_facet_once():
    data = yaml.safe_load((EXAMPLES / "fiber_ports_reverse.yaml").read_text())
    data["sources"][0].update(polarization={"linear_deg": 0}, rays=400)
    data["elements"].extend([
        dict(name="analyzer", type="polarizer", position=[100, 0, 75], axis=[-1, 0, 0],
             diameter=24, transmission_axis_deg=0, extinction_ratio=100),
        dict(name="pupil", type="monitor", position=[85, 0, 75], axis=[-1, 0, 0], diameter=25),
    ])
    scene = scene_from_dict(data)
    result = extinction(scene, "send", "analyzer", "pupil", "receive", width_mm=26, samples=64)
    transmission = 4 * 1.45 / 2.45**2
    for label in ("desired", "leakage"):
        reading = result[label]
        assert reading["facet_transmission"] == pytest.approx(transmission)
        for prefix in ("", "reciprocal_"):
            power = reading[prefix + "coupled_power"]
            assert power > 0
            assert reading[prefix + "guided_power"] == pytest.approx(power * transmission, rel=1e-12)
