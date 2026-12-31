"""Check the two YAML port directions against an independent ray and waist calculation."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import mechanics, scene_from_dict, summarize, trace
from optomech.parts.fiber import mode
from optomech.scene import SceneError

RELAY = Path(__file__).resolve().parents[2] / "examples/fiber_ports.yaml"


def test_seated_apc_launch_pc_reception():
    data = yaml.safe_load(RELAY.with_name("fiber_ports_reverse.yaml").read_text())
    launch = data["sources"][0]
    scene = scene_from_dict(data)
    s = scene.sources[0]
    tilt, alpha = math.radians(4.05), math.radians(8)
    beta = math.asin(1.45 * math.sin(alpha))
    elevation = beta - alpha - tilt
    assert s.position == pytest.approx([launch["position"][0] - .078416*math.cos(tilt), 0,
                                        launch["position"][2] - .078416*math.sin(tilt)], abs=1e-10)
    assert s.frame[2] == pytest.approx([-math.cos(elevation), 0, math.sin(elevation)])
    assert s.waist_diameter == pytest.approx(mode("780HP").mfd_mm(780) * math.sqrt(math.cos(beta)/math.cos(alpha)))
    result = summarize(scene, trace(scene), collisions="primitives")
    assert not result["collisions"]
    wave = result["detectors"]["receive"]["wave"]
    assert wave["guided_power"] == pytest.approx(wave["coupled_power"] * 4*1.45 / 2.45**2, abs=2e-6)
    assert wave["guided_power"] > .89


def test_spectral_port_has_one_stack_and_one_patch_cord():
    data = yaml.safe_load(RELAY.read_text())
    data["sources"][0]["wavelength_nm"] = [780, 850]
    scene = scene_from_dict(data)
    items = mechanics.parts_list(scene)["items"]
    numbers = {i["part_number"]: i["quantity"] for i in items}
    assert "780HP" not in numbers
    assert numbers["P1-780A-FC-1"] == numbers["SM1FC"] == numbers["P3-780A-FC-1"] == 1
    assert len(mechanics.build(scene)["assemblies"]) == 4
    assert sum(s.power for s in scene.sources) == pytest.approx(4*1.45 / 2.45**2)
    field = scene.elements[-1].mode_field
    assert field.diameter_mm(780)[0]/field.diameter_mm(850)[0] == pytest.approx(
        mode("780HP").mfd_mm(780)/mode("780HP").mfd_mm(850))


@pytest.mark.parametrize("side", ["sources", "elements"])
def test_wrong_patch_cord_rejected(side):
    data = yaml.safe_load(RELAY.read_text())
    data[side][-1]["cable"]["part"] = "P3-780A-FC-1" if side == "sources" else "P1-780A-FC-1"
    with pytest.raises(SceneError, match="connector"):
        scene_from_dict(data)
