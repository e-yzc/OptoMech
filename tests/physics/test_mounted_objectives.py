"""Trace in the optical frame and verify the mechanical frame stays tied to the specimen."""
import json
from pathlib import Path

import pytest
import yaml

from optomech import geometric_trace, scene_from_dict, summarize, trace
from optomech.mechanics import cad
from optomech.mechanics.selection import suggest_mounts
from optomech.parts import catalog, vendor
from optomech.scene import SceneError

EXAMPLE = Path(__file__).parents[2] / "examples/mounted_objective.yaml"
RMS = ["RMS4X", "RMS10X", "RMS20X", "RMS40X"]
W26 = ["MY5X-822", "MY10X-823", "MY20X-824", "MY50X-825B", "46-402", "46-403", "46-404", "46-405"]
PAIRS = [(pn, a) for pn in RMS for a in ["SM1A3", "19-398"]] + [(pn, "SM1A27") for pn in W26]


def bench(pn, adapter):
    data = yaml.safe_load(EXAMPLE.read_text())
    optic, sample = data["elements"]
    optic["part"] = pn
    optic["mount"]["objective_adapter"] = adapter
    sample["position"][0] = 175 + catalog.load_part(pn)["optical"]["focal_length"]
    data["sources"][0].update(diameter=2, wavelength_nm=633, position=[35, 50, 75])
    return data


@pytest.mark.parametrize("pn,adapter", PAIRS)
def test_installed_datums(pn, adapter, tmp_path):
    data = bench(pn, adapter)
    path = tmp_path / "bench.yaml"
    path.write_text(json.dumps(data))
    scene = scene_from_dict(data)
    r = catalog.load_part(pn)
    o, m = r["optical"], r["mechanical"]
    focus = data["elements"][1]["position"][0]
    shoulder = focus - (45.06 if pn in RMS else 95)
    offset = {"SM1A3": 1.016, "19-398": 13.080, "SM1A27": 11.049}[adapter]
    for report in [summarize(scene, trace(scene), collisions="primitives"), geometric_trace(path)]:
        assert report["detectors"]["sample"]["rays"] == 100
        assert report["detectors"]["sample"]["rms_radius_mm"] < 1e-8
        obj = report["objectives"]["objective"]
        assert obj["focus_mm"] == pytest.approx([focus, 50, 75])
        assert obj["shoulder_mm"] == pytest.approx([shoulder, 50, 75])
        assert obj["nose_mm"][0] == pytest.approx(shoulder + m["shoulder_to_nose"])
        assert obj["working_distance_mm"] == o["working_distance"]
        assert obj["nose_to_focus_mm"] == pytest.approx(focus - obj["nose_mm"][0])
        assert obj["adapter_seat_mm"][0] == pytest.approx(shoulder - offset + (-4.064 if adapter == "SM1A3" else 5.08))


def test_objective_selection():
    data = bench("46-402", "SM1A27")
    del data["elements"][0]["mount"]
    plan = suggest_mounts(scene_from_dict(data))
    mount = plan["items"][0]["mount"]
    assert mount["objective_adapter"] == "SM1A27" and mount["optic_mount"] in {"LMR1/M", "13-787", "13-788"}


def test_incompatible_thread():
    with pytest.raises(SceneError, match="objective thread"):
        scene_from_dict(bench("46-405", "SM1A3"))


@pytest.mark.parametrize("pn,adapter", PAIRS)
def test_cad_placement(pn, adapter):
    pytest.importorskip("build123d")
    data = bench(pn, adapter)
    scene = scene_from_dict(data)
    r = catalog.load_part(pn)
    m = r["mechanical"]
    shoulder = data["elements"][1]["position"][0] - r["optical"]["parfocal_length"]
    for use_vendor in (False, True):
        if use_vendor and not vendor.has_body(vendor.barrel_record(r)):
            continue
        parts = {i.role: i for i in cad._items(scene, table_holes=False, use_vendor=use_vendor)}
        barrel = parts["optic"].make().bounding_box()
        sleeve = parts["objective_adapter"].make().bounding_box()
        assert barrel.min.X == pytest.approx(shoulder - m["thread_length"], abs=.001)
        assert barrel.max.X == pytest.approx(shoulder + m["shoulder_to_nose"], abs=.001)
        assert sleeve.max.X == pytest.approx(shoulder, abs=.001)


@pytest.mark.parametrize("carrier,post", [("13-787", "TR30/M"), ("13-788", "58-960")])
@pytest.mark.parametrize("pn,adapter", PAIRS)
def test_edmund_carrier(pn, adapter, carrier, post, tmp_path):
    data = bench(pn, adapter)
    data["elements"][0]["mount"].update(optic_mount=carrier, post=post)
    path = tmp_path / "edmund.yaml"
    path.write_text(json.dumps(data))
    scene = scene_from_dict(data)
    for report in [summarize(scene, trace(scene), collisions="primitives"), geometric_trace(path)]:
        obj = report["objectives"]["objective"]
        assert obj["shoulder_mm"][0] - obj["adapter_seat_mm"][0] == pytest.approx(
            {"SM1A3": 5.08, "19-398": 8, "SM1A27": 5.969}[adapter])
        assert report["detectors"]["sample"]["rays"] == 100
