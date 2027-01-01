"""Closed-form checks of bench support paths and moving optical seats."""

import math
from pathlib import Path

import pytest
import yaml

from optomech import ToleranceStudy, prepare_tolerance
from optomech.tolerancing import thermal, tolerance_report

ASSEMBLY = Path("examples/thermal/assembly.yaml")
SPACER = Path("examples/thermal/spacer.yaml")


def read_case(data, tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(data))
    return thermal(path)["thermal_cases"][-1]


def segments(case, name):
    return {m["role"]: m for m in case["models"] if m["of"] == name}


def offsets(case):
    return {m["of"]: m["translation_mm"] for m in case["assembly_paths"]}


def test_bolt_post_shoulder_and_sensor(tmp_path):
    room, cold = thermal(ASSEMBLY)["thermal_cases"]
    assert offsets(room) == {"lens": [0, 0, 0], "camera": [0, 0, 0]}
    lens, camera = segments(cold, "lens"), segments(cold, "camera")
    assert lens["table"]["vector_mm"] == [100, -25, 0]
    assert camera["base"]["vector_mm"] == pytest.approx([-3.04, 25, 10])
    assert camera["post_holder"]["vector_mm"] == [0, 0, 30]
    # The contact at the holder top leaves only part of the 30 mm post free.
    assert lens["post"]["vector_mm"] == [0, 0, 19]
    assert camera["post"]["vector_mm"] == pytest.approx([0, 0, 11.38])
    assert lens["shoulder"]["vector_mm"] == pytest.approx([-3.175, 0, 16])
    assert camera["detector_seat"]["vector_mm"] == pytest.approx([3.04, 0, 23.62])
    a, s = lens["table"]["scale"], lens["post"]["scale"]
    g = 1 - 40 * 7.1e-6

    def contact(glass, mount):
        r = 25.75 * glass
        return r - math.sqrt(r*r - (5.715 * mount)**2) - 2.59 * glass / 2

    # The shoulder touches the convex face on an annulus, away from the vertex.
    x = (100 + contact(1, 1)) * (a-1) + contact(1, 1) - contact(g, a)
    assert offsets(cold)["lens"] == pytest.approx([x, 0, 56*(a-1) + 19*(s-1)], abs=1e-11)
    assert offsets(cold)["camera"] == pytest.approx([150*(a-1), 0, 63.62*(a-1) + 11.38*(s-1)], abs=1e-11)

    # Independent placement through the original directed-support API.
    data = yaml.safe_load(ASSEMBLY.read_text())
    cfg = data["thermal"]
    cfg.pop("assembly")
    cfg["materials"] = {"test": {"source": "unit displacement", "range_k": [250, 300], "cte_ppm_per_k": 100}}
    cfg["supports"] = [{"of": name, "material": "test", "vector_mm": [v / -.004 for v in shift]}
                       for name, shift in offsets(cold).items()]
    expected = read_case(data, tmp_path)
    for m, ref in zip(cold["measurements"], expected["measurements"], strict=True):
        assert m["value"] == pytest.approx(ref["value"], abs=1e-10)


def test_spacer_chain_and_common_expansion(tmp_path):
    cold = thermal(SPACER)["thermal_cases"][1]
    camera = segments(cold, "camera")
    length = 50 - 2.59 / 2 - 3.04
    spacer = camera["spacer"]
    assert spacer["vector_mm"] == pytest.approx([length, 0, 0])
    change = -40 * 7.1e-6 * 2.59/2 + (spacer["scale"]-1)*length + (camera["detector_seat"]["scale"]-1)*3.04
    assert offsets(cold)["camera"][0] - offsets(cold)["lens"][0] == pytest.approx(change, abs=1e-11)
    assert offsets(cold)["camera"][2] == offsets(cold)["lens"][2]

    data = yaml.safe_load(SPACER.read_text())
    data["elements"].append(dict(name="middle", part="LA1213-A", position=[125, 0, 75], axis=[1, 0, 0]))
    cfg = data["thermal"]
    cfg["materials"] = {"equal": dict(source="test", range_k=[250, 300], cte_ppm_per_k=10, dn_dt_per_k=0)}
    cfg["optics"] = {"lens": "equal", "middle": "equal"}
    graph = cfg["assembly"]
    graph["datum_mm"] = [20, -10, 0]
    graph["materials"] = dict.fromkeys(graph["materials"], "equal")
    graph["spacers"] = [{"from": "middle", "to": "camera", "material": "equal"},
                        {"from": "lens", "to": "middle", "material": "equal"}]
    first = read_case(data, tmp_path)
    for name, x in [("lens", 100), ("middle", 125), ("camera", 150)]:
        assert offsets(first)[name] == pytest.approx([-.0004*(x-20), -.004, -.03], abs=1e-11)
    graph["spacers"].reverse()
    assert read_case(data, tmp_path) == first


def test_as_built_seat_and_spacer_track_thickness(tmp_path):
    data = yaml.safe_load(SPACER.read_text())
    data["thermal"]["cases"] = data["thermal"]["cases"][:1]
    data["tolerancing"]["errors"] = [dict(of="lens", vary="thickness", half_width_mm=.05)]
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    # A fixed front face moves the midpoint by half the thickness error
    # and the rear-mounted detector by the full error.
    data["thermal"].pop("assembly")
    for trial in result["trials"]:
        delta = trial["offsets"][0]
        data["tolerancing"]["errors"] = [
            dict(of="lens", vary="thickness", half_width_mm=.05),
            dict(of="lens", vary="x", bias=delta/2, half_width_mm=.01),
            dict(of="camera", vary="x", bias=delta, half_width_mm=.01),
        ]
        other = ToleranceStudy(yaml.safe_dump(data)).sensitivity()["trials"][int(delta > 0)]
        for v, w in zip(trial["result"]["measurements"], other["result"]["measurements"], strict=True):
            assert v["value"] == pytest.approx(w["value"], abs=1e-10)


def test_assembly_replay_and_report():
    study = prepare_tolerance(ASSEMBLY)
    result = study.monte_carlo(40, seed=3, compensate=True, details=True)
    assert study.replay(13, seed=3, compensate=True) == result["trials"][13]
    assert result["passed"] == sum(t["result"]["passed"] for t in result["trials"])
    for fmt in ("html", "csv"):
        assert "detector_seat" in tolerance_report(result, fmt)


@pytest.mark.parametrize(("old", "new", "message"), [
    ("TR30/M: stainless_304", "", "missing material"),
    ("LMR05/M", "LMR1/M", "wrong mount diameter"),
    ("datum_mm: [0, 0, 0]", "datum_mm: [0, 0, 1]", "table top"),
    ("to: camera", "to: lens", "multiple locating"),
    ("from: lens", "from: camera", "cyclic or unanchored"),
    ("from: lens", "from: absent", "unknown spacer"),
    ("150, 0, 75", "150, 1, 75", "coaxial"),
    ("material: titanium_grade_5", "material: unobtainium", "no expansion model"),
])
def test_reject_ambiguous_or_incomplete_paths(old, new, message):
    with pytest.raises(ValueError, match=message):
        ToleranceStudy(SPACER.read_text().replace(old, new))



def test_roll_leaves_thermal_seat_fixed():
    data = yaml.safe_load(ASSEMBLY.read_text())
    data["tolerancing"]["errors"] = [dict(of="lens", vary="roll_deg", half_width_deg=90)]
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    for trial in result["trials"]:
        for v, w in zip(trial["result"]["measurements"], result["nominal"]["measurements"], strict=True):
            assert v["value"] == pytest.approx(w["value"], abs=1e-10)


def test_spacer_positive_gap_with_intersecting_rims():
    data = yaml.safe_load(SPACER.read_text())
    data["elements"].append(dict(name="middle", part="LC1054-A", position=[102.895, 0, 75], axis=[1, 0, 0]))
    data["thermal"]["assembly"]["spacers"] = [
        {"from": "lens", "to": "middle", "material": "fixed"},
        {"from": "middle", "to": "camera", "material": "fixed"},
    ]
    with pytest.raises(ValueError, match="invalid nominal"):
        ToleranceStudy(yaml.safe_dump(data))

    data["elements"][-1]["position"][0] = 104.495  # 1.70 mm vertex gap, 1.677 mm rim sag
    data["tolerancing"] = dict(errors=[dict(of="middle", vary="local_z", half_width_mm=.5)],
                               requirements=[dict(at="camera", measure="throughput", min=.1)])
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    for trial in result["trials"]:
        assert trial["result"].get("invalid_geometry", False) == (trial["offsets"][0] < 0)

    data["thermal"]["materials"] = {"high": dict(source="test", range_k=[240, 300], cte_ppm_per_k=2000)}
    data["thermal"]["assembly"]["spacers"][0]["material"] = "high"
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    assert "assembly_error" not in result["thermal_cases"][0]
    assert "spacer surfaces intersect" in result["thermal_cases"][1]["assembly_error"]
    for fmt in ("html", "csv"):
        assert "spacer surfaces intersect" in tolerance_report(result, fmt)


def test_rear_contact_exceeds_mount_capacity():
    data = yaml.safe_load(SPACER.read_text())
    data["elements"][0]["part"] = "LC1054-A"
    data["tolerancing"] = dict(errors=[dict(of="lens", vary="thickness", half_width_mm=.5)],
                               requirements=[dict(at="camera", measure="throughput", min=.1)])
    result = ToleranceStudy(yaml.safe_dump(data)).sensitivity()
    assert result["factory_invalid_geometry"] == 1
    for trial in result["trials"]:
        assert trial["result"].get("invalid_geometry", False) == (trial["offsets"][0] > 0)


def test_cold_bore_clips_marginal_ray(tmp_path):
    data = yaml.safe_load(SPACER.read_text())
    data["sources"] = [dict(name="beam", type="rays", axis=[1, 0, 0], wavelength_nm=633,
                            position=[0, 5.497, 75], launch=[dict(direction=[0, 0, 1])])]
    data["tolerancing"] = dict(requirements=[dict(at="camera", measure="throughput", min=.1)])
    path = tmp_path / "bore.yaml"
    path.write_text(yaml.safe_dump(data))
    room, cold = thermal(path)["thermal_cases"]
    assert 5.5 * segments(cold, "lens")["shoulder"]["scale"] < 5.497 < 5.5
    assert room["measurements"][0]["value"] > .9
    assert cold["measurements"][0]["value"] == 0
