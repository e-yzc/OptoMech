"""Catalog metadata: prices (generated parts only), the band a coating works in, and what they add to a report."""

import json
from pathlib import Path

import pytest

from optomech import mechanics, scene_from_dict, summarize, trace
from optomech.analysis.report import wavelength_mismatches
from optomech.parts import catalog
from optomech.scene import load_scene

EXAMPLES = Path(__file__).parents[2] / "examples"


def test_generated_parts_have_a_price_and_vendor_records_none():
    priced = {r["vendor"] for r in catalog.list_parts() if catalog.price_usd(r["part_number"]) is not None}
    unpriced = {r["vendor"] for r in catalog.list_parts() if catalog.price_usd(r["part_number"]) is None}
    assert priced == {"Generic"} and unpriced == {"Thorlabs", "Edmund Optics"}


def test_every_optic_but_a_camera_has_a_band():
    missing = [r["part_number"] for r in catalog.list_parts()
               if r["kind"] in ("lens", "mirror", "beamsplitter") and catalog.wavelength_range_nm(r["part_number"]) is None
               and not r["optical"].get("coating_lines_nm")]
    assert missing == []


def test_a_diverging_lens_has_its_curved_side_first():
    assert catalog.load_part("LC1715")["optical"]["r1"] < 0


def test_parts_list_names_the_parts_without_a_price():
    scene = load_scene(EXAMPLES / "beam_expander.yaml")
    parts = mechanics.parts_list(scene)
    assert parts["total_cost_usd"] is None and parts["priced_subtotal_usd"] == 0
    assert parts["unpriced"] == [i["part_number"] for i in parts["items"]]
    lmr = next(i for i in parts["items"] if i["part_number"] == "LMR1/M")
    assert lmr["quantity"] == 2 and lmr["price_usd"] is None and lmr["cost_usd"] is None
    json.dumps(parts, allow_nan=False)


def test_the_tracer_never_sees_the_band():
    params = catalog.element_params("BB1-E02")
    assert "wavelength_range_nm" not in params and "coating" not in params


@pytest.mark.parametrize("record, message", [
    ({"commercial": {"price_usd": -1}}, "price_usd must be a positive number"),
    ({"commercial": {"price": 3}}, "'commercial' takes 'price_usd'"),
    ({"commercial": {"price_usd": True}}, "price_usd must be a positive number"),
    ({"optical": {"wavelength_range_nm": [700, 400]}}, "wavelength_range_nm must be"),
])
def test_bad_metadata_is_refused(record, message):
    base = {"part_number": "X", "vendor": "v", "description": "d", "kind": "post",
            "mechanical": {"length": 1, "diameter": 1}, "source": {}}
    with pytest.raises(catalog.CatalogError, match=message):
        catalog._check({**base, **record}, Path("X.yaml"))


def mirror_scene(wavelength_nm):
    src = {"name": "laser", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 1,
           "wavelength_nm": wavelength_nm, "rays": 5}
    return scene_from_dict({"sources": [src], "elements": [
        {"name": "M", "part": "BB1-E02", "position": [50, 0, 0], "yaw_deg": 135},
        {"name": "det", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 10}]})


def test_a_source_outside_a_coating_band_is_named():
    assert wavelength_mismatches(mirror_scene(633)) == []
    off = wavelength_mismatches(mirror_scene(1064))
    assert [(m["element"], m["source"], m["range_nm"]) for m in off] == [("M", "laser", [400.0, 750.0])]
    report = summarize(mirror_scene(1064), trace(mirror_scene(1064)), collisions="primitives")
    assert report["wavelength_mismatches"][0]["element"] == "M"
    assert any("specified for 400-750 nm" in d and "1064 nm" in d for d in report["diagnostics"])


def test_a_part_is_judged_only_against_the_light_that_meets_it():
    """Two lasers, each turned by its own mirror: the 1064 nm laser's light never meets the visible mirror M, so M is
    not failed for it, and the visible laser's never meets M2 (a mirror met by no light is not judged at all)."""
    lasers = [{"name": n, "type": "collimated", "position": [0, y, 0], "axis": [1, 0, 0], "diameter": 1,
               "wavelength_nm": w, "rays": 5} for n, y, w in (("vis", 0, 633), ("ir", 100, 1064))]
    elements = [{"name": "M", "part": "BB1-E02", "position": [50, 0, 0], "yaw_deg": 135},
                {"name": "M2", "part": "BB1-E03", "position": [50, 100, 0], "yaw_deg": 135},
                {"name": "spare", "part": "BB1-E02", "position": [200, 200, 0], "yaw_deg": 135},
                {"name": "det", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 10}]
    assert wavelength_mismatches(scene_from_dict({"sources": lasers, "elements": elements})) == []
    crossed = [dict(e, position=[50, 100, 0]) if e["name"] == "M" else
               dict(e, position=[50, 0, 0]) if e["name"] == "M2" else e for e in elements]
    off = wavelength_mismatches(scene_from_dict({"sources": lasers, "elements": crossed}))
    assert sorted((m["element"], m["source"]) for m in off) == [("M", "ir"), ("M2", "vis")]


def test_coincident_wavelengths_do_not_make_a_missed_part_count():
    lasers = [{"name": n, "type": "collimated", "position": [0, y, 0], "axis": [1, 0, 0], "diameter": 1,
               "wavelength_nm": 1064, "rays": 5} for n, y in (("miss", 100), ("hit", 0))]
    elements = [{"name": "M", "part": "BB1-E02", "position": [50, 0, 0], "yaw_deg": 135},
                {"name": "det", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 10}]
    scene = scene_from_dict({"sources": lasers, "elements": elements})
    report = summarize(scene, trace(scene), collisions="primitives")
    assert [(m["element"], m["source"]) for m in report["wavelength_mismatches"]] == [("M", "hit")]


@pytest.mark.parametrize("reversed_order", [False, True])
def test_band_warning_checks_the_entire_explicit_launch(reversed_order, monkeypatch):
    from optomech.analysis import report

    # The final ray alone illuminates M, with over 99% of the power. Exercise a batch boundary too.
    monkeypatch.setattr(report, "REACH_BATCH", 19)
    launch = [{"direction": [0, 0, 1], "offset": [100, 0, 0]} for _ in range(19)]
    launch.append({"direction": [0, 0, 1], "power": 19000})
    src = {"name": "ir", "type": "rays", "axis": [1, 0, 0], "position": [0, 0, 0],
           "wavelength_nm": 1064, "launch": launch[::-1] if reversed_order else launch}
    scene = scene_from_dict({"sources": [src], "elements": [
        {"name": "M", "part": "BB1-E02", "position": [50, 0, 0], "yaw_deg": 135},
        {"name": "det", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 10}]})
    result = summarize(scene, trace(scene, record_segments="chief"), collisions="primitives")
    assert result["detectors"]["det"]["power"] == pytest.approx(0.99 * 19000 / 19019)
    assert [(w["element"], w["source"]) for w in result["wavelength_mismatches"]] == [("M", "ir")]


def _split_powers(part, wavelength_nm, yaw_deg):
    """Power fractions on the reflected (+y) and passed (+x) detectors of a part met by a beam along +x."""
    src = {"name": "laser", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 1,
           "wavelength_nm": wavelength_nm, "rays": 5}
    scene = scene_from_dict({"sources": [src], "elements": [
        {"name": "P", "part": part, "position": [50, 0, 0], "yaw_deg": yaw_deg},
        {"name": "r", "type": "detector", "position": [50, 50, 0], "axis": [0, 1, 0], "diameter": 10},
        {"name": "t", "type": "detector", "position": [100, 0, 0], "axis": [1, 0, 0], "diameter": 10}]})
    det = summarize(scene, trace(scene), collisions="primitives")["detectors"]
    return det["r"]["power"], det["t"]["power"]


@pytest.mark.parametrize("part, reflect_nm, pass_nm", [("DMLP505", 450, 650), ("DMLP567", 532, 633),
                                                       ("DMLP650", 532, 780), ("DMLP805", 633, 1064),
                                                       ("DMLP900", 780, 1064)])
def test_a_catalog_dichroic_reflects_and_passes_its_bands_at_45_deg(part, reflect_nm, pass_nm):
    """The vendor curves (45 deg, unpolarized) inside the bands the family page states: Rabs > 90% in the reflection
    band, Tabs > 85% in the transmission band."""
    r, t = _split_powers(part, reflect_nm, 135)
    assert r > 0.9 and t < 0.1, (r, t)
    r, t = _split_powers(part, pass_nm, 135)
    assert t > 0.85 and r < 0.1, (r, t)


@pytest.mark.parametrize("part, block_nm, pass_nm", [("FELH0500", 488, 532), ("FELH0600", 532, 633),
                                                     ("FELH0750", 633, 780)])
def test_a_catalog_longpass_filter_blocks_below_and_passes_above_its_edge(part, block_nm, pass_nm):
    """OD > 5 in the blocking band and T > 90% in the transmission band, as the family page states."""
    assert _split_powers(part, block_nm, 0)[1] < 1e-5
    assert _split_powers(part, pass_nm, 0)[1] > 0.9
