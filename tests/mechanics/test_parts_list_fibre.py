"""A detector's catalog fibre is a line of the parts list of its own."""

from optomech import mechanics, scene_from_dict


def test_a_detectors_catalog_fibre_is_a_line_of_its_own():
    scene = scene_from_dict({
        "sources": [{"name": "beam", "type": "gaussian", "waist_diameter": 3.8, "position": [0, 0, 75],
                     "axis": [1, 0, 0], "wavelength_nm": 812, "rays": 300}],
        "elements": [{"name": "L1", "part": "GPX12-018", "position": [282.3115, 0, 75], "axis": [1, 0, 0]},
                     {"name": "tip", "type": "detector", "position": [299.9, 0, 75], "axis": [1, 0, 0],
                      "diameter": 2.5, "fiber": "GSMN-696"}]})
    out = mechanics.parts_list(scene)
    fibre = [i for i in out["items"] if i["kind"] == "fiber"]
    assert [(i["part_number"], i["used_by"], i["quantity"]) for i in fibre] == [("GSMN-696", ["tip"], 1)]
    assert [i["kind"] for i in out["items"]] == ["lens", "fiber"]  # after the optics, apart from them
    assert out["total_cost_usd"] is None and "tip" in out["not_in_catalog"]
    assert out["priced_subtotal_usd"] == round(sum(i["cost_usd"] for i in out["items"]), 2) and fibre[0]["cost_usd"] > 0


def _fibre_scene(fiber, detectors=("tip",)):
    return scene_from_dict({
        "sources": [{"name": "beam", "type": "gaussian", "waist_diameter": 3.8, "position": [0, 0, 75],
                     "axis": [1, 0, 0], "wavelength_nm": 812, "rays": 300}],
        "elements": [{"name": name, "type": "detector", "position": [300 + 10 * i, 5 * i, 75], "axis": [1, 0, 0],
                      "diameter": 2.5, "fiber": fiber} for i, name in enumerate(detectors)]})


def test_a_fibre_line_is_priced_per_metre_and_says_so():
    out = mechanics.parts_list(_fibre_scene("GSMN-696", ("tip", "tip2")))
    (fibre,) = out["items"]
    # 6.09 USD per metre, 1 m assumed for each of the two detectors
    assert (fibre["unit"], fibre["quantity"], fibre["price_usd"], fibre["cost_usd"]) == ("m", 2, 6.09, 12.18)
    assert "per metre" in fibre["note"] and "1 m" in fibre["note"]
    assert out["priced_subtotal_usd"] == 12.18 and out["total_cost_usd"] is None
    assert len(out["assumptions"]) == 1 and "2 m in all" in out["assumptions"][0]


def test_a_fibre_without_a_list_price_is_unpriced():
    out = mechanics.parts_list(_fibre_scene("780HP"))
    (fibre,) = out["items"]
    assert (fibre["unit"], fibre["price_usd"], fibre["cost_usd"]) == ("m", None, None)
    assert out["unpriced"] == ["780HP"] and out["total_cost_usd"] is None
    assert out["priced_subtotal_usd"] == 0


def test_a_scene_without_fibre_assumes_nothing():
    scene = scene_from_dict({"sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                                          "diameter": 1, "wavelength_nm": 812}],
                             "elements": [{"name": "L1", "part": "GPX12-018", "position": [50, 0, 0],
                                           "axis": [1, 0, 0]}]})
    out = mechanics.parts_list(scene)
    assert out["total_cost_usd"] == out["priced_subtotal_usd"] > 0
    assert out["assumptions"] == [] and [i["unit"] for i in out["items"]] == ["piece"]
