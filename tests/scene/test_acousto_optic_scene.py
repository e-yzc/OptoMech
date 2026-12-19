"""Acousto-optic cells in the scene: the `aom` element's keys and what it refuses, the generated cells (GAOM, GAOD) in
their housing clamp, and the double-pass example."""

import math
from pathlib import Path

import pytest

from optomech import SceneError, load_scene, mechanics, scene_from_dict, summarize, trace
from optomech.parts import audit, catalog, generic

AOMS = catalog.list_parts("aom", "Generic")
H = 75.0
STACK = {"optic_mount": "GHC-25", "post": "GP-25", "post_holder": "GH-40", "base": "GB-60"}
EXAMPLE = Path(__file__).parents[2] / "examples" / "aom_double_pass.yaml"


def cell(**kw):
    return {"name": "A", "type": "aom", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 10, "rf_mhz": 80,
            "acoustic_velocity_m_s": 4200, "interaction_length": 10, "crystal_index": 2.26, **kw}


def build(*elements, wl=633.0):
    src = {"name": "s", "type": "collimated", "position": [-50, 0, 0], "axis": [1, 0, 0], "diameter": 1,
           "wavelength_nm": wl, "rays": 5}
    return scene_from_dict({"sources": [src], "elements": list(elements)})


def test_a_cell_is_a_grating_of_the_sounds_period_with_its_order_and_order_0():
    s = build(cell(order=-1, efficiency=0.7, sound_deg=90)).surfaces[0]
    assert s.kind == "phase" and s.orders == (-1.0, 0.0) and s.bragg == (10.0, 0.7, 2.26)
    assert s.phase_terms == ((1, 0, pytest.approx(2 * math.pi / (4200 / 80e3))),)
    assert s.frame[0] == pytest.approx((0, 0, 1))  # the sound turned up: it deflects out of the table plane


@pytest.mark.parametrize("spec, message", [
    (cell(order=2), "'order' is the diffracted order"),
    (cell(efficiency=1.2), "'efficiency' is the share"),
    (cell(crystal_index=0.5), "'crystal_index' is the refractive index"),
    (cell(rf_band_mhz=[90, 120]), "outside the cell's RF band 90-120 MHz"),
    (cell(rf_band_mhz=[120, 90]), "'rf_band_mhz' is \\[low, high\\]"),
    ({k: v for k, v in cell().items() if k != "interaction_length"}, r"missing required key\(s\) \['interaction_length'\]"),
])
def test_a_cell_says_what_to_change(spec, message):
    with pytest.raises(SceneError, match=message):
        build(spec)


def test_a_catalog_cell_takes_its_rf_order_and_a_lower_efficiency_from_the_scene():
    part = AOMS[0]
    o = part["optical"]
    placed = {"name": "A", "part": part["part_number"], "position": [0, 0, 0], "axis": [1, 0, 0]}
    s = build({**placed, "rf_mhz": o["rf_band_mhz"][0], "order": -1, "efficiency": o["efficiency"] / 2}).surfaces[0]
    assert s.orders == (-1.0, 0.0) and s.bragg[1] == pytest.approx(o["efficiency"] / 2)
    with pytest.raises(SceneError, match="diffracts at most"):
        build({**placed, "efficiency": min(1.0, o["efficiency"] + 0.05)})
    with pytest.raises(SceneError, match="outside the cell's RF band"):
        build({**placed, "rf_mhz": o["rf_band_mhz"][1] + 1})
    with pytest.raises(SceneError, match="cannot be overridden"):
        build({**placed, "interaction_length": 3})


def test_the_generated_cells_are_three_aoms_and_an_aod_in_the_bragg_regime():
    # the first series: three AOMs and an AOD (the second adds as many); every cell deep in the Bragg regime
    assert sorted(r["part_number"][:4] for r in generic.first_series("aom")) == ["GAOD", "GAOM", "GAOM", "GAOM"]
    assert sorted(r["part_number"][:4] for r in AOMS) == ["GAOD"] * 2 + ["GAOM"] * 6
    for r in AOMS:
        o = r["optical"]
        assert 80 <= o["rf_mhz"] <= 200 and o["rf_band_mhz"][0] < o["rf_mhz"] < o["rf_band_mhz"][1]
        period = o["acoustic_velocity_m_s"] / (o["rf_mhz"] * 1e3)
        q = 2 * math.pi * o["wavelength_range_nm"][0] * 1e-6 * o["interaction_length"] / (o["crystal_index"] * period ** 2)
        assert q > 4, r["part_number"]
        assert r["mechanical"]["thickness"] > o["interaction_length"]
    assert {p["status"] for p in audit.audit([r["part_number"] for r in AOMS])["parts"]} == {"synthetic"}


@pytest.mark.parametrize("part", AOMS, ids=lambda r: r["part_number"])
def test_a_generated_cell_stands_in_the_housing_clamp_and_passes_its_orders(part):
    o = part["optical"]
    wl = sum(o["wavelength_range_nm"]) / 2
    tb = math.degrees(math.asin(wl * 1e-6 * o["rf_mhz"] * 1e3 / o["acoustic_velocity_m_s"] / 2))
    src = {"name": "s", "type": "collimated", "position": [-60, 0, H], "axis": [1, 0, 0], "diameter": 0.5,
           "wavelength_nm": wl, "rays": 20}
    scene = scene_from_dict({"table": {"part": "GT-4560", "corner": [-112.5, -137.5]}, "sources": [src], "elements": [
        {"name": "A", "part": part["part_number"], "position": [0, 0, H], "yaw_deg": tb, "mount": STACK}]})
    report = summarize(scene, trace(scene), collisions="primitives")
    assert report["diagnostics"] == []
    assert "aom" in [i["kind"] for i in mechanics.parts_list(scene)["items"]]


def test_the_double_pass_example_returns_the_efficiency_squared_less_the_losses():
    scene = load_scene(EXAMPLE)
    report = summarize(scene, trace(scene), collisions="primitives")
    assert report["diagnostics"] == []
    eta = catalog.load_part("GAOM110T-N")["optical"]["efficiency"]
    assert 0.95 * eta ** 2 < report["detectors"]["returned"]["power"] < eta ** 2
