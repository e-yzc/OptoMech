"""Threaded cells and stack datums in both trace engines."""

import csv
import json
from pathlib import Path

import pytest
import yaml

from optomech import geometric_trace, scene_from_dict, summarize, trace
from optomech.mechanics import cad, cells, parts_list
from optomech.mechanics.selection import suggest_mounts
from optomech.parts import catalog
from optomech.scene import SceneError

ROOT = Path(__file__).parents[2]


def bench(lens, mount, adapter, height, flip=False):
    data = yaml.safe_load((ROOT / "examples/mounted_cell.yaml").read_text())
    el = data["elements"][0]
    el.update(part=lens, flip=flip)
    el["mount"]["optic_mount"] = mount
    if mount in ("13-788", "13-790"):
        el["mount"]["post"] = "58-960"
    if adapter:
        el["mount"]["cell_adapter"] = adapter
    else:
        del el["mount"]["cell_adapter"]
    for item in data["sources"] + data["elements"]:
        item["position"][2] = height
    return data


CASES = [
    ("LA1074-A-ML", "LMR05/M", None, 69, 3.81),
    ("LA1074-A-ML", "13-789", None, 75, 5),
    ("LA1074-A-ML", "13-790", None, 75, 5),
    ("LA1131-A-ML", "13-787", None, 75, 6),
    ("LA1131-A-ML", "13-788", None, 75, 6),
    ("LA1074-A-ML", "13-788", "SM1A6FW", 75, 6),
    ("LA1074-A-ML", "13-787", "SM1A6FW", 75, 6),
    ("LA1131-A-ML", "17-716", "SM2A6", 87, -5.35 + 5.08),
    ("LC1715-A-ML", "LMR1/M", None, 75, 5.08),
    ("LA1131-A-ML", "LMR2/M", "SM2A6", 86, -5.33358 + 5.08),
    ("LA1074-A-ML", "LMR1/M", "SM1A6FW", 75, 5.08),
    ("LA1050-A-ML", "LMR2/M", None, 86, 6.35042),
    ("LA1050-A-ML", "17-716", None, 87, 6.35),
]


@pytest.mark.parametrize("lens,mount,adapter,height,datum", CASES)
@pytest.mark.parametrize("flip", [False, True])
def test_placement(tmp_path, lens, mount, adapter, height, datum, flip):
    data = bench(lens, mount, adapter, height, flip)
    scene = scene_from_dict(data)
    path = tmp_path / "cell.yaml"
    path.write_text(json.dumps(data))
    r = summarize(scene, trace(scene), collisions="primitives")
    assert r["collisions"] == []
    c = catalog.load_part(lens)["mechanical"]["cell"]
    expected = (-1 if flip else 1) * (c["thread_start"] + datum)
    for report in (r, geometric_trace(path)):
        a = report["mechanics"]["assemblies"]["lens"]
        assert a["mount_offset_mm"] == pytest.approx(expected)
        assert "ring_face_x_mm" not in a and a["reachable"]
        fit = a["cell_fit"]
        assert fit["cell_turns"] == pytest.approx(fit["cell_engagement_mm"] / 0.635, abs=0.00051)
        assert fit["depth_margin_mm"] > 0
        if adapter:
            assert fit["adapter_turns"] > 0
    if adapter:
        assert adapter in [r["part_number"] for r in parts_list(scene)["items"]]


@pytest.mark.parametrize("lens,mount,adapter,height,datum", CASES)
@pytest.mark.parametrize("flip", [False, True])
def test_cad_shoulders(lens, mount, adapter, height, datum, flip):
    pytest.importorskip("build123d")
    scene = scene_from_dict(bench(lens, mount, adapter, height, flip))
    bodies = {b.role: b.solid for b in cad.build_bodies(scene, use_vendor=False) if b.owner == "lens"}
    assert "mount" in bodies and len(bodies["optic"].solids()) == 3
    carrier = bodies["mount"]
    cell = bodies["optic"]
    assert carrier.is_valid
    if adapter:
        sleeve = bodies["cell_adapter"]
        assert sleeve.is_valid
        assert sleeve.distance_to(carrier) < 0.001
        assert sleeve.distance_to(cell) < 0.001
    else:
        assert carrier.distance_to(cell) < 0.001


def test_vendor_stacks():
    """Replay all 13 hardware layouts when the matching STEP cache is available."""
    pytest.importorskip("build123d")
    from optomech.parts import vendor

    checks = set()
    for lens, mount, adapter, height, _ in CASES:
        for flip in (False, True):
            data = bench(lens, mount, adapter, height, flip)
            hardware = data["elements"][0]["mount"]
            cell = vendor.cell_record(catalog.load_part(lens))
            if not vendor.has_body(cell) or not all(vendor.has_body(catalog.load_part(p)) for p in hardware.values()):
                pytest.skip("Full cell and carrier STEP cache required")
            scene = scene_from_dict(data)
            bodies = [b for b in cad.build_bodies(scene, table_holes=False) if b.owner == "lens"]
            assert all(b.source == "vendor" for b in bodies)
            solids = {b.role: b.solid for b in bodies}
            stack = ["optic", "cell_adapter", "mount"] if adapter else ["optic", "mount"]
            for left, right in zip(stack, stack[1:]):
                assert solids[left].distance_to(solids[right]) < 0.001
            assert not cad.collisions(bodies)
            checks.add((mount, adapter, flip))
    assert len(checks) == 26


def test_compatibility_matrix(tmp_path):
    with (ROOT / "docs/catalog/reports/cell-mounts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["lens"] for r in rows}) == 193
    assert len(rows) == 843
    assert sum(r["disposition"] != "nominal" for r in rows) == 10
    scenes = {}
    path = tmp_path / "bench.yaml"
    for r in rows:

        def part(k):
            return catalog.load_part(r[k])["mechanical"] if r[k] else None

        result = cells.interface(part("lens"), part("carrier"), part("adapter"))
        for key, value in result.items():
            assert value == pytest.approx(float(r[key]))
        assert float(r["cell_land_mm"]) > 0
        carrier, sleeve = r["carrier"], r["adapter"]
        if (carrier, sleeve) not in scenes:
            height = {"LMR05/M": 69, "LMR2/M": 86, "17-716": 87}.get(carrier, 75)
            data = bench(r["lens"], carrier, sleeve, height)
            data["sources"][0]["rays"] = 1
            scenes[carrier, sleeve] = data
        data = scenes[carrier, sleeve]
        for flip in (False, True):
            data["elements"][0].update(part=r["lens"], flip=flip)
            path.write_text(json.dumps(data))
            assembly = geometric_trace(path)["mechanics"]["assemblies"]["lens"]
            assert assembly["reachable"]
            start = part("lens")["cell"]["thread_start"]
            offset = start + result["carrier_seat_mm"] + result["shoulder_to_seat_mm"]
            assert assembly["mount_offset_mm"] == pytest.approx(-offset if flip else offset)
            assert assembly["cell_fit"] == pytest.approx(result, abs=0.000001)


def test_solid_evidence_covers_all_mating_profiles():
    def profile(male, female):
        m = catalog.load_part(male)["mechanical"]
        if "cell" not in m:
            return male, female
        c = m["cell"]
        return c["step_major"], c["male_first"], round(c["male_last"], 4), female

    with (ROOT / "docs/catalog/reports/cell-solids.csv").open() as f:
        checks = {profile(r["male"], r["female"]): r for r in csv.DictReader(f)}
    with (ROOT / "docs/catalog/reports/cell-mounts.csv").open() as f:
        for row in csv.DictReader(f):
            a, carrier = row["adapter"], row["carrier"]
            cell = checks[profile(row["lens"], a or carrier)]
            assert float(cell["gap_mm"]) < 0.001
            assert (float(cell["outside_thread_mm3"]) == 0) == (row["disposition"] == "nominal")
            if a:
                adapter = checks[profile(a, carrier)]
                assert float(adapter["gap_mm"]) < 0.001
                assert float(adapter["outside_thread_mm3"]) == 0


def test_reject_wrong_seats_and_suggest_cross_vendor():
    for a, m in [(None, "LMR1/M"), ("SM2A6", "17-716"), ("SM1A6FW", "13-789")]:
        with pytest.raises(SceneError, match="thread|adapter"):
            scene_from_dict(bench("LA1074-A-ML", m, a, 75))
    data = bench("LA1074-A-ML", "13-787", "SM1A6FW", 75)
    del data["elements"][0]["mount"]
    plan = suggest_mounts(scene_from_dict(data), locks={"lens": {"optic_mount": "13-787"}})
    assert plan["items"][0]["mount"]["cell_adapter"] == "SM1A6FW"
    data["elements"][0]["part"] = "LA1951-A-ML"
    plan = suggest_mounts(scene_from_dict(data))
    assert "major diameter" in plan["items"][0]["error"]
