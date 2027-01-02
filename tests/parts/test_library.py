"""Library review uses synthetic design files and leaves the catalog alone."""

import hashlib
from pathlib import Path

import pytest
import yaml

from optomech import scene_from_dict, trace
from optomech.mechanics.stacks import holders
from optomech.parts import catalog, materials
from optomech.parts.lensfile import glass_name
from optomech.parts.lensfile.library import scan_library

DATA = Path(__file__).parents[1] / "data" / "lensfiles"


def test_mixed_library(tmp_path):
    nested = tmp_path / "examples"
    nested.mkdir()
    data = (DATA / "la1131_synthetic.seq").read_bytes()
    (nested / "copy.SEQ").write_bytes(data)
    (nested / "ignored.txt").write_bytes(data)
    (tmp_path / "lens.zmx").write_bytes((DATA / "al1225_synthetic.zmx").read_bytes())
    (tmp_path / "invalid.seq").write_bytes(b"")
    report = scan_library(tmp_path, "Example")
    assert sum(report["counts"].values()) == 3
    seq, bad, zemax = report["entries"]
    assert seq["sha256"] == hashlib.sha256(data).hexdigest()
    assert seq["format"] == "codev" and seq["status"] == "review"
    assert "part number already in catalog" in seq["warnings"]
    assert bad["status"] == "rejected"
    assert zemax["format"] == "zemax"
    assert yaml.safe_load(zemax["yaml"])["vendor"] == "Example"
    assert catalog.load_part("LA1131")["vendor"] == "Thorlabs"


def test_duplicate_names_are_flagged_on_both_drafts(tmp_path):
    for n in ("first", "second"):
        (tmp_path / f"{n}.seq").write_bytes((DATA / "la1131_synthetic.seq").read_bytes())
    rows = scan_library(tmp_path)["entries"]
    assert len(rows) == 2
    assert all("part number repeated in library" in row["warnings"] for row in rows)


def test_public_data():
    assert glass_name("BAFN6_SCHOTT") == ("BAFN6", True)
    assert materials.record("KCl").source.endswith("main/KCl/Li.yml")


@pytest.mark.parametrize("pn", ["32-477", "38-290-INK", "LA1540", "LA1560", "LA1289"])
def test_lens_and_mounts(pn):
    rec = catalog.load_part(pn)
    n = float(materials.refractive_index("N-BK7", 0.5876))
    assert rec["optical"]["r1"] / (n - 1) == pytest.approx(rec["nominal"]["efl"], rel=0.01 if pn.startswith("LA") else 0.005)
    scene = scene_from_dict({
        "sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "diameter": 2, "rays": 5, "wavelength_nm": 587.6}],
        "elements": [{"name": "L", "part": pn, "position": [10, 0, 0], "axis": [1, 0, 0]},
                     {"name": "D", "type": "detector", "position": [20, 0, 0], "axis": [1, 0, 0], "diameter": 10}]})
    trace(scene)
    if pn == "38-290-INK":
        choices = holders(scene.elements[0])
        assert "13-789" in choices
        assert not {"34-720", "34-721"}.intersection(choices)  # 1.49 mm rim, 1.9 mm minimum
    if pn.startswith("LA"):
        assert "LMR05S/M" in holders(scene.elements[0])


def test_editor_lists_both_suppliers():
    from optomech.view.bench.editing import catalog_items

    items = {p["part_number"]: p["vendor"] for p in catalog_items()}
    assert items["32-477"] == items["34-720"] == "Edmund Optics"
    assert items["LA1540"] == "Thorlabs"
    assert "Generic" not in items.values()
