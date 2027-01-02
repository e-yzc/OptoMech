"""Offline discovery coverage, evidence transitions and lens-specific acceptance thresholds."""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

from optomech import scene_from_dict, summarize, trace
from optomech.mechanics import cad
from optomech.parts import audit, catalog, vendor
from optomech.scene import SceneError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/catalog/shared"))
try:
    import ingest_catalog as ingest

    from scripts.catalog import lens_inventory as inventory
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("bfl,limit", [(2, .06), (30, .3), (-30, .3), (300, 3), (-300, 3)])
def test_bfl_scale(bfl, limit):
    assert audit.bfl_tolerance_mm(bfl) == pytest.approx(limit)


def test_adaptive_review_and_rim_separation(tmp_path):
    lens = copy.deepcopy(catalog.load_part("32-626"))
    lens["mechanical"].pop("step")
    lens["mechanical"]["edge_thickness"] += 1
    row = {"issues": []}
    ingest.screen_prescription(lens, row, None)
    assert .2 < abs(row["bfl_error_mm"]) < row["bfl_tolerance_mm"]
    assert row["tier"] == "prescription"
    assert abs(row["edge_error_mm"]) > .9
    assert "edge_thickness" not in lens["mechanical"]
    # Replaying a staged record must retain the unresolved edge discrepancy.
    pdf = tmp_path / "32-626.pdf"
    pdf.write_bytes(b"%PDF-1.4\nfixture")
    lens["source"]["drawing_sha256"] = vendor.file_sha256(pdf)
    replay = {"issues": []}
    ingest.screen_prescription(lens, replay, tmp_path)
    assert replay["tier"] == "prescription"
    lens["nominal"]["bfl"] += 2
    assert audit.lens_tier(lens) == "stale"
    ingest.screen_prescription(lens, row, None)
    assert "lens_check" not in lens and "Back focal" in row["issues"][0]


def test_publication_requires_opt_in_and_verified_drawing(tmp_path, monkeypatch):
    lens = copy.deepcopy(catalog.load_part("32-626"))
    lens["mechanical"].pop("step")
    pdf = tmp_path / "32-626.pdf"
    pdf.write_bytes(b"%PDF-1.4\nfixture")
    lens["source"]["drawing_sha256"] = vendor.file_sha256(pdf)
    source = tmp_path / "draft.yaml"
    source.write_text(yaml.safe_dump(lens))
    root = tmp_path / "catalog"
    monkeypatch.setattr(catalog, "CATALOG_DIR", root)
    monkeypatch.setattr(catalog, "list_parts", lambda: [])

    def run(dest, **kwargs):
        return ingest.run([source], lens["vendor"], tmp_path / dest, install=True, **kwargs)["rows"][0]

    assert run("strict", measure=True)["status"] == "review"
    assert run("missing", minimum_tier="drawing")["status"] == "review"
    assert not root.exists()
    row = run("verified", minimum_tier="drawing", drawings=tmp_path)
    assert row["status"] == "installed" and row["tier"] == "drawing"
    stored = yaml.safe_load((root / "edmund" / "32-626.yaml").read_text())
    assert audit.lens_tier(stored) == "drawing"
    assert audit.checks(stored)["body_audit"] == "none"
    pdf.write_bytes(b"%PDF-1.4\nrevised")
    failed = {"issues": []}
    ingest.screen_prescription(lens, failed, tmp_path)
    assert "does not match" in failed["issues"][0]


def test_replay_without_private_history(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory, "DATA", tmp_path)
    with pytest.raises(ValueError, match="--snapshots"):
        inventory.run(tmp_path / "missing", snapshots=tmp_path)
    for supplier, short in inventory.FILES.items():
        row = dict(vendor=supplier, part_number="sample-" + short, family="sample", mounted=False, product_url="")
        inventory.write_csv(tmp_path / (short + ".csv"), [row], list(row))
    report = inventory.run(tmp_path / "report", snapshots=tmp_path)
    assert all(item["products"] == 1 and not item["initial"] for item in report.values())
    assert inventory.read_csv(tmp_path / "report/review.csv") == []
    with pytest.raises(ValueError, match="omitted initial"):
        list(inventory.reconcile([], {("Thorlabs", "missing")}, []))


@pytest.mark.skipif(not all((inventory.DATA / name).is_file() for name in (
    "assemblies.json", "initial.csv", "edmund.csv", "thorlabs.csv", "review.csv"
)), reason="local inventory history")
def test_offline_coverage_and_pair_scope(tmp_path):
    data = inventory.DATA
    receipts = json.loads((data / "assemblies.json").read_text())
    out = tmp_path / "report"
    inventory.run(out, previous=receipts)
    assert inventory.read_csv(out / "review.csv") == inventory.read_csv(data / "review.csv")
    rows = inventory.read_csv(out / "initial-status.csv")
    assert len(rows) == 191 and all(r["installed"] == "True" for r in rows)
    assert sum(bool(r["cell_thread"]) for r in rows) == 91
    assert sum(r["vendor"] == "Edmund Optics" for r in rows) == 55
    assert all(r["tier"] in {"prescription", "drawing", "step", "assembly", "cell"} for r in rows)
    pair = receipts[0]
    records = {k.casefold(): copy.deepcopy(catalog.load_part(k)) for k in [pair["mount"], pair["lens"]]}
    assert inventory.current_pairs([pair], records)
    records[pair["mount"].casefold()]["mechanical"]["thickness"] += .1
    assert not inventory.current_pairs([pair], records)
    with pytest.raises(ValueError, match="omitted initial"):
        list(inventory.reconcile([], {("Thorlabs", "missing")}, []))


def scene_data(pn, nm):
    return dict(sources=[dict(name="beam", type="collimated", wavelength_nm=nm, rays=10, diameter=1.,
                              axis=[1, 0, 0], position=[-20, 0, 75])],
                elements=[dict(name="L", part=pn, position=[0, 0, 75], axis=[1, 0, 0]),
                          dict(name="D", type="monitor", diameter=30, position=[20, 0, 75], axis=[1, 0, 0])])


@pytest.mark.parametrize("nm,off", [(532, False), (633, True), (1064, False)])
def test_line_coatings_do_not_imply_a_band(nm, off):
    scene = scene_from_dict(scene_data("LA1074-YAG", nm))
    report = summarize(scene, trace(scene), collisions="skipped")
    assert bool(report.get("wavelength_mismatches")) == off
    if off:
        assert report["wavelength_mismatches"][0]["coating_lines_nm"] == [532, 1064]
    assert "coating_lines_nm" not in catalog.element_params("LA1074-YAG")


def test_mounted_variant_has_its_own_cell():
    data = scene_data("LA1074-A-ML", 532)
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene), collisions="skipped")
    assert report["detectors"]["D"]["rays"] == 10
    assert not any("glass only" in note for note in report["diagnostics"])
    data["table"] = {"part": "MB4560/M"}
    data["elements"][0]["mount"] = {"optic_mount": "LMR1/M", "post": "TR30/M", "post_holder": "PH30/M"}
    with pytest.raises(SceneError, match="supplied in a cell"):
        scene_from_dict(data)
    pytest.importorskip("build123d")
    body, = cad.build_bodies(scene, use_vendor=False)
    assert len(body.solid.solids()) == 3
    assert body.solid.bounding_box().size.X == pytest.approx(10.414, abs=1e-5)


@pytest.mark.parametrize("flip", [False, True])
def test_cell_blocks_at_ring_and_tracks_glass_flip(flip):
    from optomech.mechanics import build
    data = scene_data("LA1074-A-ML", 532)
    data["elements"][0]["flip"] = flip
    data["sources"][0].update(diameter=.01, position=[-20, 5.6, 75])
    scene = scene_from_dict(data)
    pieces = [s for s in build(scene)["shapes"] if s.role == "lens_cell"]
    assert len(pieces) == 5
    cell = catalog.load_part("LA1074-A-ML")["mechanical"]["cell"]
    assert pieces[1].center[0] == pytest.approx((cell["ring_front"]+cell["ring_back"])/2 * (-1 if flip else 1))
    if not flip:
        report = summarize(scene, trace(scene), collisions="primitives")
        assert report["rays_blocked"] == 10
        assert not report["collisions"]


def test_mounted_catalog_seating():
    from optomech.mechanics.cells import contact
    records = [p for p in catalog.list_parts(vendor="Thorlabs") if "cell_thread" in p["mechanical"]]
    assert len(records) == 193
    for p in records:
        assert audit.lens_tier(p) == "cell"
        m, o = p["mechanical"], p["optical"]
        c = m["cell"]
        assert c["seat"] == o["thickness"]/2
        assert c["ring_back"] == pytest.approx(contact(o["r1"], o["thickness"],
                                                       m["diameter"]-2*m.get("flat_rim_width", 0),
                                                       c["ring_bore"], c["ring_land"], c["ring_bevel"]), abs=1e-6)
        assert len(p["source"]["step_sha256"]) == len(p["source"]["drawing_sha256"]) == 64

def test_mounted_lens_outside_round_barrel_is_clear():
    data = scene_data("LA1074-A-ML", 532)
    data["sources"][0].update(diameter=.01, position=[-20, 7, 82])
    scene = scene_from_dict(data)
    report = summarize(scene, trace(scene), collisions="skipped")
    assert report["rays_blocked"] == 0
    assert report["detectors"]["D"]["rays"] == 10
