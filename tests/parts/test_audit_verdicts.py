"""The body audit's verdicts: `agrees` needs a field compared, `not measured` says nothing was; how they are stored,
shown in `body_audit` and listed by the catalog page. No vendor file is needed: measurements are given by hand."""

import datetime
import re
import shutil
from pathlib import Path

import pytest
import yaml


def row(field, agrees, **extra):
    return {"field": field, "record": 1.0, "vendor_body": None if agrees is None else 1.0,
            "difference": None if agrees is None else 0.0, "agrees": agrees, **extra}


def test_verdict_words():
    from optomech.parts.audit import verdict

    assert verdict([]) == "not measured"
    assert verdict([row("diameter", True)]) == "agrees"
    assert verdict([row("diameter", True), row("asphere1 sag", None)]) == "agrees; not measured: asphere1 sag"
    assert verdict([row("diameter", False), row("thickness", True)]) == "differs: diameter"
    assert verdict([row("asphere1 sag", None)]) == "not measured: asphere1 sag"


def test_offline_dimensions_separate_tolerance_rounding_and_stale_provenance(monkeypatch):
    from copy import deepcopy

    from optomech.parts import audit, catalog

    record = deepcopy(catalog.load_part("LA1131-A"))
    monkeypatch.setattr(catalog, "load_part", lambda pn: record)

    def check(tolerance):
        return audit.audit_catalog_dimensions(["LA1131-A"], tolerance_mm=tolerance)["parts"][0]

    assert check(.05)["status"] == "agrees"
    assert "clear_aperture" in check(.05)["unchecked_fields"]
    uncertain = check(.01)
    assert uncertain["status"] == "uncertain"
    limits = next(c["difference_interval_mm"] for c in uncertain["checks"] if c["agrees"] is None)
    assert limits == pytest.approx([.0095, .0105])
    assert not uncertain["missing_step_frame"] and uncertain["source_note"]
    assert check(.0101)["status"] == "uncertain"
    record["mechanical"]["step"]["audit"]["decimals"] = 6
    assert check(.0101)["status"] == "agrees"
    assert check(.001)["status"] == "differs"
    record["mechanical"]["diameter"] += .1
    assert check(.05)["status"] == "stale" and not check(.05)["checks"]
    del record["mechanical"]["step"]["audit"], record["mechanical"]["step"]["origin"]
    assert check(.05)["missing_step_frame"] == ["origin"]


def test_an_aspheric_face_with_nothing_sampled_is_not_measured(monkeypatch):
    """No point of the face sampled is no measurement, not a zero error; a sampled face keeps its count."""
    from optomech.parts import catalog, vendor

    record = catalog.load_part("AL1210-A")
    monkeypatch.setattr(vendor, "measure", lambda r: {"diameter": 12.5, "profile1": (None, 0), "profile2": (0.0001, 36)})
    rows = {c["field"]: c for c in vendor.compare(record)}
    assert rows["asphere1 sag"]["agrees"] is None and rows["asphere1 sag"]["samples"] == 0
    assert rows["asphere1 sag"]["vendor_body"] is None
    assert rows["asphere2 sag"]["agrees"] is True and rows["asphere2 sag"]["samples"] == 36
    assert rows["diameter"]["agrees"] is True


@pytest.fixture
def own_catalog(tmp_path, monkeypatch):
    from optomech.parts import catalog

    target = tmp_path / "catalog"
    shutil.copytree(catalog.CATALOG_DIR, target)
    monkeypatch.setattr(catalog, "CATALOG_DIR", target)
    monkeypatch.setenv("OPTOMECH_CACHE", str(tmp_path / "cache"))
    catalog._records.cache_clear()
    yield target
    monkeypatch.undo()
    catalog._records.cache_clear()


def test_nothing_measured_is_stored_and_shown_as_such(own_catalog, monkeypatch):
    """A body on file that the audit has no rule for: stored as `not measured`, never as `agrees`."""
    from optomech.parts import audit, catalog, vendor

    record = catalog.load_part("ID12/M")
    path = vendor.step_path(record)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"ISO-10303-21;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n")  # a whole file by its first and last lines
    assert vendor.has_body(record)
    monkeypatch.setattr(vendor, "compare", lambda r: [])  # as for a kind with no rule
    monkeypatch.setattr(audit, "part_audit", lambda pn, meshes=False: {"part_number": pn})  # no CAD kernel needed

    previous = audit.listing()["summary"]["not_measured"]
    audit.record_audit("ID12/M")
    stored = yaml.safe_load(catalog.record_path("ID12/M").read_text())["mechanical"]["step"]["audit"]
    assert stored["status"] == "not measured" and stored["measured"] == {}
    record = catalog.load_part("ID12/M")
    assert audit.checks(record)["body_audit"] == f"not measured ({datetime.date.today()})"

    listed = audit.listing()
    assert next(p for p in listed["parts"] if p["part_number"] == "ID12/M")["status"] == "not measured"
    assert listed["summary"]["not_measured"] == previous + 1


def test_the_catalog_page_names_every_kind():
    from optomech.parts import catalog

    page = (Path(__file__).parents[2] / "optomech" / "view" / "static" / "catalog.html").read_text()
    names = re.search(r"const NAMES = \{(.*?)\};", page, re.S).group(1)
    named = set(re.findall(r"(\w+):", names))
    assert {r["kind"] for r in catalog.list_parts()} <= named


def test_a_part_without_a_vendor_body_gets_its_model_drawn():
    pytest.importorskip("build123d")
    from optomech.parts import audit

    generated = audit.part_audit("GKM-25", meshes=True)
    assert generated["status"] == "synthetic" and generated["meshes"]["model"]["positions"]
    assert "vendor" not in generated["meshes"] and len(generated["extent"]) == 2
    assert "meshes" not in audit.part_audit("SMF-28-J9", meshes=True)  # a fibre has no solid
