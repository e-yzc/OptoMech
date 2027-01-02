"""Batch ingestion must leave failed rows and existing records out of publication."""

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

from optomech.parts import audit, catalog, vendor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/catalog/shared"))
try:
    import ingest_catalog as ingest
finally:
    sys.path.pop(0)


def write(folder, name, record):
    path = folder / name
    path.write_text(yaml.safe_dump(record))
    return path


@pytest.mark.parametrize("number", ["32-477", "LA1509-A"])
def test_isolated_publish_and_repeat(tmp_path, monkeypatch, number):
    record = copy.deepcopy(catalog.load_part(number))
    supplier = record["vendor"]
    real = record["mechanical"]["step"].pop("audit")
    root = tmp_path / "catalog"
    monkeypatch.setattr(catalog, "CATALOG_DIR", root)
    existing = []
    monkeypatch.setattr(catalog, "list_parts", lambda: existing)
    monkeypatch.setattr(vendor, "has_body", lambda r: True)
    monkeypatch.setattr(audit, "measure_record", lambda r: real)
    src = write(tmp_path, "part.yaml", record)
    preview = ingest.run([src], supplier, tmp_path / "stage", measure=True)
    assert preview["counts"] == {"ready": 1} and not root.exists()
    assert abs(preview["rows"][0]["bfl_error_mm"]) <= .06
    result = ingest.run([src], supplier, tmp_path / "publish", measure=True, install=True)
    assert result["counts"] == {"installed": 1}
    part, = root.glob("*/*.yaml")
    data = part.read_bytes()
    existing.append(yaml.safe_load(data))
    assert existing[0]["mechanical"]["step"]["audit"] == real
    assert ingest.run([src], supplier, tmp_path / "again", measure=True, install=True)["counts"] == {"unchanged": 1}
    record["description"] += " revised"
    write(tmp_path, src.name, record)
    updates = ingest.run([src], supplier, tmp_path / "update", measure=True, install=True)
    assert updates["counts"] == {"changed": 1} and part.read_bytes() == data
    assert updates["rows"][0]["changed_fields"] == ["description"]


def test_source_line_and_batch_isolation(tmp_path):
    src = tmp_path / "batch.csv"
    src.write_text("Stock Number,Kind,Description,Length (mm),Diameter (mm),Drawing URL,Checked\n"
                   "58-952,post,Steel post,50.8,12.7,https://www.edmundoptics.com/ViewDocument/prnt_58952.pdf,2026-12-31\n"
                   "58-953,post,Missing diameter,50.8,,,\n"
                   "../outside,post,Invalid identifier,20,10,,\n")
    out = tmp_path / "stage"
    result = ingest.run([src], "Edmund Optics", out)
    assert [r["status"] for r in result["rows"]] == ["changed", "review", "rejected"]
    assert [r["line"] for r in result["rows"]] == [2, 3, 4]
    assert result["rows"][0]["sha256"] == vendor.file_sha256(src)
    assert json.loads((out / "manifest.json").read_bytes()) == result
    with pytest.raises(FileExistsError):
        ingest.run([src], "Edmund Optics", out)


def test_duplicates_bad_frames_and_bad_glasses(tmp_path):
    r = copy.deepcopy(catalog.load_part("32-477"))
    bad = copy.deepcopy(catalog.load_part("32-479"))
    bad["optical"]["material"] = "Unknown glass"
    paths = [write(tmp_path, "r.yaml", r), write(tmp_path, "other.yaml", r), write(tmp_path, "bad.yaml", bad)]
    example = copy.deepcopy(catalog.load_part("32-481"))
    example["mechanical"]["step"]["x"] = [0, 0, 1]
    paths.append(write(tmp_path, "frame.yaml", example))
    result = ingest.run(paths, "Edmund Optics", tmp_path / "out")
    assert result["counts"] == {"rejected": 4}
    assert "orthogonal" in result["rows"][-1]["issues"][0]


def test_rejects_untrusted_provenance_and_no_overwrite(tmp_path):
    r = copy.deepcopy(catalog.load_part("32-477"))
    r["source"]["url"] = "https://edmundoptics.com.example.org"
    src = write(tmp_path, "candidate.yaml", r)
    assert ingest.run([src], "Edmund Optics", tmp_path / "bad")["counts"] == {"rejected": 1}
    with pytest.raises(ValueError, match="measure"):
        ingest.run([src], "Edmund Optics", tmp_path / "out", install=True)
    with pytest.raises(ValueError, match="live catalog"):
        ingest.run([src], "Edmund Optics", catalog.CATALOG_DIR / "proposed")


def test_missing_step_and_bfl_disagreement_stay_in_review(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path / "catalog")
    r = copy.deepcopy(catalog.load_part("32-477"))
    monkeypatch.setattr(catalog, "list_parts", lambda: [])
    monkeypatch.setattr(vendor, "has_body", lambda r: False)
    src = write(tmp_path, "candidate.yaml", r)
    assert ingest.run([src], r["vendor"], tmp_path / "a", measure=True)["counts"] == {"review": 1}
    monkeypatch.setattr(vendor, "has_body", lambda r: True)
    stored = r["mechanical"]["step"]["audit"]
    monkeypatch.setattr(audit, "measure_record", lambda r: stored)
    r["nominal"]["bfl"] += 5.
    write(tmp_path, src.name, r)
    result = ingest.run([src], r["vendor"], tmp_path / "b", measure=True)
    assert result["counts"] == {"review": 1}
    assert abs(result["rows"][0]["bfl_error_mm"]) > 4


def test_candidate_profile_before_install(monkeypatch):
    bd = pytest.importorskip("build123d")
    record = catalog.load_part("32-477")
    monkeypatch.setattr(catalog, "load_part", lambda *args: pytest.fail("candidate is not installed"))
    assert vendor._profile_errors(record, bd.Cylinder(12.5, 4.9)) == {}


def test_duplicate_yaml_keys_do_not_stop_batch(tmp_path):
    bad = tmp_path / "duplicate.yaml"
    bad.write_text("part_number: 32-477\npart_number: 32-479\n")
    good = write(tmp_path, "valid.yaml", catalog.load_part("32-477"))
    result = ingest.run([bad, good], "Edmund Optics", tmp_path / "stage")
    assert result["counts"] == {"rejected": 1, "unchanged": 1}
    assert "Duplicate YAML key" in result["rows"][0]["issues"]


@pytest.mark.parametrize("parts", [
    ("32-477", "13-787", "58-952", "58-978", "58-996"),
    ("LA1509-A", "KS1", "TR30/M", "PH30/M", "BA1S/M"),
])
def test_cached_hardware_batch_in_empty_catalog(tmp_path, monkeypatch, parts):
    """Exercise the real CAD reader without downloading files or writing to the checkout."""
    from optomech.parts.interfaces import with_threads

    pytest.importorskip("build123d")
    records = [with_threads(catalog.load_part(n)) for n in parts]
    if not all(vendor.has_body(r) for r in records):
        pytest.skip("needs local vendor files for this stack")
    inputs = [write(tmp_path, ingest.filename(r["part_number"]), r) for r in records]
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setattr(catalog, "CATALOG_DIR", root)
    catalog._records.cache_clear()
    try:
        for state in ("installed", "unchanged"):
            report = ingest.run(inputs, records[0]["vendor"], tmp_path / state, measure=True, install=True)
            assert report["counts"] == {state: len(parts)}, [
                (r["part_number"], r["issues"], r.get("dimensions")) for r in report["rows"] if r["status"] != state]
            assert {r["part_number"] for r in catalog.list_parts()} == set(parts)
    finally:
        catalog._records.cache_clear()


@pytest.mark.parametrize(("pn", "status", "dimensions"), [
    ("1060XP", "unchanged", "no_body"), ("PS991", "quarantined", "differs"),
    ("PDP90A", "quarantined", "not_measured"), ("AC254-050-C", "quarantined", "differs"),
    ("AC254-080-B", "quarantined", "differs"), ("AC254-125-A", "quarantined", "differs"),
    ("AC254-125-B", "quarantined", "differs"),
    ("LA1289", "prescription_only", "not_recorded"), ("LMR18/M", "unchanged", "agrees"),
    ("CH1A", "unchanged", "agrees"), ("BSH1/M", "unchanged", "agrees"),
])
def test_existing_specialized_decisions(tmp_path, pn, status, dimensions):
    path = catalog.record_path(pn)
    row, = ingest.run([path], "Thorlabs", tmp_path / "check")["rows"]
    assert (row["status"], row["dimensions"]) == (status, dimensions)
    assert not row["issues"]


def test_exclusion_does_not_suppress_revision_or_new_record(tmp_path, monkeypatch):
    record = copy.deepcopy(catalog.load_part("PS991"))
    src = write(tmp_path, "part.yaml", record)
    monkeypatch.setattr(vendor, "step_usable", lambda r: False)
    result = ingest.run([src], "Thorlabs", tmp_path / "missing", measure=True)
    assert result["counts"] == {"review": 1}
    record["mechanical"]["step"]["audit"]["sha256"] = "0"*64
    write(tmp_path, "part.yaml", record)
    assert ingest.run([src], "Thorlabs", tmp_path / "altered")["counts"] == {"review": 1}
    monkeypatch.setattr(catalog, "list_parts", lambda: [])
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path / "empty")
    write(tmp_path, "part.yaml", catalog.load_part("PS991"))
    assert ingest.run([src], "Thorlabs", tmp_path / "new", measure=True, install=True)["counts"] == {"review": 1}
    assert not (tmp_path / "empty").exists()


def test_thorlabs_dispositions_match_current_records():
    import csv

    path = Path(__file__).parents[2] / "docs/catalog/reports/thorlabs-step.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    parts = catalog.list_parts(vendor="Thorlabs")
    assert [r["Part"] for r in rows] == [p["part_number"] for p in parts]
    for row, record in zip(rows, parts, strict=True):
        assert row["Record digest"] == vendor.record_digest(record)
        assert row["Outcome"] == audit._dimensions(record, .05)["status"], row
        stored = audit.recorded(record)
        assert row["STEP SHA-256"] == (stored["sha256"] if stored else "")
        if row["Evidence"] == "STEP measurement":
            assert row["Compared fields"] and row["Outcome"] == "agrees"
        elif row["Evidence"] == "Excluded from CAD":
            assert row["Outcome"] in {"differs", "not_measured"}
            assert not vendor.has_body(record)


def test_objective_without_step_needs_independent_review(tmp_path, monkeypatch):
    record = catalog.load_part("46-403")
    src = write(tmp_path, "objective.yaml", record)
    root = tmp_path / "catalog"
    monkeypatch.setattr(catalog, "CATALOG_DIR", root)
    monkeypatch.setattr(catalog, "list_parts", lambda: [])
    result = ingest.run([src], "Edmund Optics", tmp_path / "stage", measure=True, install=True)
    assert result["counts"] == {"review": 1}
    assert "mechanical review" in result["rows"][0]["issues"][0]
    assert not list(root.rglob("*.yaml"))


@pytest.mark.parametrize("number", ["RMS4X", "RMS10X", "RMS20X", "RMS40X"])
def test_cached_objective_envelope(number):
    record = catalog.load_part(number)
    if not vendor.has_body(record):
        pytest.skip("Needs the objective barrel STEP")
    assert vendor.file_sha256(vendor.step_path(record)) == audit.recorded(record)["sha256"]
    box = vendor.load_body(record).bounding_box()
    assert tuple(box.center()) == pytest.approx((0, 0, 0), abs=.001)
    assert tuple(box.size) == pytest.approx((24, 24, record["mechanical"]["length"]), abs=.05)
