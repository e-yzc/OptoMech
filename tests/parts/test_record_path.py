"""catalog.record_path: the file a record was read from, out of the index the catalog's cached load keeps."""
import builtins
import datetime
import os
import shutil
from pathlib import Path

import pytest
import yaml

from optomech.parts import catalog


@pytest.fixture
def small_catalog(tmp_path, monkeypatch):
    """Two generated records in a catalog of their own; the real catalog's cache is dropped before and after."""
    files = sorted((catalog.CATALOG_DIR / "generic").glob("*.yaml"))[:2]
    (tmp_path / "generic").mkdir()
    for f in files:
        shutil.copy(f, tmp_path / "generic" / f.name)
    monkeypatch.setattr(catalog, "CATALOG_DIR", tmp_path)
    catalog._records.cache_clear()
    yield tmp_path, [yaml.safe_load(f.read_text(encoding="utf-8"))["part_number"] for f in files]
    catalog._records.cache_clear()


def test_a_lookup_opens_no_file(small_catalog, monkeypatch):
    root, numbers = small_catalog
    catalog._records()

    def no_reading(*args, **kwargs):
        raise AssertionError("record_path read a file")

    monkeypatch.setattr(builtins, "open", no_reading)
    monkeypatch.setattr(Path, "read_text", no_reading)
    assert [catalog.record_path(n.lower()) for n in numbers] == sorted((root / "generic").glob("*.yaml"))


def test_a_moved_record_is_found_where_it_went(small_catalog):
    root, numbers = small_catalog
    (root / "snapshot.json").write_bytes(catalog.snapshot_bytes())
    old = catalog.record_path(numbers[0])
    (root / "other").mkdir()
    new = old.rename(root / "other" / old.name)
    assert catalog.record_path(numbers[0]) == new
    with pytest.raises(catalog.CatalogError, match="unknown part"):
        catalog.record_path("NO-SUCH-PART")


def test_packaged_snapshot_round_trip_and_source_edits(small_catalog, monkeypatch):
    root, _ = small_catalog
    path = root / "generic" / "fixture.yaml"
    path.write_text("""part_number: fixture
vendor: test
description: snapshot fixture
kind: post
mechanical: {length: 12, diameter: 1}
source: {checked: 2025-01-01, bound: .inf}
""")
    (root / "snapshot.json").write_bytes(catalog.snapshot_bytes())
    with monkeypatch.context() as m:
        m.setattr(yaml, "load", lambda *a, **kw: pytest.fail("parsed YAML on snapshot hit"))
        assert catalog.load_part("fixture")["source"] == {"checked": datetime.date(2025, 1, 1), "bound": float("inf")}
        assert catalog.record_path("fixture") == path
        assert catalog.list_parts("post", "TEST") == [catalog.load_part("fixture")]
        assert list(catalog._records()._decoded) == ["FIXTURE"]
    before = path.stat()
    path.write_text(path.read_text().replace("length: 12", "length: 13"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    catalog._records.cache_clear()
    assert catalog.load_part("fixture")["mechanical"]["length"] == 13
    shutil.copy(path, path.with_name("duplicate.yaml"))
    with pytest.raises(catalog.CatalogError, match="already used"):
        catalog.snapshot_bytes()


def test_checkout_recovers_from_a_corrupt_or_unwritable_cache(small_catalog, monkeypatch):
    root, numbers = small_catalog
    checkout = root / "checkout"
    directory = checkout / "optomech" / "parts" / "catalog"
    shutil.copytree(root / "generic", directory / "generic")
    monkeypatch.setattr(catalog, "__file__", str(directory.parent / "catalog.py"))
    monkeypatch.setattr(catalog, "CATALOG_DIR", directory)
    (checkout / "pyproject.toml").touch()
    original = catalog.load_part(numbers[0])
    cache, = (checkout / ".cache").iterdir()
    # Damaged data in an unrequested part must invalidate the entire index.
    clean = cache.read_bytes()
    cache.write_bytes(clean[:-3] + b"!" + clean[-2:])
    catalog._records.cache_clear()
    assert catalog.load_part(numbers[0]) == original
    assert cache.read_bytes() == clean
    (checkout / ".cache").rename(checkout / "old")
    (checkout / ".cache").touch()
    catalog._records.cache_clear()
    assert catalog.load_part(numbers[0]) == original
