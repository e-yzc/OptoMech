"""catalog.record_path: the file a record was read from, out of the index the catalog's cached load keeps."""
import builtins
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
    old = catalog.record_path(numbers[0])
    (root / "other").mkdir()
    new = old.rename(root / "other" / old.name)
    assert catalog.record_path(numbers[0]) == new
    with pytest.raises(catalog.CatalogError, match="unknown part"):
        catalog.record_path("NO-SUCH-PART")
