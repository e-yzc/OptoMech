"""Offline replay and pagination invariants for Thorlabs product metadata."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts/catalog/thorlabs"))
try:
    import discover_thorlabs as tl
finally:
    sys.path.pop(0)


def product(code, title="Plano-Convex Lens", group="Spherical Singlet Lenses"):
    titles = ("N-BK7 Plano-Convex Lenses", group, "Optical Lenses")
    return dict(code=code, slug=code, fallbackName=title,
                descriptions=[{"content": None}, {"content": json.dumps([[t, "/"] for t in titles])}],
                assets=[dict(name="manual.pdf", optiUrl="https://media.thorlabs.com/manual.pdf"),
                        dict(name="item-E0W.pdf", optiUrl="https://media.thorlabs.com/item.pdf?version=2"),
                        dict(name="item-E0W.step", optiUrl="https://media.thorlabs.com/item.step")])


def page(items, total=2, more=False):
    return {"data": {"products": {"items": items, "totalCount": total,
                                   "pageInfo": {"hasNextPage": more, "endCursor": "next"}}}}


def test_discovery_refresh_and_offline_replay(monkeypatch, tmp_path):
    monkeypatch.setattr(tl, "SNAPSHOT", tmp_path / "snapshot.csv")
    monkeypatch.setattr(tl.time, "sleep", lambda _: None)
    with tl.SNAPSHOT.open("w", newline="") as f:
        writer = csv.DictWriter(f, tl.FIELDS)
        writer.writeheader()
        writer.writerow({"part_number": "LA1050", "seed": True, "mounted": False})
    calls = []

    def request(term, cursor):
        calls.append((term, cursor))
        if cursor is None:
            return page([product("LA1050", "<p>UnMounted Lens &#216;2&quot;</p>"),
                         product("cell", "Mounting Cell for LA1050")], total=3, more=True)
        return page([product("LA1050-ML", "Mounted Lens")], total=3)

    monkeypatch.setattr(tl, "_request", request)
    rows = tl.discover(tmp_path, refresh=True)
    assert tl.discover(tmp_path) == rows
    assert calls == [("Lens", None), ("Lens", "next")]
    original, mounted = rows
    assert original["seed"] and not original["mounted"]
    assert original["family"] == "plano_convex"
    assert original["description"] == 'UnMounted Lens Ø2"'
    assert original["drawing_url"] == "https://media.thorlabs.com/item.pdf"
    assert original["step_url"] == "https://media.thorlabs.com/item.step"
    assert mounted["mounted"] and not mounted["seed"]


@pytest.mark.parametrize("data,reason", [
    (page([product("one")]), "expected 2"),
    (page([product("one"), product("one")]), "Repeated"),
    (page([], more=True), "stalled"),
    ({"errors": [{"message": "Server error"}]}, "GraphQL"),
])
def test_incomplete_or_duplicate_products(monkeypatch, tmp_path, data, reason):
    monkeypatch.setattr(tl, "_request", lambda *args: data)
    monkeypatch.setattr(tl, "SNAPSHOT", tmp_path / "missing.csv")
    with pytest.raises(ValueError, match=reason):
        tl.discover(tmp_path, refresh=True)


@pytest.mark.skipif(not tl.SNAPSHOT.is_file(), reason="local Thorlabs inventory")
def test_snapshot_covers_seeds_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(tl, "_request", lambda *args: pytest.fail("offline replay should not request metadata"))
    rows = tl.discover(tmp_path)
    assert len(rows) == len({row["part_number"] for row in rows})
    seeds = [row for row in rows if row["seed"]]
    assert len(seeds) == 202
    # These 22 original families use -ML for mounted optics. Other families differ.
    assert sum(row["mounted"] for row in seeds) == 91
    assert all(row["mounted"] == row["part_number"].endswith("-ML") for row in seeds)
    assert {row["part_number"] for row in rows if row["seed"]} >= {"LA1050", "LC1093-C", "LA1725-ML"}
    assert {row["family"] for row in rows} >= {
        "plano_convex", "plano_concave", "double_convex", "double_concave", "meniscus", "achromat",
        "asphere", "cylindrical"}
    assert all(row["vendor"] == "Thorlabs" and row["product_url"].startswith("https://www.thorlabs.com/")
               for row in rows)
