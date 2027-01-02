"""Edmund family inventory tests using synthetic metadata, without network access."""
import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/catalog/edmund"))
try:
    import discover_edmund as edmund
finally:
    sys.path.pop(0)

FAMILY = "/f/example-double-convex-dcx-lenses/12004/"
GRID = """
<button onclick="ExportProductGridToExcel(12004, '', 'sample')"></button>
<table id="tableProducts">
<thead><tr><th id="specs_2"> EFL (mm) </th><th id="specs_1">&nbsp;Substrate&nbsp;</th>
<th id="specs_4">Coating</th></tr></thead>
<tbody>
<tr><td class="spect_2"><span class="clean-value">-30.00</span>-30.00</td>
<td class="spect_1"><span class="clean-value">A &amp; B</span><a href="/document/download/10">A &amp; B</a></td>
<td class="spect_4"><span class="clean-value">Uncoated</span>Other coating options</td>
<td><a href="/p/test-lens/42/">#32-012</a></td></tr>
<tr><td>25.4mm Dia x 125mm FL, Uncoated Meniscus Lens</td>
<td><a href="/p/mounted-test-lens/43/">#00-002</a></td></tr>
</tbody></table>
"""


def test_edmund_table():
    a, b = edmund.parse_grid(GRID, FAMILY, "2026-01-01")
    assert a["product_url"] == edmund.HOST + "/p/test-lens/42/"
    assert a["efl_mm"] == "-30.00" and a["seed"] and not a["mounted"]
    assert a["substrate"] == "A & B" and a["coating"] == "Uncoated"
    assert a["drawing_url"] == a["step_url"] == ""
    assert b["diameter_mm"] == "25.4" and b["efl_mm"] == "125"
    assert b["mounted"] and not b["seed"] and b["part_number"] == "00-002"


@pytest.mark.parametrize("bad", [
    GRID.replace("12004", "12345"), GRID.replace("#00-002", "#32-012"),
    GRID.replace("#00-002", "unrecognized"), GRID.replace("</table>", ""),
    GRID + '<link rel="next" href="?page=2">', "<html>request failed</html>",
])
def test_refuse_incomplete_inventory(bad):
    with pytest.raises(ValueError):
        edmund.parse_grid(bad, FAMILY, "2026-01-01")


def test_refresh_and_replay(tmp_path, monkeypatch):
    import io

    calls = []

    def response(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            return io.BytesIO(f'<a href="{FAMILY}"><img></a><a href="{FAMILY}">Sample</a>'.encode())
        if len(calls) == 2:
            return io.BytesIO(b"<script>ProductFamilyGrid(12004, 900, '', 'False')</script>")
        assert len(calls) == 3
        return io.BytesIO(GRID.encode())

    monkeypatch.setattr(edmund.urllib.request, "urlopen", response)
    monkeypatch.setattr(edmund.time, "sleep", lambda seconds: None)
    families = edmund.category_families(tmp_path, "/c/sample/42/")
    assert families == [FAMILY]
    fresh = edmund.discover(tmp_path, refresh=True, families=families)
    assert "productFamilyID=12004&schemaID=900" in calls[-1]
    assert fresh == edmund.discover(tmp_path, families=families)
    assert len(calls) == 3
    with pytest.raises(ValueError, match="Invalid Edmund"):
        edmund.discover(tmp_path, families=["https://untrusted.example/f/abc/123/"])


@pytest.mark.skipif(not (ROOT / "docs/discovery/edmund.csv").is_file(), reason="local Edmund inventory")
def test_edmund_inventory():
    with (ROOT / "docs/discovery/edmund.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len({r["part_number"] for r in rows}) == len(rows)
    assert {r["part_number"] for r in rows if r["seed"] == "True"} == edmund.SEED
    assert len(edmund.SEED) == 86
    assert {r["family_url"] for r in rows} == {edmund.HOST + path for path in edmund.FAMILIES}
    assert all(r["vendor"] == "Edmund Optics" and r["product_url"].startswith(edmund.HOST + "/p/") for r in rows)
