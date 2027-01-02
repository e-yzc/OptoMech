"""Inventory Edmund Optics family grids. This command downloads HTML metadata only.

The vendor renders the entire unfiltered product table before client-side pagination.
A family URL can be copied from an Edmund category page, e.g. /f/meniscus-lenses/40150/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import time
import urllib.error
import urllib.request
from html import unescape
from pathlib import Path

HOST = "https://www.edmundoptics.eu"
FIELDS = ("vendor", "part_number", "family", "product_url", "description", "drawing_url", "step_url",
          "mounted", "seed", "checked", "family_url", "diameter_mm", "efl_mm", "bfl_mm", "substrate", "coating")
# The initial inventory is fixed so future product launches won't move the baseline.
SEED = frozenset("""
32-012 32-014 32-016 32-018 32-020 32-021 32-022 32-023 32-489 32-624 32-626 32-705 32-707 32-709
32-711 32-717 32-867 32-869 32-871 32-873 32-875 32-877 32-879 32-938 32-964 32-966 32-968 32-978
32-980 32-982 33-388 33-394 33-406 33-412 33-419 45-087 45-099 45-101 45-129 45-131 45-133 45-155
45-157 45-159 45-161 45-163 45-165 45-167 45-169 45-171 45-176 45-185 45-290 45-292 45-294 45-296
63-530 63-531 63-532 63-533 63-534 63-535 63-536 63-537 63-538 63-539 63-540 63-541 63-542 63-543
63-544 63-545 63-546 63-547 63-550 63-551 63-552 63-553 63-554 63-555 63-556 63-557 63-558 63-559
63-560 63-561
""".split())
# These are family entry points, never lists of products to request.
FAMILIES = (
    "/f/uncoated-double-convex-dcx-lenses/12004/",
    "/f/uncoated-plano-convex-pcx-lenses/12002/",
    "/f/uncoated-plano-poncave-pcv-lenses/12263/",
    "/f/uncoated-double-concave-dcv-lenses/12020/",
    "/f/meniscus-lenses/40150/",
    "/f/uv-fused-silica-plano-convex-pcx-lenses/12410/",
    "/f/uv-fused-silica-double-convex-dcx-lenses/12412/",
    "/f/uv-fused-silica-plano-concave-pcv-lenses/12414/",
    "/f/uv-fused-silica-double-concave-dcv-lenses/12416/",
    "/f/mgfsub2sub-coated-achromatic-lenses/12006/",
    "/f/imaging-grade-pcx-cylinder-lenses/32964/",
    "/f/imaging-grade-pcv-cylinder-lenses/33141/",
    "/f/germanium-plano-convex-pcx-lenses/14233/",
    "/f/germanium-infrared-ir-aspheric-lenses/14180/",
    "/f/silicon-aspheric-lenses/14930/",
    "/f/calcium-fluoride-plano-convex-pcx-lenses-9e3e8f92/14808/",
    "/f/mgfsub2sub-coated-negative-achromatic-lenses/12271/",
    "/f/vis-0-coated-achromatic-lenses/13135/",
    "/f/vis-nir-coated-achromatic-lenses/13536/",
    "/f/mgfsub2sub-coated-plano-convex-pcx-lenses/13462/",
    "/f/vis-0-coated-plano-convex-pcx-lenses/12964/",
)


def _family(path: str) -> str:
    for term, family in (("cylinder", "cylindrical"), ("achromat", "achromat"), ("aspher", "asphere"),
                         ("meniscus", "meniscus"), ("-dcx-", "double_convex"), ("-dcv-", "double_concave"),
                         ("-pcx-", "plano_convex"), ("-pcv-", "plano_concave")):
        if term in path.lower():
            return family
    return path.split("/")[2].replace("-", "_")


def _clean(value: str) -> str:
    return " ".join(unescape(re.sub(r"<[^>]+>", "", value)).split())


def parse_grid(grid: str, path: str, checked: str) -> list[dict]:
    """Read labeled columns rather than inferring dimensions from a URL slug."""
    table = re.search(r'<table\b[^>]*id="tableProducts"[^>]*>(.*?)</table>', grid, re.S)
    exported = re.search(r"ExportProductGridToExcel\((\d+),", grid)
    if exported and exported[1] != path.strip("/").split("/")[-1]:
        raise ValueError(f"{path}: unexpected grid family")
    if not table or re.search(r'rel="next"', grid):
        raise ValueError(f"{path}: incomplete table or unexpected server-side pagination")
    names = {"Dia. (mm)": "diameter_mm", "EFL (mm)": "efl_mm", "BFL (mm)": "bfl_mm",
             "Substrate": "substrate", "Coating": "coating"}
    headers = {n: names.get(_clean(label)) for n, label in
               re.findall(r'<th\b[^>]*id="specs_(\d+)"[^>]*>(.*?)</th>', table[1], re.S)}
    rows = []
    for tr in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table[1], re.S):
        if "<td" not in tr:
            continue
        match = re.search(r'<a\b[^>]*href="(/p/[^"]+/\d+/?)"[^>]*>\s*#([\w.-]+)\s*</a>', tr)
        if not match:
            raise ValueError(f"{path}: product without a recognized stock number or link")
        url, sku = match.groups()
        specs = {}
        for n, v in re.findall(r'<td\b[^>]*class="spect_(\d+)"[^>]*>(.*?)</td>', tr, re.S):
            key = headers.get(n)
            if key:
                clean = re.search(r'<span class="clean-value"[^>]*>(.*?)</span>', v, re.S)
                value = _clean(clean[1] if clean else v)
                if not key.endswith("_mm") or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
                    specs[key] = value
        title = re.search(r"<td>([^<]+)</td>", tr)
        family = _family(path)
        if title:
            desc = _clean(title[1])
            # Some families provide a title in place of the specification columns.
            pair = re.match(r"([\d.]+)mm Dia x (-?[\d.]+)mm FL,", desc)
            if pair:
                specs.setdefault("diameter_mm", pair[1])
                specs.setdefault("efl_mm", pair[2])
            if "Uncoated" in desc:
                specs.setdefault("coating", "Uncoated")
        else:
            terms = [family.replace("_", " ") + " lens"]
            if "diameter_mm" in specs:
                terms.append(f"{specs['diameter_mm']} mm diameter")
            if "efl_mm" in specs:
                terms.append(f"{specs['efl_mm']} mm EFL")
            terms.extend(specs[k] for k in ("substrate", "coating") if specs.get(k))
            desc = ", ".join(terms)
        rows.append(dict(vendor="Edmund Optics", part_number=sku, family=family, product_url=HOST + url,
                         description=desc, drawing_url="", step_url="", mounted="-mounted-" in url or "/mounted-" in url,
                         seed=sku in SEED, checked=checked, family_url=HOST + path, **specs))
    if not rows or len(rows) != len({r["part_number"] for r in rows}):
        raise ValueError(f"{path}: empty family or duplicate stock number")
    return rows


def _page(cache: Path, filename: str, path: str, refresh: bool) -> tuple[str, str]:
    target = cache / filename
    if refresh or not target.exists():
        time.sleep(.7)
        req = urllib.request.Request(HOST + path, headers={"User-Agent": "OptoMech lens catalog discovery"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=60) as response:
                    data = response.read().decode("utf8")
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 2 or isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2**(attempt+1))
        if not ("ProductFamilyGrid(" in data or 'id="tableProducts"' in data or
                path.startswith("/c/") and 'href="/f/' in data):
            raise ValueError(f"{path}: expected Edmund family metadata")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf8")
        tmp.replace(target)
    date = dt.datetime.fromtimestamp(target.stat().st_mtime, dt.UTC).date().isoformat()
    return target.read_text(encoding="utf8"), date


def category_families(cache: Path, category: str, *, refresh=False) -> list[str]:
    """Collect the direct family links of a leaf category, collapsing image/title links."""
    path = category.removeprefix(HOST)
    match = re.fullmatch(r"/c/[a-zA-Z0-9_-]+/(\d+)/?", path)
    if not match:
        raise ValueError(f"Invalid Edmund category path: {category}")
    page, _ = _page(cache, f"category-{match[1]}.html", path, refresh)
    paths = {}
    for family, number in re.findall(r'href="(/f/[a-zA-Z0-9_-]+/(\d+)/?)"', page):
        paths.setdefault(number, family)
    if not paths or 'rel="next"' in page:
        raise ValueError(f"{path}: expected one complete leaf category")
    return list(paths.values())


def discover(cache: Path, *, refresh=False, families=FAMILIES) -> list[dict]:
    records = {}
    for raw in families:
        path = raw.removeprefix(HOST)
        family = re.fullmatch(r"/f/[a-zA-Z0-9_-]+/(\d+)/?", path)
        if not family:
            raise ValueError(f"Invalid Edmund family path: {raw}")
        number = family[1]
        page, _ = _page(cache, f"{number}.html", path, refresh)
        call = re.search(r"ProductFamilyGrid\((\d+),\s*(\d+)", page)
        if not call or call[1] != number:
            raise ValueError(f"{path}: family number mismatch or missing schema")
        url = (f"/Catalog/ProductFamily/_ProductGrid/?productFamilyID={number}&schemaID={call[2]}"
               "&previewCode=&IsPreviewMode=False&resetCache=true&filterSelections=")
        grid, checked = _page(cache, f"{number}-grid.html", url, refresh)
        for row in parse_grid(grid, path, checked):
            previous = records.setdefault(row["part_number"], row)
            if previous["product_url"] != row["product_url"]:
                raise ValueError(f"{row['part_number']}: conflicting links between families")
    return sorted(records.values(), key=lambda row: row["part_number"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/eo_discovery"))
    parser.add_argument("--output", type=Path, default=Path("docs/discovery/edmund.csv"))
    parser.add_argument("--family", action="append", help="Edmund /f/.../number/ path, repeatable")
    parser.add_argument("--category", action="append", help="leaf category /c/.../number/ path, repeatable")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    selected = args.family or []
    for category in args.category or []:
        selected.extend(category_families(args.cache, category, refresh=args.refresh))
    if selected and args.output == parser.get_default("output"):
        parser.error("Provide --output for a custom inventory to avoid replacing the full census.")
    found = discover(args.cache, refresh=args.refresh, families=dict.fromkeys(selected) or FAMILIES)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(found)
    print(f"{len(found)} distinct Edmund stock numbers")
