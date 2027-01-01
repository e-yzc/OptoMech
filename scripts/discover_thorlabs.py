"""Discover Thorlabs lens families from the public product search, without fetching CAD or drawing files."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_QUERY = """query SearchProducts($query:String,$n:Int,$after:String){
    products(storeId:"Thorlabs-Website",userId:"Anonymous",currencyCode:"USD",cultureName:"en-US",
             first:$n,after:$after,query:$query,sort:"code:asc"){
        totalCount pageInfo{hasNextPage endCursor}
        items{code fallbackName slug descriptions{content} assets{name optiUrl}}
    }
}"""


def _request(term: str, cursor: str | None) -> dict:
    body = {"query": _QUERY, "variables": {"query": term, "n": 250, "after": cursor}}
    req = urllib.request.Request("https://www.thorlabs.com/graphql", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as exc:
            if (isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504)) or attempt == 3:
                raise
            time.sleep(2**(attempt+1))
    raise AssertionError


def _pages(cache: Path, term: str, refresh: bool):
    folder = cache / term
    cursor = None
    seen: set[str] = set()
    count = 0
    expected = None
    while True:
        filename = folder / f"{count}.json"
        if not refresh and not filename.is_file():
            raise ValueError(f"{term}: incomplete cache at {count}. Run with --refresh")
        if refresh:
            if count:
                time.sleep(.6)
            payload = _request(term, cursor)
            payload["checked"] = dt.datetime.now(dt.UTC).date().isoformat()
            payload["after"] = cursor
            fresh = True
        else:
            payload = json.loads(filename.read_text(encoding="utf8"))
            fresh = False
        if payload.get("errors") or payload.get("after") != cursor:
            raise ValueError(f"{term}: inconsistent product page {count} or GraphQL errors: {payload.get('errors')}")
        data = payload["data"]["products"]
        total = data["totalCount"]
        if expected is None:
            expected = total
        if total != expected:
            raise ValueError(f"{term}: product count changed, rerun with --refresh")
        items, info = data["items"], data["pageInfo"]
        if info["hasNextPage"]:
            cursor = info["endCursor"]
            if not items or not cursor or cursor in seen:
                raise ValueError(f"{term}: stalled pagination at {count}")
            seen.add(cursor)
        if fresh:
            folder.mkdir(parents=True, exist_ok=True)
            temp = filename.with_suffix(".tmp")
            temp.write_text(json.dumps(payload), encoding="utf8")
            temp.replace(filename)
        yield items, payload["checked"]
        count += len(items)
        if not info["hasNextPage"]:
            if count != total:
                raise ValueError(f"{term}: expected {total} results, received {count}")
            return


SNAPSHOT = Path(__file__).resolve().parents[1] / "docs/discovery/thorlabs.csv"
FIELDS = ("vendor", "part_number", "family", "product_url", "description", "drawing_url", "step_url",
          "mounted", "seed", "checked")


def _breadcrumbs(item: dict) -> list[str]:
    # The product search flattens breadcrumb pairs into a JSON description.
    # Match the branch by name, never by its position in the descriptions list.
    for entry in item.get("descriptions") or []:
        content = entry.get("content")
        if not content or not content.lstrip().startswith("[["):
            continue
        try:
            pairs = json.loads(content)
        except ValueError:
            continue
        if not isinstance(pairs, list) or not all(isinstance(p, list) and len(p) >= 2
                                                 and isinstance(p[0], str) for p in pairs):
            continue
        titles = [p[0] for p in pairs]
        if "Optical Lenses" in titles:
            return titles[:titles.index("Optical Lenses")]
    return []


def _family(path: list[str]) -> str:
    if not path:
        return ""
    branch = path[-1].casefold()
    name = " ".join(path).casefold()
    if branch == "spherical singlet lenses":
        for label, family in (("plano-convex", "plano_convex"), ("plano-concave", "plano_concave"),
                              ("bi-convex", "double_convex"), ("bi-concave", "double_concave"),
                              ("meniscus", "meniscus"), ("best form", "best_form"),
                              ("hemispherical", "hemispherical")):
            if label in name:
                return family
        return "spherical_singlet"
    if "fresnel" in name:
        return "fresnel"
    for label, family in (("cylindrical", "cylindrical"), ("aspheric", "asphere"),
                          ("achromatic", "achromat"), ("air-spaced doublets", "air_spaced_doublet"),
                          ("axicons", "axicon"), ("powell", "powell"), ("microlens array", "microlens_array"),
                          ("tunable lenses", "tunable")):
        if label in branch:
            return family
    return ""


def _asset(item: dict, extensions: tuple[str, ...]) -> str:
    # Other PDFs include manuals, coatings and data sheets. Only link a
    # uniquely identified mechanical drawing, or an unambiguous STEP asset.
    matches = {}
    for asset in item.get("assets") or []:
        name = (asset.get("name") or "").lower()
        url = (asset.get("optiUrl") or "").split("?")[0]
        if name.endswith(extensions) and url.startswith("https://media.thorlabs.com/"):
            matches[url] = name
    standard = [url for url, name in matches.items() if name.rsplit(".", 1)[0].endswith("-e0w")]
    if len(standard) == 1:
        return standard[0]
    if ".pdf" not in extensions and len(matches) == 1:
        return next(iter(matches))
    return ""


def _row(item: dict, checked: str, seeds: set[str]) -> dict | None:
    path = _breadcrumbs(item)
    family = _family(path)
    if not family:
        return None
    code = item["code"]
    title = " ".join(html.unescape(re.sub("<[^>]*>", " ", item["fallbackName"])).split())
    # Some product families include empty threaded cells and dedicated adapters.
    if re.search(r"\b(adapter|cell|kit|driver|controller|holder|spanner)\b|\bmount for\b", title, re.I):
        return None
    mounted = bool(re.search(r"\bmounted\b|\bthreaded\b|\bmount\b", title + " " + path[0], re.I)
                   or code.endswith("-ML") or family == "tunable")
    return dict(vendor="Thorlabs", part_number=code, family=family,
                product_url="https://www.thorlabs.com/item/" + urllib.parse.quote(item["slug"], safe=""),
                description=title, drawing_url=_asset(item, (".pdf",)), step_url=_asset(item, (".step", ".stp")),
                mounted=mounted, seed=code in seeds, checked=checked)


def _snapshot() -> list[dict]:
    if not SNAPSHOT.is_file():
        return []
    with SNAPSHOT.open(encoding="utf8", newline="") as source:
        rows = list(csv.DictReader(source))
    for row in rows:
        for key in ("seed", "mounted"):
            row[key] = {"true": True, "false": False}[row[key].casefold()]
    return rows


def discover(cache: Path, *, refresh: bool = False) -> list[dict]:
    """Replay the normalized snapshot offline, or scan the full sorted product search with --refresh.

    Pass a cache containing products/Lens/0.json to reprocess previously saved pages.
    No drawings, prescription files or STEP bodies are requested.
    """
    previous = _snapshot()
    folder = cache / "products"
    if not refresh and not (folder / "Lens/0.json").is_file():
        if not previous:
            raise ValueError("No Thorlabs snapshot or cache. Run with --refresh to retrieve product metadata.")
        return previous
    seeds = {row["part_number"] for row in previous if row["seed"]}
    found = {}
    codes = set()
    for page, date in _pages(folder, "Lens", refresh):
        for item in page:
            code = item["code"]
            if code in codes:
                raise ValueError(f"Repeated Thorlabs SKU {code} in sorted search. Retry with --refresh.")
            codes.add(code)
            if row := _row(item, date, seeds):
                found[code] = row
    if not found:
        raise ValueError("No lens families recognized in Thorlabs metadata. Check the product taxonomy.")
    if missing := seeds - found.keys():
        raise ValueError(f"Thorlabs search omitted prior seed SKUs. Review before replacing snapshot: {sorted(missing)}")
    return [found[key] for key in sorted(found)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("build/tl-discovery"))
    parser.add_argument("--refresh", action="store_true", help="Query the public product index and cache metadata pages")
    parser.add_argument("--output", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    rows = discover(args.cache, refresh=args.refresh)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} Thorlabs lenses, {sum(row['seed'] for row in rows)} original items")


if __name__ == "__main__":
    main()
