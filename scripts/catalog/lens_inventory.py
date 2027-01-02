"""Reconcile family snapshots with the live catalog and optional cached ring-seat checks.

Offline by default. --refresh retrieves public product metadata only.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from optomech.parts import audit, catalog, vendor

DATA = Path(__file__).resolve().parents[2] / "docs/discovery"
FILES = {"Edmund Optics": "edmund", "Thorlabs": "thorlabs"}
FIELDS = ("vendor", "part_number", "family", "initial_gap", "installed", "tier", "verified_mounts",
          "geometry_from", "cell_thread", "next_check", "product_url")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def identity(row):
    return row["vendor"], row["part_number"].casefold()


def verify_pair(number, mount):
    """A ring-seat check is specific to two audited revisions in one orientation."""
    if __package__:
        from .edmund.check_edmund_step import check
    else:
        from edmund.check_edmund_step import check
    from optomech.mechanics.stacks import holders
    from optomech.scene import _build_element

    lens, carrier = catalog.load_part(number, "lens"), catalog.load_part(mount, "mount")
    if "ring_thickness" not in carrier["mechanical"]:
        raise ValueError("This check requires an adjustable retaining ring with a measured seat")
    el = _build_element(dict(name="L", part=number, position=[0, 0, 75], axis=[1, 0, 0]))
    if carrier["part_number"] not in holders(el):
        raise ValueError(f"{mount} does not hold {number}")
    receipt = {"lens": lens["part_number"], "mount": carrier["part_number"], "flip": False}
    for key, record in (("lens", lens), ("mount", carrier)):
        result = audit._dimensions(record, .05)
        if result["status"] != "agrees" or not vendor.has_body(record):
            raise ValueError(f"{record['part_number']} requires a cached, matching STEP audit")
        receipt[key + "_digest"] = result["record_digest"]
        receipt[key + "_sha256"] = result["recorded"]["sha256"]
    # check() additionally checks each vendor file against its recorded hash.
    row = check(receipt["lens"], receipt["mount"])
    receipt.update(shoulder_gap_mm=row[9], ring_gap_mm=row[10], protrusion_mm=row[11],
                   intersection_mm3=row[7], result=row[12])
    return receipt


def current_pairs(receipts, installed):
    """Invalidate prior pair checks when either part or STEP revision changes."""
    accepted = defaultdict(set)
    for pair in receipts:
        if pair["result"] != "Clear" or pair["flip"] is not False:
            continue
        for key in ("lens", "mount"):
            record = installed.get(pair[key].casefold())
            stored = audit.recorded(record) if record else None
            if (not stored or stored["stale"] or stored["status"] != "agrees"
                    or stored["sha256"] != pair[key + "_sha256"] or stored["record"] != pair[key + "_digest"]):
                break
        else:
            accepted[pair["lens"].casefold()].add(pair["mount"])
    return accepted


def reconcile(products, initial, records, receipts=(), issues=None):
    installed = {r["part_number"].casefold(): r for r in records}
    pairs = current_pairs(receipts, installed)
    pending = issues or {}
    seen = set()
    for item in sorted(products, key=lambda r: (identity(r) not in initial, identity(r))):
        key = identity(item)
        if key in seen:
            raise ValueError(f"Duplicate SKU in snapshot: {key}")
        seen.add(key)
        record = installed.get(key[1])
        matches = bool(record and record["vendor"] == key[0] and record["kind"] == "lens")
        mounts = sorted(pairs[key[1]]) if matches else []
        geometry_from, cell = "", ""
        if matches:
            geometry_from = " | ".join(record["source"].get("geometry_from", ()))
            cell = record["mechanical"].get("cell_thread", "")
            tier = audit.lens_tier(record)
            if tier == "step" and mounts:
                tier = "assembly"
            action = {"assembly": "confirm aperture, retention and application tolerances",
                      "step": "verify specific mount", "drawing": "measure STEP",
                      "prescription": "check drawing and STEP"}.get(tier, "review existing evidence")
            if tier == "cell":
                action = record["source"].get("cell_review", "verify external threaded support")
            elif cell:
                action = "verify target prescription and threaded cell geometry"
            elif geometry_from:
                action = "verify inferred geometry against target drawing"
            elif "edge_thickness" in record.get("nominal", {}):
                action = "resolve edge thickness discrepancy before mounting"
        elif record:
            tier, action = "review", "catalog identifier collision"
        elif key in pending:
            tier, action = "review", pending[key]
        else:
            tier = "discovered"
            action = ("verify mounted cell and optical prescription"
                      if str(item["mounted"]).lower() == "true" else "source optical prescription")
        yield dict(vendor=item["vendor"], part_number=item["part_number"], family=item["family"],
                   initial_gap=key in initial, installed=matches, tier=tier, verified_mounts=" | ".join(mounts),
                   geometry_from=geometry_from, cell_thread=cell, next_check=action, product_url=item["product_url"])
    if initial - seen:
        raise ValueError(f"Snapshot omitted initial SKUs: {sorted(initial - seen)}")


def run(output, *, snapshots=DATA, refresh=False, cache=Path("build/lens-discovery"),
        manifests=(), pairs=(), previous=()):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    baseline = DATA / "initial.csv"
    initial = {identity(r) for r in read_csv(baseline)} if baseline.is_file() else set()
    products = []
    for supplier, short in FILES.items():
        if refresh:
            if __package__:
                from .edmund import discover_edmund
                from .thorlabs import discover_thorlabs
            else:
                from edmund import discover_edmund
                from thorlabs import discover_thorlabs
            provider = discover_edmund if short == "edmund" else discover_thorlabs
            rows = provider.discover(cache / short, refresh=True)
        else:
            path = snapshots / (short + ".csv")
            if not path.is_file():
                raise ValueError(f"Missing {path}. Supply local --snapshots or use --refresh.")
            rows = read_csv(path)
        if not rows or any(row["vendor"] != supplier for row in rows):
            raise ValueError(f"Missing or mismatched snapshot for {supplier}")
        products.extend(rows)
    queue = snapshots / "review.csv"
    if not queue.is_file():
        queue = DATA / "review.csv"
    pending = {identity(r): r for r in read_csv(queue)} if queue.is_file() else {}
    for path in manifests:
        report = json.loads(path.read_text())
        for row in report["rows"]:
            if row.get("part_number"):
                key = report["vendor"], row["part_number"].casefold()
                if row["issues"]:
                    pending[key] = dict(vendor=report["vendor"], part_number=row["part_number"],
                                        bfl_error_mm=row.get("bfl_error_mm", ""),
                                        bfl_tolerance_mm=row.get("bfl_tolerance_mm", ""),
                                        issue=" | ".join(row["issues"]))
                else:
                    pending.pop(key, None)
    issues = {key: row["issue"] for key, row in pending.items()}
    receipts = {(p["lens"], p["mount"]): p for p in previous}
    for number, mount in pairs:
        pair = verify_pair(number, mount)
        receipts[pair["lens"], pair["mount"]] = pair
    records = catalog.list_parts()
    rows = list(reconcile(products, initial, records, receipts.values(), issues))
    stats = {}
    for supplier in FILES:
        subset = [r for r in rows if r["vendor"] == supplier]
        stats[supplier] = {"products": len(subset), "installed": sum(r["installed"] for r in subset),
                           "inferred": sum(bool(r["geometry_from"]) for r in subset),
                           "glass_only_cells": sum(bool(r["cell_thread"]) and r["tier"] != "cell" for r in subset), "initial": Counter(r["tier"] for r in subset if r["initial_gap"]),
                           "tiers": Counter(r["tier"] for r in subset), "families": Counter(r["family"] for r in subset)}
    output.mkdir(parents=True)
    if refresh:
        for supplier, short in FILES.items():
            fresh = [r for r in products if r["vendor"] == supplier]
            write_csv(output / (short + ".csv"), fresh, list(dict.fromkeys(k for r in fresh for k in r)))
    write_csv(output / "inventory.csv", rows, FIELDS)
    unresolved = sorted(identity(row) for row in rows if not row["installed"] and identity(row) in pending)
    write_csv(output / "review.csv", (pending[key] for key in unresolved),
              ("vendor", "part_number", "bfl_error_mm", "bfl_tolerance_mm", "issue"))
    write_csv(output / "initial-status.csv", (r for r in rows if r["initial_gap"]), FIELDS)
    for name, data in (("summary", stats), ("assemblies", list(receipts.values()))):
        (output / (name + ".json")).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=Path("build/lens-discovery"))
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--pair", nargs=2, metavar=("LENS", "MOUNT"), action="append", default=[])
    parser.add_argument("--assemblies", type=Path, default=DATA / "assemblies.json")
    args = parser.parse_args()
    previous = json.loads(args.assemblies.read_text()) if args.assemblies.is_file() else []
    print(json.dumps(run(args.output, snapshots=args.snapshots, cache=args.cache, refresh=args.refresh,
                         manifests=args.manifest, pairs=args.pair, previous=previous), indent=2))


if __name__ == "__main__":
    main()
