"""Join extracted STEP dimensions, contact checks and reviewed drawing metadata by SKU."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

from optomech.mechanics.cells import contact
from optomech.parts import audit, catalog, vendor


def dimensions(v, rim):
    """All axial coordinates in the catalog run from the curved toward the plano face."""
    p = v["sign"] * v["origin"]
    t = v["t"]
    front, back = v["body"]
    a, b = v["ring"]
    seat = p + t / 2
    outer = max(d for d, *_ in v["housing"])
    start = max(x for d, x in v["seats"] if d > outer - 0.55)
    exit_bore = min(d for d, x in v["seats"] if abs(x - seat) < 0.0001)
    land = min(d for d, x in v["edges"] if abs(x - b) < 0.0001)
    bore = min(d for d, *_ in v["lands"])
    thread = max(d for d, *_ in v["lands"])
    depth = b - max(x for d, x in v["edges"] if d == bore)
    diameter = max(d for d, *_ in v["glass"])
    end = contact(v["r"], t, diameter - 2 * rim, bore, land, depth)
    shift = end - (b - p)
    return dict(
        front=front - p,
        back=back - p,
        diameter=outer,
        thread_start=start - p,
        thread_diameter=thread,
        exit_bore=exit_bore,
        seat=t / 2,
        ring_front=end - (b - a),
        ring_back=end,
        ring_bore=bore,
        ring_land=land,
        ring_bevel=depth,
        ring_shift=0.0 if abs(shift) < 1e-6 else shift,
    )


def compare(record, v, text, contacts):
    sku = record["part_number"]
    m, o, s = record["mechanical"], record["optical"], record["source"]
    c = m["cell"]
    expected = dimensions(v, m.get("flat_rim_width", 0.0))
    for key, value in expected.items():
        if not math.isclose(c[key], value, abs_tol=0.000002):
            raise ValueError(f"{sku}: inconsistent {key} {c[key]} vs {value}")
    if (
        audit.lens_tier(record) != "cell"
        or o["r1"] != v["r"]
        or o["thickness"] != v["t"]
        or m["diameter"] != max(d for d, *_ in v["glass"])
        or math.dist(v["offset"], s["step_origin"]) > 0.000002
        or s["step_axis"][v["axis"]] != v["sign"]
    ):
        raise ValueError(f"{sku}: changed evidence, optical parameters or datum")
    dims = [float(x) for x in re.findall(r"([0-9]+\.[0-9]+)\s*mm", text, re.I)]
    issues = []
    for name, x in [
        ("length", c["back"] - c["front"]),
        ("OD", c["diameter"]),
        ("exit", c["exit_bore"]),
        ("thread", c["back"] - c["thread_start"]),
    ]:
        if not any(abs(x - y) < 0.061 for y in dims):
            issues.append(name)
    if sku not in text:
        issues.append("drawing SKU")
    if sku.removesuffix("-ML") + " " not in text:
        issues.append("BOM")
    if m["cell_thread"] not in text:
        issues.append("thread type")
    if abs(c["ring_shift"]) > 0.001:
        issues.append("ring reset")
    if ", ".join(issues) != s.get("cell_review", ""):
        raise ValueError(f"{sku}: check drawing exceptions {issues}")
    return dict(
        sku=sku,
        thread=m["cell_thread"],
        **c,
        **contacts,
        review=", ".join(issues),
        drawing_sha256=s["drawing_sha256"],
        step_sha256=s["step_sha256"],
    )


def report(measurements, contacts, drawings, output):
    import pymupdf

    with measurements.open() as source:
        values = dict(map(json.loads, source))
    with contacts.open() as source:
        checks = {r.pop("sku"): r for r in csv.DictReader(source)}
    rows = []
    for record in catalog.list_parts(vendor="Thorlabs"):
        if "cell" not in record["mechanical"]:
            continue
        sku = record["part_number"]
        pdf = drawings / (sku + ".pdf")
        if vendor.file_sha256(pdf) != record["source"]["drawing_sha256"]:
            raise ValueError(f"{sku}: drawing revision changed")
        with pymupdf.open(pdf) as doc:
            text = " ".join(doc[0].get_text().split())
        rows.append(compare(record, values[sku], text, checks[sku]))
    with output.open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(float(r[key]) > 0.001 for r in rows for key in ("ring_gap_mm", "seat_gap_mm", "ring_overlap_mm3")):
        raise ValueError("Check contact exceptions in the report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "contacts", "drawings", "output"):
        parser.add_argument(name, type=Path)
    report(**vars(parser.parse_args()))
