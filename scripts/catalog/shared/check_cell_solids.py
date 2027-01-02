"""Screen representative STEP shoulders and common solids. Local cache only."""

import csv
import sys
from functools import cache
from pathlib import Path

import build123d as bd
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut

from optomech.parts import audit, catalog, vendor


@cache
def body(pn):
    record = catalog.load_part(pn)
    lens = record["kind"] == "lens"
    expected = record["source"]["step_sha256"] if lens else audit.recorded(record)["sha256"]
    if lens:
        record = vendor.cell_record(record)
    if vendor.file_sha256(vendor.step_path(record)) != expected:
        raise ValueError(f"{pn}: revision changed")
    local = vendor.load_body(record)
    if lens:
        return max(local.solids(), key=lambda x: x.bounding_box().size.Z).rotate(bd.Axis.Y, 180)
    if record["kind"] == "mount":
        return max(local.solids(), key=lambda x: x.volume).rotate(bd.Axis.Y, -90)
    return local


def faces(s, z, sign):
    return [
        f
        for f in s.faces()
        if f.geom_type == bd.GeomType.PLANE
        and abs(f.center().Z - z) < 0.001
        and f.normal_at().Z * sign > 0.9999
        and f.area > 1
    ]


def volume(s):
    return sum(abs(x.volume) for x in bd.Compound(s).solids())


def check(male, female, seat, diameter, lo, hi):
    # The allowance is confined to the nominal threaded cylinder. A boss,
    # barrel or retaining ring outside this region must not intersect.
    gap = min(f.distance_to(g) for f in faces(male, seat, -1) for g in faces(female, seat, 1))
    op = BRepAlgoAPI_Common(male.wrapped, female.wrapped)
    if not op.IsDone():
        raise ValueError("STEP common failed")
    raw = volume(op.Shape())
    outside = 0.0
    if raw > 1e-6:
        tool = bd.Solid.make_cylinder(diameter / 2 + 0.001, hi - lo + 0.002, bd.Plane(origin=(0, 0, lo - 0.001)))
        cut = BRepAlgoAPI_Cut(op.Shape(), tool.wrapped)
        if not cut.IsDone():
            raise ValueError("STEP cut failed")
        outside = volume(cut.Shape())
    return [round(gap, 7), round(raw, 7), round(outside, 7)]


def run(root):
    pairs = list(csv.DictReader((root / "cell-mounts.csv").open()))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["male", "female", "gap_mm", "raw_common_mm3", "outside_thread_mm3"])
    seen = set()
    for row in pairs:
        lens, carrier, a = row["lens"], row["carrier"], row["adapter"]
        c = catalog.load_part(lens)["mechanical"]["cell"]
        female = a or carrier
        profile = (c["step_major"], c["male_first"], round(c["male_last"], 4), female)
        if profile not in seen:
            seen.add(profile)
            seat = float(row["shoulder_to_seat_mm"]) if a else float(row["carrier_seat_mm"])
            shifted = body(lens).translate((0, 0, seat + c["thread_start"]))
            writer.writerow(
                [
                    lens,
                    female,
                    *check(
                        shifted, body(female), seat, c["thread_diameter"], seat - (c["back"] - c["thread_start"]), seat
                    ),
                ]
            )
            sys.stdout.flush()
        if a and (a, carrier) not in seen:
            seen.add((a, carrier))
            m = catalog.load_part(a)["mechanical"]
            seat = float(row["carrier_seat_mm"])
            lo = seat + m["body_front_z"]
            writer.writerow(
                [
                    a,
                    carrier,
                    *check(
                        body(a).translate((0, 0, seat)),
                        body(carrier),
                        seat,
                        m["shank_diameter"],
                        lo,
                        lo + m["length"] - m["recess_depth"],
                    ),
                ]
            )
            sys.stdout.flush()


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3] / "docs/catalog/reports")
