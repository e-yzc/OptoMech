"""Compare seated lenses to cached vendor mount solids, without fetching vendor data."""

import csv
import sys
from functools import cache

import build123d as bd
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

from optomech.mechanics import cad
from optomech.mechanics.stacks import _mount_offsets, lens_contacts
from optomech.parts import catalog, vendor
from optomech.scene import _build_element


@cache
def body(number):
    record = catalog.load_part(number)
    path = vendor.step_path(record)
    if not vendor.has_body(record) or vendor.file_sha256(path) != record["mechanical"]["step"]["audit"]["sha256"]:
        raise ValueError(f"Expected audited STEP for {number}")
    return vendor.load_body(record)


@cache
def lens(number):
    el = _build_element(dict(name="L", part=number, position=[0, 0, 0], axis=[1, 0, 0]))
    if vendor.has_body(catalog.load_part(number)):
        return el, body(number).rotate(bd.Axis.Y, 90), "STEP"
    return el, cad.optic_solid(el), "Prescription"


@cache
def static_pieces(mount, radius):
    m = catalog.load_part(mount)["mechanical"]
    local = body(mount)
    if "radial_screw" in m:
        local = cad.seat_radial_screw(local, m, radius)
    return [(piece, piece.bounding_box()) for piece in local.solids()]


def check(number, mount):
    el, shape, source = lens(number)
    m = catalog.load_part(mount)["mechanical"]
    offset, post = _mount_offsets(el, m)
    face = None
    local = body(mount)
    if "ring_thickness" in m:
        face = lens_contacts(el, m)[1] - offset
        local = cad.seated_mount(local, m, face, vendor_body=True)
    glass = shape.translate((-offset, 0, 0))
    total = 0.
    note = ""
    gap = float("inf")
    bounds = glass.bounding_box()
    pieces = static_pieces(mount, el.outer_radius) if face is None else [(s, s.bounding_box()) for s in local.solids()]
    for solid, box in pieces:
        if any(a > d + .1 or c > b + .1 for a, b, c, d in zip(bounds.min, bounds.max, box.min, box.max)):
            continue
        # Skip solids outside the cylindrical lens envelope.
        if sum(max(lo, -hi, 0.)**2 for lo, hi in zip(tuple(box.min)[1:], tuple(box.max)[1:])) > (el.outer_radius + .1)**2:
            continue
        if gap > 1e-7:
            gap = min(gap, glass.distance_to(solid))
        for piece in glass.solids():
            op = BRepAlgoAPI_Common(piece.wrapped, solid.wrapped)
            if not op.IsDone():
                # Tangent spline faces can defeat the exact-contact Boolean.
                moved = piece.translate((.00001, 0, 0))
                op = BRepAlgoAPI_Common(moved.wrapped, solid.wrapped)
                note = "10 nm axial retry"
                if not op.IsDone():
                    return [number, mount, source, offset, post, face, gap, "", "Boolean failed"]
            total += abs(cad._volume(op.Shape()))
    return [number, mount, source, round(offset, 6), round(post, 6), "" if face is None else round(face, 6),
            round(gap, 6), round(total, 6), note]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Lens", "Mount STEP", "Lens geometry", "Body offset mm", "Post offset mm",
                     "Ring face x mm", "Nearest gap mm", "Intersection mm3", "Note"])
    with open("docs/edmund-mounts.csv") as file:
        for row in csv.DictReader(file):
            if len(sys.argv) == 1 or row["Mount"] in sys.argv[1:]:
                writer.writerow(check(row["Lens"], row["Mount"]))
                sys.stdout.flush()
