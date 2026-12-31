"""Compare seated lenses to cached vendor mount solids, without fetching vendor data.

The gap columns measure distances to the actual planar lands in the STEP,
including the fixed rear ring of a two-ring carrier. A zero distance also
occurs on penetration, so inspect the intersection volume separately.
Protrusion measures the front ring end past the carrier plate. Clear applies
only to these geometric screens, excluding screw coverage and thread engagement.
"""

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


# Review limits on the unrounded CAD results, in mm and mm³ respectively.
GAP_LIMIT = 0.001
VOLUME_LIMIT = 0.001


def contact_faces(solid, x, direction):
    """The annular land can be split by spanner slots. Keep every coplanar patch."""
    return [face for face in solid.faces() if face.geom_type == bd.GeomType.PLANE
            and direction * face.normal_at().X > 0.999999 and abs(face.center().X - x) < 0.0001]


def contact_geometry(local, m):
    """Identify physical contact surfaces once, with the moving ring seated at x=0."""
    if "ring_thickness" in m:
        local = cad.seated_mount(local, m, 0., vendor_body=True)
    pieces = [(piece, piece.bounding_box()) for piece in local.solids()]
    ring = None
    if "ring_thickness" in m:
        # The other ring in KS1T stays with the carrier and provides the shoulder.
        index, = [i for i, (_, box) in enumerate(pieces)
                  if abs(box.min.X) < 0.0001 and abs(box.size.X - m["ring_thickness"]) < 0.01
                  and min(box.size.Y, box.size.Z) >= m["ring_aperture"]]
        solid, bounds = pieces.pop(index)
        faces = contact_faces(solid, bounds.min.X, -1)
        # Use the actual plate end, excluding knobs and adjusters.
        end, = [box.max.X for _, box in pieces if abs(box.max.X - m["thickness"]/2) < 0.05
                and min(box.size.Y, box.size.Z) >= m["ring_aperture"]]
        if not faces:
            raise ValueError("Missing STEP ring land")
        ring = solid, faces, bounds.max.X - end
    x = m["shoulder_x"]
    shoulder = [face for piece, box in pieces if box.min.X - 0.001 <= x <= box.max.X + 0.001
                for face in contact_faces(piece, x, 1)]
    if not shoulder:
        raise ValueError("Missing STEP shoulder land")
    return pieces, shoulder, ring


@cache
def static_pieces(mount, radius):
    m = catalog.load_part(mount)["mechanical"]
    local = body(mount)
    if "radial_screw" in m:
        local = cad.seat_radial_screw(local, m, radius)
    return contact_geometry(local, m)


def contacts(geometry, glass, face):
    fixed, shoulder, ring = geometry
    shoulder_gap = min(glass.distance_to(f) for f in shoulder)
    if ring is None:
        return fixed, shoulder_gap, None, None
    solid, faces, excess = ring
    moved = solid.translate((face, 0, 0))
    gap = min(glass.distance_to(f.translate((face, 0, 0))) for f in faces)
    return [*fixed, (moved, moved.bounding_box())], shoulder_gap, gap, max(0., excess + face)


def review(shoulder, ring, protrusion, total):
    flags = []
    if shoulder > GAP_LIMIT:
        flags.append("Shoulder gap")
    if ring is not None and ring > GAP_LIMIT:
        flags.append("Ring gap")
    if total is None:
        flags.append("Boolean failed")
    elif total > VOLUME_LIMIT:
        flags.append("Overlap")
    if protrusion is not None and protrusion > GAP_LIMIT:
        flags.append("Ring protrusion")
    return " | ".join(flags) or "Clear"


def check(number, mount):
    el, shape, source = lens(number)
    m = catalog.load_part(mount)["mechanical"]
    offset, post = _mount_offsets(el, m)
    face = lens_contacts(el, m)[1] - offset if "ring_thickness" in m else None
    glass = shape.translate((-offset, 0, 0))
    total = 0.
    note = ""
    geometry = static_pieces(mount, el.outer_radius if "radial_screw" in m else None)
    pieces, shoulder, ring, protrusion = contacts(geometry, glass, face)
    gap = min(shoulder, ring) if ring is not None else shoulder
    bounds = glass.bounding_box()
    glass_solids = glass.solids()
    for solid, box in pieces:
        if any(a > d + .1 or c > b + .1 for a, b, c, d in zip(bounds.min, bounds.max, box.min, box.max)):
            continue
        # Skip solids outside the cylindrical lens envelope.
        if sum(max(lo, -hi, 0.)**2 for lo, hi in zip(tuple(box.min)[1:], tuple(box.max)[1:])) > (el.outer_radius + .1)**2:
            continue
        if gap > 1e-7:
            gap = min(gap, glass.distance_to(solid))
        for piece in glass_solids:
            op = BRepAlgoAPI_Common(piece.wrapped, solid.wrapped)
            if not op.IsDone():
                # Tangent spline faces can defeat the exact-contact Boolean.
                moved = piece.translate((.00001, 0, 0))
                op = BRepAlgoAPI_Common(moved.wrapped, solid.wrapped)
                note = "10 nm axial retry"
                if not op.IsDone():
                    total = None
                    note = "Boolean failed"
                    break
            total += abs(cad._volume(op.Shape()))
        if total is None:
            break

    def mm(value):
        return "" if value is None else round(value, 6)

    return [number, mount, source, mm(offset), mm(post), mm(face), mm(gap), mm(total), note,
            mm(shoulder), mm(ring), mm(protrusion), review(shoulder, ring, protrusion, total)]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["Lens", "Mount STEP", "Lens geometry", "Body offset mm", "Post offset mm",
                     "Ring face x mm", "Nearest gap mm", "Intersection mm3", "Note",
                     "Shoulder gap mm", "Ring gap mm", "Ring protrusion mm", "Contact review"])
    with open("docs/edmund-mounts.csv") as file:
        for row in csv.DictReader(file):
            if len(sys.argv) == 1 or row["Mount"] in sys.argv[1:]:
                writer.writerow(check(row["Lens"], row["Mount"]))
                sys.stdout.flush()
