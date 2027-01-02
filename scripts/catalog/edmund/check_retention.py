"""Screen set-screw retention, using local audited STEP bodies only.

Run after check_edmund_step.py with the same OPTOMECH_CACHE. Write stdout to
docs/catalog/reports/edmund-retention.csv. Positions are in mount coordinates, +X toward the
front. Axial coverage compares the flat screw end to the cylindrical rim.
Positive tip travel means advance inward from the vendor's drawn position.
Opposite gap is measured to an ideal half-circle at the screw station. It
measures play for a centred optic, not displacement under load. Screw travel
limits, preload, tolerances and contact stress remain unverified.
"""

import csv
import math
import sys
from functools import cache
from pathlib import Path

import build123d as bd
from check_edmund_step import GAP_LIMIT, VOLUME_LIMIT, body, contact_faces, lens

from optomech.mechanics.stacks import _mount_offsets
from optomech.parts import catalog
from optomech.parts.interfaces import ROUNDING_MM

DOCS = Path(__file__).resolve().parents[3] / "docs/catalog/reports"
# Direction from optical axis toward screw, in degrees from +Y toward +Z.
# Numbers identify the tip solid in the audited revision, not a screw dimension.
# 34-720/721 fuse the tip into the plate in STEP.
SCREWS = {
    "13-590": (90, 1), "13-591": (90, 1), "13-598": (90, 1), "13-599": (90, 1),
    "17-712": (90, 2), "17-713": (90, 2), "15-866": (135, 6),
    "34-720": (45, 4), "34-721": (45, 4), "58-851": (135, 19), "58-854": (135, 19),
    "KS05/M": (135, 15), "KS05K/M": (135, 6),
    "KS1": (135, 4), "KS1D": (135, 25),
}
HEADER = ["Lens", "Mount", "Lens geometry", "Seat X mm", "Seat gap mm", "Tip X mm", "Tip width mm",
          "Rim start X mm", "Rim end X mm", "Centre margin mm", "Tip overlap mm", "Coverage",
          "Inward travel mm", "Opposite gap mm", "Intersection mm3", "Review"]


def coverage(low, high, centre, width):
    """Axial projection of a tip onto a rim. A negative margin means the centre misses."""
    if high <= low or width <= 0:
        raise ValueError("Expected a positive rim and tip width")
    margin = min(centre - low, high - centre)
    overlap = max(0., min(high, centre + width / 2) - max(low, centre - width / 2))
    if overlap == 0:
        status = "No overlap"
    elif margin < -ROUNDING_MM:
        status = "Centre misses"
    elif margin < width / 2 - ROUNDING_MM:
        status = "Partial"
    else:
        status = "Full"
    return margin, overlap, status


@cache
def mount_features(number):
    """Identify the circular screw end and annular seat independently of the glass."""
    angle, index = SCREWS[number]
    direction = bd.Vector(0, math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    shape = body(number)
    seat_x = catalog.load_part(number)["mechanical"]["shoulder_x"]
    tips = []
    for face in shape.solids()[index].faces():
        if face.geom_type != bd.GeomType.PLANE or face.normal_at().dot(direction) > -.99999:
            continue
        box = face.bounding_box()
        point = box.center()
        # The entire end must be a disk centred on the radial line, not a shoulder or recess.
        if (point.dot(direction) > 0 and abs(point.Y * direction.Z - point.Z * direction.Y) < .001
                and abs(face.area - math.pi * (box.size.X / 2)**2) < .0001):
            tips.append((point.X, box.size.X, point.dot(direction)))
    if len(tips) != 1:
        raise ValueError(f"{number}: expected one circular screw tip, got {tips}")
    seat = contact_faces(shape, seat_x, 1)
    if not seat:
        raise ValueError(f"{number}: STEP shoulder missing at {seat_x}")
    return direction, tips[0], seat


@cache
def opposite_gap(number, radius):
    direction, (x, _, _), _ = mount_features(number)
    frame = bd.Plane(origin=(x, 0, 0), x_dir=-direction, z_dir=(1, 0, 0))
    arc = bd.Edge.make_circle(radius, frame, start_angle=-90, end_angle=90)
    return arc.distance_to(body(number))


@cache
def rim(number):
    """Measure the actual outer cylindrical land, excluding bevels and curved faces."""
    el, shape, _ = lens(number)
    boxes = [f.bounding_box() for f in shape.faces() if f.geom_type == bd.GeomType.CYLINDER
             and abs(f.radius - el.outer_radius) < .001]
    if not boxes:
        raise ValueError(f"{number}: no cylindrical lens rim")
    spans = sorted((b.min.X, b.max.X) for b in boxes)
    lands = []
    for start, end in spans:
        if lands and start <= lands[-1][1] + 1e-6:
            lands[-1][1] = max(lands[-1][1], end)
        else:
            lands.append([start, end])
    return lands


def land_coverage(lands, centre, width):
    """Keep gaps between glasses out of the overlap and the screw-centre margin."""
    projections = [coverage(a, b, centre, width) for a, b in lands]
    margin, _, status = max(projections)
    return margin, sum(p[1] for p in projections), status


def check(number, mount, step):
    m = catalog.load_part(mount)["mechanical"]
    el, shape, source = lens(number)
    offset, _ = _mount_offsets(el, m)
    if source != step["Lens geometry"] or abs(offset - float(step["Body offset mm"])) > 1e-6:
        raise ValueError(f"{number}, {mount}: regenerate edmund-step.csv with this cache and seating")
    _, (centre, width, radial), seat = mount_features(mount)
    lands = [(a - offset, b - offset) for a, b in rim(number)]
    low, high = lands[0][0], lands[-1][1]
    margin, overlap, status = land_coverage(lands, centre, width)
    glass = shape.translate((-offset, 0, 0))
    gap = min(glass.distance_to(f) for f in seat)
    play = opposite_gap(mount, el.outer_radius)
    travel = radial - el.outer_radius
    volume = step["Intersection mm3"]
    flags = []
    if gap > GAP_LIMIT or not volume or float(volume) > VOLUME_LIMIT:
        flags.append("Check seating and interference")
    if status != "Full":
        flags.append("Incomplete tip coverage")
    if min(abs(margin), abs(margin - width / 2), abs(margin + width / 2)) <= ROUNDING_MM:
        flags.append("Within 1 µm of a coverage boundary")
    if play > ROUNDING_MM:
        flags.append("Verify centring")
    if mount in {"34-720", "34-721"}:
        flags.append("Tip fused in STEP")
    if len(lands) > 1:
        flags.append("Split cylindrical rim")
    if source == "Prescription":
        flags.append("Confirm bevels")
    flags.append("Verify travel and preload")
    values = [number, mount, source, seat[0].center().X, gap, centre, width, low, high,
              margin, overlap, status, travel, play, volume, ". ".join(flags)]
    return [round(v, 6) if isinstance(v, float) else v for v in values]


def rows():
    with (DOCS / "edmund-step.csv").open() as f:
        checks = {(r["Lens"], r["Mount STEP"]): r for r in csv.DictReader(f)}
    with (DOCS / "edmund-mounts.csv").open() as f:
        pairs = [(r["Lens"], r["Mount"]) for r in csv.DictReader(f)]
    if len(pairs) != len(checks) or set(pairs) != checks.keys():
        raise ValueError("Expected one matching STEP check per lens and mount")
    for number, mount in pairs:
        if "ring_thickness" not in catalog.load_part(mount)["mechanical"]:
            yield check(number, mount, checks[number, mount])


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows())
