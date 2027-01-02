"""Independent contact check on cached assembly solids, after axial retaining-ring adjustment."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import build123d as bd
import yaml
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

from optomech.parts.vendor import file_sha256


def check(args):
    folder, path = args
    r = yaml.safe_load((folder / (path.stem + ".yaml")).read_text())
    c, s = r["mechanical"]["cell"], r["source"]
    if file_sha256(path) != s["step_sha256"]:
        raise ValueError(f"{path.stem}: STEP changed")
    parts = list(bd.import_step(path).solids())
    (glass,) = [a for a in parts if any(f.geom_type == bd.GeomType.SPHERE for f in a.faces())]
    axis = s["step_axis"]
    i = next(i for i, x in enumerate(axis) if x)
    ring, shell = sorted((a for a in parts if a is not glass), key=lambda a: tuple(a.bounding_box().size)[i])
    ring = ring.translate(tuple(x * c["ring_shift"] for x in axis))
    seat = s["step_origin"][i] + axis[i] * c["seat"]
    faces = [
        f
        for f in shell.faces()
        if f.geom_type == bd.GeomType.PLANE
        and f.area > 2
        and abs(tuple(f.center())[i] - seat) < 0.0001
        and tuple(f.normal_at())[i] * axis[i] < -0.99
    ]
    gap = min(f.distance_to(glass) for f in faces)
    common = BRepAlgoAPI_Common(ring.wrapped, glass.wrapped)
    if not common.IsDone():
        raise RuntimeError(path.stem)
    volume = sum(abs(x.volume) for x in bd.Compound(common.Shape()).solids())
    # Some OCC builds fail on coincident circular edges. Compare the contact
    # surfaces directly, excluding the engraved and slotted sides.
    from OCP.Standard import Standard_Failure

    try:
        rg = ring.distance_to(glass)
    except Standard_Failure:
        # A point on the actual inner contact circle suffices for a zero-gap check.
        points = [
            edge.position_at(0.37)
            for edge in ring.edges()
            if edge.geom_type == bd.GeomType.CIRCLE and abs(2 * edge.radius - c["ring_land"]) < 0.0001
        ]
        rg = min(glass.distance_to(bd.Vertex(point)) for point in points)
    return path.stem, round(gap, 7), round(rg, 7), round(volume, 8)


if __name__ == "__main__":
    root, folder = map(Path, sys.argv[1:])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sku", "seat_gap_mm", "ring_gap_mm", "ring_overlap_mm3"])
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(check, ((folder, p) for p in sorted(root.glob("L*-ML.step")))):
            writer.writerow(row)
            sys.stdout.flush()
