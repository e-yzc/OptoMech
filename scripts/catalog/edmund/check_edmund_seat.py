"""Reproduce the axial seating check for an unflipped 32-477 in 13-787 using cached STEP files."""

import math

import build123d as bd

from optomech.parts import catalog, vendor


def checked_body(record):
    path = vendor.step_path(record)
    number = record["part_number"]
    if path is None or not path.is_file():
        raise FileNotFoundError(f"Run optomech fetch {number} first")
    if vendor.file_sha256(path) != record["mechanical"]["step"]["audit"]["sha256"]:
        raise ValueError(f"Review the revised STEP geometry for {number} before using these seat dimensions")
    return vendor.load_body(record)


def overlap(a, b):
    common = a & b
    return common.volume if common else 0.0


def main():
    lens = catalog.load_part("32-477")
    glass = checked_body(lens).rotate(bd.Axis.Y, 90)
    fixed, ring = sorted(checked_body(catalog.load_part("13-787")).solids(), key=lambda s: -s.volume)
    print(f"Centred lens and static ring overlap {overlap(glass, ring):.5f} mm³")

    # Section A-A of 13787. The shoulder is 1 mm in from the -X end.
    # The convex first surface touches the inner edge of the 23 mm opening.
    radius = lens["optical"]["r1"]
    half = lens["optical"]["thickness"] / 2
    sag = radius - math.sqrt(radius**2 - 11.5**2)
    midpoint = fixed.bounding_box().min.X + 1 + half - sag
    shift = midpoint + half - ring.bounding_box().min.X
    seated = glass.translate((midpoint, 0, 0))
    print(f"Lens midpoint relative to mount {midpoint:.5f} mm, ring travel {shift:.5f} mm")
    for name, part in [("shoulder", fixed), ("ring", ring.translate((shift, 0, 0)))]:
        gap = seated.distance_to(part)
        volume = overlap(seated, part)
        print(f"{name} gap {gap:.6f} mm, overlap {volume:.6f} mm³")
        if gap > 1e-5 or volume > 1e-6:
            raise ValueError(f"Check the {name} contact")


if __name__ == "__main__":
    main()
