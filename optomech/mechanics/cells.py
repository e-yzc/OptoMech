"""Axial cell dimensions use the unflipped vertex midpoint and positive axis toward the plano face."""

import math

from .shapes import Shape


def contact(radius, thickness, diameter, bore, land, depth):
    """Largest axial ring coordinate that clears glass across both bevel and flat."""

    def sag(r):
        return r * r / (radius + math.copysign(math.sqrt(radius**2 - r * r), radius))

    if radius < 0:
        return sag(diameter / 2) - thickness / 2
    if land == bore:
        return sag(bore / 2) - thickness / 2
    slope = 2 * depth / (land - bore)
    # The minimum clearance can lie inside the chamfer where the slopes match.
    r = min(land / 2, max(bore / 2, radius * slope / math.hypot(1, slope)))
    return sag(r) + slope * (land / 2 - r) - thickness / 2


def sections(cell):
    """Conservative stepped bores for tracing. CAD also resolves the ring bevel."""
    yield cell["front"], cell["ring_front"], cell["diameter"], cell["thread_diameter"]
    yield cell["ring_front"], cell["ring_back"], cell["diameter"], cell["ring_bore"]
    yield cell["ring_back"], cell["seat"], cell["diameter"], cell["thread_diameter"]
    yield cell["seat"], cell["thread_start"], cell["diameter"], cell["exit_bore"]
    yield cell["thread_start"], cell["back"], cell["thread_diameter"], cell["exit_bore"]


def shapes(el, cell):
    scale = -1 if el.lens_flipped else 1
    x, y, z = el.axis
    for i, (a, b, outer, bore) in enumerate(sections(cell), 1):
        center = tuple(p + scale * u * (a + b) / 2 for p, u in zip(el.position, el.axis))
        yield Shape(
            el.name,
            "lens_cell",
            None,
            center,
            (b - a, outer, outer),
            math.atan2(y, x),
            anchor=center,
            pitch=math.atan2(z, math.hypot(x, y)),
            bore_radius=bore / 2,
            number=i,
        )
