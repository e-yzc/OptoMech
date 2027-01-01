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


def interface(lens, mount, adapter=None):
    """Both component axes point out of the carrier, opposite the cell's male projection."""
    from ..scene import SceneError

    c = lens.get("cell")
    socket = mount.get("cell_socket")
    if not c or not socket:
        raise SceneError("Lens supplied in a cell requires a measured threaded carrier")
    if (adapter or lens).get("external_thread", lens["cell_thread"]) != socket["thread"]:
        raise SceneError("Lens supplied in a cell requires a matching carrier thread")
    front = socket["front"]
    seat = front
    offset = 0.0
    pitch = 25.4 / 40
    tip = c["back"] - c["thread_start"]
    result = dict(pitch_mm=pitch, clear_aperture_mm=min(c["ring_bore"], c["exit_bore"], socket["aperture"]))
    if adapter:
        if adapter["internal_thread"] != lens["cell_thread"]:
            raise SceneError("Cell thread does not fit the adapter")
        internal = adapter["carrier_seat"] == "internal"
        seat = socket["seat"] if internal else front
        offset = adapter["shoulder_to_seat"]
        if seat + adapter["body_front_z"] < socket["seat"] - 0.001000001:
            raise SceneError("Cell adapter bottoms before seating")
        if internal and seat + offset < front and c["diameter"] > socket["tap_diameter"] + 0.001000001:
            raise SceneError("Cell cannot enter carrier recess")
        if adapter["recess_depth"] and c["diameter"] > adapter["recess_diameter"] + 0.001000001:
            raise SceneError("Cell cannot enter adapter recess")
        origin = seat + adapter["body_front_z"] if internal else seat
        sign = 1 if internal else -1
        lo, hi = sorted(origin + sign * adapter[k] for k in ("male_first", "male_last"))
        overlap = min(hi, front - socket["tap_first"]) - max(lo, front - socket["tap_last"])
        if overlap <= 0:
            raise SceneError("No adapter thread engagement")
        result.update(adapter_engagement_mm=round(overlap, 6), adapter_turns=round(overlap / pitch, 3))
        result["clear_aperture_mm"] = min(result["clear_aperture_mm"], adapter["clear_aperture"])
        tap = adapter
        depth = adapter["thread_depth"]
    else:
        tap = socket
        depth = front - socket["seat"]
    engagement = min(c["male_last"], tap["tap_last"]) - max(c["male_first"], tap["tap_first"])
    if tip > depth + 0.001000001 or engagement <= 0:
        raise SceneError("Cell bottoms out or lacks usable thread engagement")
    result.update(
        cell_engagement_mm=round(engagement, 6),
        cell_turns=round(engagement / pitch, 3),
        depth_margin_mm=round(depth - tip, 6),
        carrier_seat_mm=seat,
        shoulder_to_seat_mm=offset,
    )
    return result


def fit(el, mount):
    from ..parts import catalog
    from ..scene import SceneError

    if abs(el.axis[2]) > 1e-12:
        raise SceneError("Threaded cell carriers require a horizontal axis")
    pn = (el.mount or {}).get("cell_adapter")
    lens = catalog.load_part(el.part)["mechanical"]
    return interface(lens, mount, catalog.load_part(pn, "cell_adapter")["mechanical"] if pn else None)


def carrier_offset(el, mount):
    from ..parts import catalog

    datum = fit(el, mount)
    seat = catalog.load_part(el.part)["mechanical"]["cell"]["thread_start"]
    return (-1 if el.lens_flipped else 1) * (seat + datum["shoulder_to_seat_mm"] + datum["carrier_seat_mm"])


def adapter_shape(el, cell):
    from ..parts import catalog
    from ..scene.values import _offset

    pn = el.mount["cell_adapter"]
    m = catalog.load_part(pn, "cell_adapter")["mechanical"]
    axis = tuple(x if el.lens_flipped else -x for x in el.axis)
    seat = _offset(el.position, axis, -cell["thread_start"] - m["shoulder_to_seat"])
    center = _offset(seat, axis, m["body_front_z"] + m["length"] / 2)
    return Shape(
        el.name,
        "cell_adapter",
        pn,
        center,
        (m["length"], m["diameter"], m["diameter"]),
        math.atan2(axis[1], axis[0]),
        anchor=seat,
        bore_radius=m["clear_aperture"] / 2,
    )
