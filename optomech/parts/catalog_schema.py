"""Validate catalog records before indexing them."""

from __future__ import annotations

import math
from pathlib import Path

OPTIC_KINDS = {"lens", "objective", "mirror", "beamsplitter", "filter", "grating", "detector", "block", "polarizer", "waveplate",
               "faraday_rotator", "prism", "phase_plate"}
# A prism's optics are its outline and height (scene/prism.py), not a diameter.
PRISM_OPTICAL = {"profile", "height", "material"}
OPTIC_KINDS.add("aom")  # an acousto-optic cell (modulator or deflector)
# Required mechanical fields for each hardware kind (mm).
MECHANICAL_FIELDS = {
    "mount": {"optic_diameter", "axis_height", "width", "thickness"},
    "post": {"length", "diameter"},
    "post_holder": {"height", "bore_depth", "diameter"},
    "base": {"thickness", "width", "length", "reach_min", "reach_max"},
    "adapter": {"length"},
    "fiber_cable": {"connector", "key_width", "length", "jacket_diameter", "plug_length", "plug_front_x", "plug_diameter",
                    "tip_from_stop"},
    "cell_adapter": {"recess_depth", "diameter", "length", "body_front_z", "internal_thread", "external_thread",
                     "shoulder_to_seat", "clear_aperture", "carrier_seat", "thread_depth", "thread_diameter",
                     "shank_diameter", "male_first", "male_last", "tap_first", "tap_last", "recess_diameter"},
    "objective_adapter": {"diameter", "length", "body_front_z", "internal_thread", "external_thread",
                          "shoulder_to_seat", "clear_aperture", "carrier_seat", "thread_depth", "thread_diameter", "shank_diameter"},
    "fiber_mount": {"diameter", "thickness", "connector", "key_width", "external_thread", "ferrule_angle_deg",
                    "plate_thickness", "plate_front_x", "body_front_x", "connector_diameter", "clear_aperture"},
    "breadboard": {"size", "thickness", "pitch", "hole_inset"},
}
# A clamp holder (`style: clamp`) holds a rectangular optic between two arms, its height set by the optic: no bore
# diameter and no fixed axis height (part frame: audit.CLAMP_FRAME).
CLAMP_FIELDS = {"base_height", "top_height", "max_optic_height", "seat_x", "seat_y", "body_x", "body_y", "rods", "width",
                "thickness"}
# A single-mode fibre: not an element of a scene but the mode a detector couples into (`fiber: PART` on a detector).
# It has no solid in an assembly, so no `mechanical.step`; its mechanical fields are the glass and its coating.
FIBER_KIND = "fiber"
FIBER_MECHANICAL = {"cladding_diameter", "coating_diameter"}
FIBER_OPTICAL = {"wavelength_range_nm", "mode_field_diameter_um", "na", "core_diameter_um", "cutoff_nm",
                 "cutoff_tolerance_nm", "cutoff_range_nm", "cutoff_max_nm"}
_REQUIRED = {"part_number", "vendor", "description", "kind", "mechanical", "source"}
_OPTIONAL = {"lens_check", "nominal", "optical", "commercial"}
# Optical fields that describe the part but that the tracer does not use: where the coating works, and its name.
NON_TRACED = {"wavelength_range_nm", "coating_lines_nm", "coating"}
_COMMERCIAL = {"price_usd", "checked", "url"}
# A block with a hole that passes light: a pinhole's fixed hole, or an iris's range, the
# opening a scene sets with `opening`. Both become the element's annulus (the hole within the part's diameter).
HOLE_KEYS = ("hole_diameter", "hole_range")


class CatalogError(ValueError):
    pass


def _check(record: dict, path: Path) -> None:
    missing = _REQUIRED - set(record)
    extra = set(record) - _REQUIRED - _OPTIONAL
    if missing or extra:
        raise CatalogError(f"{path.name}: missing keys {sorted(missing)}, unexpected keys {sorted(extra)}")
    kind, mech = record["kind"], record["mechanical"]
    if "cell_thread" in mech and (kind != "lens" or not isinstance(mech["cell_thread"], str)
                                  or not mech["cell_thread"].strip() or "lens_check" not in record or "step" in mech):
        raise CatalogError(f"{path.name}: cell_thread requires a mounted lens prescription")
    if "cell" in mech:
        cell = mech["cell"]
        if "cell_thread" not in mech or not isinstance(cell, dict):
            raise CatalogError(f"{path.name}: invalid lens cell")
        order = ("front", "ring_front", "ring_back", "seat", "thread_start", "back")
        sizes = ("diameter", "thread_diameter", "exit_bore", "ring_bore", "ring_land")
        if (not all(type(cell.get(k)) in (float, int) and math.isfinite(cell[k])
                    for k in (*order, *sizes, "ring_shift", "ring_bevel"))
                or any(cell[a] >= cell[b] for a, b in zip(order, order[1:]))
                or not 0 < cell["ring_bore"] <= cell["ring_land"] < mech["diameter"]
                or not 0 < cell["exit_bore"] < mech["diameter"] < cell["thread_diameter"] < cell["diameter"]
                or not all(_positive_number(cell.get(k)) for k in ("male_first", "male_last", "step_major"))
                or not cell["male_first"] < cell["male_last"] <= cell["back"]-cell["thread_start"]+.001
                or cell["seat"] != record["optical"]["thickness"]/2
                or not 0 <= cell["ring_bevel"] < cell["ring_back"]-cell["ring_front"]):
            raise CatalogError(f"{path.name}: invalid cell dimensions")
    if "lens_check" in record:
        check = record["lens_check"]
        if (kind != "lens" or not isinstance(check, dict)
                or check.get("tier") not in ("prescription", "drawing")
                or not isinstance(check.get("digest"), str) or len(check["digest"]) != 64
                or not _positive_number(check.get("bfl_tolerance_mm"))
                or type(check.get("bfl_error_mm")) not in (int, float)
                or not math.isfinite(check["bfl_error_mm"])
                or abs(check["bfl_error_mm"]) > check["bfl_tolerance_mm"] + .0000005):
            raise CatalogError(f"{path.name}: invalid lens verification")
    commercial = record.get("commercial")
    if commercial is not None:
        if not isinstance(commercial, dict) or set(commercial) - _COMMERCIAL:
            raise CatalogError(f"{path.name}: 'commercial' takes 'price_usd', 'checked' and 'url', got {commercial!r}")
        price = commercial.get("price_usd")
        if price is not None and (not isinstance(price, (int, float)) or isinstance(price, bool)
                                  or not (price > 0 and math.isfinite(price))):
            raise CatalogError(f"{path.name}: commercial.price_usd must be a positive number, got {price!r}")
    optical = record.get("optical") or {}
    if "coating_lines_nm" in optical:
        lines = optical["coating_lines_nm"]
        if (kind != "lens" or "wavelength_range_nm" in optical or "ar_reflectance" in optical
                or not isinstance(lines, list) or not lines or not all(_positive_number(x) for x in lines)
                or lines != sorted(set(lines))):
            raise CatalogError(f"{path.name}: expected distinct increasing coating_lines_nm without a broadband model")
    if "wavelength_range_nm" in optical:
        band = optical["wavelength_range_nm"]
        if not (isinstance(band, list) and len(band) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                     for v in band) and 0 < band[0] < band[1]):
            raise CatalogError(f"{path.name}: optical.wavelength_range_nm must be [min_nm, max_nm] with 0 < min < max, "
                               f"got {band!r}")
    if "coating" in optical and not isinstance(optical["coating"], str):
        raise CatalogError(f"{path.name}: optical.coating must be text, got {optical['coating']!r}")
    if "ar_reflectance" in optical:
        r = optical["ar_reflectance"]
        if record["kind"] not in ("lens", "prism") or not isinstance(r, (int, float)) or isinstance(r, bool) or not 0 <= r < 1:
            raise CatalogError(f"{path.name}: optical.ar_reflectance is a lens coating's residual reflectance per "
                               f"face (0 to 1), got {r!r} on a {record['kind']}")
    if kind == "objective":
        required = ("focal_length", "tube_lens_focal_length", "magnification", "na", "working_distance",
                    "pupil_diameter", "parfocal_length")
        if (not all(_positive_number(optical.get(k)) for k in required)
                or not _positive_number(mech.get("diameter")) or optical.get("immersion") != "air"
                or optical["na"] >= 1 or optical["working_distance"] >= optical["parfocal_length"]
                or optical["pupil_diameter"] >= mech["diameter"]
                or not math.isclose(optical["focal_length"] * optical["magnification"], optical["tube_lens_focal_length"])
                or not math.isclose(optical["pupil_diameter"], 2 * optical["na"] * optical["focal_length"])):
            raise CatalogError(f"{path.name}: inconsistent infinity objective specifications")
        if "step" in mech or "shoulder_to_nose" in mech:
            if (not all(_positive_number(mech.get(k)) for k in ("thread_length", "thread_diameter", "shoulder_to_nose", "length"))
                    or not mech.get("external_thread")
                    or not math.isclose(mech["length"], mech["thread_length"] + mech["shoulder_to_nose"], abs_tol=.001)):
                raise CatalogError(f"{path.name}: inconsistent objective barrel datums")
    if "cell_socket" in mech:
        socket = mech["cell_socket"]
        if (kind != "mount" or not isinstance(socket, dict)
                or socket.get("thread") not in {"SM05", "SM1", "SM2"}
                or not all(type(socket.get(k)) in (int, float) and math.isfinite(socket[k])
                           for k in ("front", "seat", "tap_first", "tap_last", "aperture", "tap_diameter"))
                or not 0 <= socket["tap_first"] < socket["tap_last"] <= socket["front"]-socket["seat"]+.001
                or not 0 < socket["aperture"] < socket["tap_diameter"] < mech["width"]):
            raise CatalogError(f"{path.name}: invalid cell socket")
    if kind == "cell_adapter":
        if (mech["internal_thread"] not in {"SM05", "SM1"} or mech["external_thread"] not in {"SM1", "SM2"}
                or not 0 <= mech["male_first"] < mech["male_last"] <= mech["length"]
                or not 0 <= mech["tap_first"] < mech["tap_last"] <= mech["thread_depth"]
                or not 0 <= mech["shoulder_to_seat"] <= mech["length"]
                or mech["carrier_seat"] not in ("front", "internal")
                or not _positive_number(mech["diameter"]) or not _positive_number(mech["clear_aperture"])
                or not _positive_number(mech["thread_diameter"]) or not _positive_number(mech["shank_diameter"])
                or not math.isclose(mech["length"], mech["body_front_z"]*-1 + mech["shoulder_to_seat"]
                                    + mech.get("recess_depth", 0.), abs_tol=.001)):
            raise CatalogError(f"{path.name}: invalid threaded cell adapter")
    if kind == "objective_adapter":
        if (not all(_positive_number(mech.get(k)) for k in ("diameter", "length", "clear_aperture",
                                                                    "thread_depth", "thread_diameter", "shank_diameter"))
                or mech["clear_aperture"] >= mech["diameter"]
                or not all(type(mech.get(k)) in (float, int) and math.isfinite(mech[k])
                           for k in ("body_front_z", "shoulder_to_seat"))
                or not math.isclose(mech["shoulder_to_seat"] - mech["body_front_z"], mech["length"], abs_tol=.001)
                or mech["thread_depth"] > mech["length"] + .001
                or mech.get("carrier_seat") not in ("front", "internal")
                or not all(isinstance(mech.get(k), str) and mech[k].strip() for k in ("external_thread", "internal_thread"))):
            raise CatalogError(f"{path.name}: invalid objective adapter dimensions or thread interface")
    if kind == "fiber_cable":
        if (mech.get("connector") not in ("FC/PC", "FC/APC")
                or not all(_positive_number(mech.get(k)) for k in ("key_width", "length", "jacket_diameter",
                                                                  "plug_length", "plug_diameter"))
                or not all(type(mech.get(k)) in (float, int) and math.isfinite(mech[k])
                           for k in ("plug_front_x", "tip_from_stop"))
                or type(optical.get("polish_angle_deg")) not in (float, int)
                or not 0 <= optical["polish_angle_deg"] < 90
                or (optical["polish_angle_deg"] == 0) != (mech["connector"] == "FC/PC")
                or not mech["plug_front_x"] <= 0 < 2 * mech["plug_length"] < mech["length"]
                or not isinstance(optical.get("fiber"), str) or not optical["fiber"] or "wavelength_range_nm" not in optical):
            raise CatalogError(f"{path.name}: invalid FC cable dimensions, fiber or connector")
    if kind == "fiber_mount":
        if (mech.get("connector") not in ("FC/PC", "FC/APC") or mech.get("external_thread") != "SM1"
                or not all(_positive_number(mech.get(k)) for k in ("key_width", "diameter", "thickness", "plate_thickness",
                                                                    "clear_aperture", "connector_diameter"))
                or not all(type(mech.get(k)) in (float, int) and math.isfinite(mech[k])
                           for k in ("plate_front_x", "body_front_x"))
                or not mech["clear_aperture"] < mech["connector_diameter"] <= mech["diameter"]
                or mech["body_front_x"] > mech["plate_front_x"]
                or mech["plate_front_x"] + mech["plate_thickness"] > mech["body_front_x"] + mech["thickness"]
                or type(mech.get("ferrule_angle_deg")) not in (float, int)
                or not 0 <= mech["ferrule_angle_deg"] < 90):
            raise CatalogError(f"{path.name}: invalid FC mount dimensions or connector")
    if "rim_lands" in mech:
        lands = mech["rim_lands"]
        if kind != "lens" or not isinstance(lands, list) or not lands:
            raise CatalogError(f"{path.name}: expected cylindrical rim lands on a lens")
        previous = -math.inf
        for land in lands:
            if (not isinstance(land, list) or len(land) != 2
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in land)
                    or not previous < land[0] < land[1]):
                raise CatalogError(f"{path.name}: rim_lands must be ordered, disjoint axial intervals")
            previous = land[1]
    if kind == "mount" and "optic_diameter_range" in mech:
        bounds = mech["optic_diameter_range"]
        if not (isinstance(bounds, list) and len(bounds) == 2 and
                all(isinstance(d, (float, int)) and not isinstance(d, bool) and math.isfinite(d) for d in bounds)
                and 0 < bounds[0] < bounds[1] and mech.get("optic_diameter") == bounds[1]):
            raise CatalogError(f"{path.name}: optic_diameter_range must be [positive minimum, optic_diameter]")
    if kind == "prism":
        absent = PRISM_OPTICAL - set(optical)
        if absent:
            raise CatalogError(f"{path.name}: a prism needs optical fields {sorted(absent)} (its outline, height and "
                               "glass, as a scene's prism takes them)")
    elif kind in OPTIC_KINDS:
        if "optical" not in record or not ("diameter" in mech or "size" in record["optical"]):
            raise CatalogError(f"{path.name}: an optic needs 'optical' and mechanical.diameter (or optical.size for a rectangular sensor)")
        _check_hole(optical, mech, kind, path)
    elif kind in MECHANICAL_FIELDS:
        absent = (CLAMP_FIELDS if kind == "mount" and mech.get("style") == "clamp" else MECHANICAL_FIELDS[kind]) - set(mech)
        if absent:
            raise CatalogError(f"{path.name}: a {kind} needs mechanical fields {sorted(absent)}")
    elif kind == FIBER_KIND:
        _check_fiber(record, path)
    else:
        raise CatalogError(f"{path.name}: kind '{kind}' is not one of "
                           f"{sorted(OPTIC_KINDS | set(MECHANICAL_FIELDS) | {FIBER_KIND})}")


def _check_hole(optical: dict, mech: dict, kind: str, path: Path) -> None:
    """A pinhole's `hole_diameter` or an iris's `hole_range` [min, max]: on a round block only, one of the two, no
    clear_aperture beside it, and the hole smaller than the part."""
    given = [k for k in HOLE_KEYS if k in optical]
    if not given:
        return
    if kind != "block" or len(given) > 1 or "clear_aperture" in optical or "diameter" not in mech:
        raise CatalogError(f"{path.name}: a hole that passes light (optical.hole_diameter for a pinhole, or "
                           "optical.hole_range [min, max] for an iris) belongs to a round block (mechanical.diameter), "
                           f"once and without clear_aperture; got {given} on a {kind}")
    v = optical[given[0]]
    sizes = [v] if given == ["hole_diameter"] else v if isinstance(v, list) and len(v) == 2 and v[0] < v[1] else [None]
    if not all(_positive_number(d) and d < mech["diameter"] for d in sizes):
        raise CatalogError(f"{path.name}: optical.{given[0]} must be {'a positive number' if given == ['hole_diameter'] else '[min, max] with 0 < min < max'} "
                           f"below mechanical.diameter ({mech['diameter']} mm), in mm; got {v!r}")


def _positive_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _check_fiber(record: dict, path: Path) -> None:
    """A fibre record: its band, its stated MFD points and what the MFD model needs."""
    opt, mech = record.get("optical") or {}, record["mechanical"]
    absent = FIBER_MECHANICAL - set(mech)
    if absent:
        raise CatalogError(f"{path.name}: a fiber needs mechanical fields {sorted(absent)} (mm)")
    if "step" in mech:
        raise CatalogError(f"{path.name}: a fiber has no solid body in an assembly, so no mechanical.step")
    extra = set(opt) - FIBER_OPTICAL
    if extra:
        raise CatalogError(f"{path.name}: a fiber's optical fields are {sorted(FIBER_OPTICAL)}; unexpected {sorted(extra)}")
    if "wavelength_range_nm" not in opt:
        raise CatalogError(f"{path.name}: a fiber needs optical.wavelength_range_nm, the band where it is single-mode")
    cutoffs = [k for k in ("cutoff_nm", "cutoff_range_nm", "cutoff_max_nm") if k in opt]
    if len(cutoffs) != 1:
        raise CatalogError(f"{path.name}: give the cutoff once, as cutoff_nm (nominal, optional cutoff_tolerance_nm), "
                           f"cutoff_range_nm [min, max] or cutoff_max_nm; got {cutoffs}")
    rng = opt.get("cutoff_range_nm")
    if rng is not None and not (isinstance(rng, list) and len(rng) == 2 and all(map(_positive_number, rng))
                                and rng[0] < rng[1]):
        raise CatalogError(f"{path.name}: optical.cutoff_range_nm must be [min, max], got {rng!r}")
    for key in ("cutoff_nm", "cutoff_max_nm", "cutoff_tolerance_nm", "core_diameter_um"):
        if key in opt and not _positive_number(opt[key]):
            raise CatalogError(f"{path.name}: optical.{key} must be a positive number, got {opt[key]!r}")
    na = opt.get("na")
    if na is not None and not (_positive_number(na) and na < 1 or isinstance(na, list) and len(na) == 2
                               and all(_positive_number(v) and v < 1 for v in na) and na[0] < na[1]):
        raise CatalogError(f"{path.name}: optical.na must be a number or [min, max] between 0 and 1, got {na!r}")
    points = opt.get("mode_field_diameter_um")
    form = "{wavelength_nm, value, tolerance} or {wavelength_nm, min, max} (um)"
    if not isinstance(points, list) or not points:
        raise CatalogError(f"{path.name}: a fiber needs optical.mode_field_diameter_um, a list of {form}")
    for p in points:
        if not (isinstance(p, dict) and _positive_number(p.get("wavelength_nm"))
                and (set(p) in ({"wavelength_nm", "value"}, {"wavelength_nm", "value", "tolerance"})
                     and _positive_number(p["value"]) and _positive_number(p.get("tolerance", 1))
                     or set(p) == {"wavelength_nm", "min", "max"} and _positive_number(p["min"])
                     and _positive_number(p["max"]) and p["min"] < p["max"])):
            raise CatalogError(f"{path.name}: each optical.mode_field_diameter_um entry is {form}, got {p!r}")
    if len(points) == 1 and "cutoff_max_nm" in opt:
        raise CatalogError(f"{path.name}: with one MFD point the model needs a nominal cutoff (cutoff_nm or "
                           "cutoff_range_nm), or give a second MFD point")
