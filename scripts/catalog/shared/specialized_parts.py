"""Functional checks on supplier records, independent of their STEP measurement and installation."""

import math
from pathlib import Path

from optomech.parts import catalog, fiber, materials
from optomech.parts.interfaces import ROUNDING_MM
from optomech.scene import _build_element
from optomech.scene.elements import _iris

SPECIAL_KINDS = {"fiber", "detector", "beamsplitter", "filter", "grating", "faraday_rotator", "block",
                 "prism", "waveplate"}
SPECIAL_STYLES = {"clamp", "platform"}


def _positive(fields, *keys):
    for key in keys:
        if not catalog._positive_number(fields.get(key)):
            raise ValueError(f"Expected positive {key}")


def _fiber(record):
    m, o = record["mechanical"], record["optical"]
    _positive(m, "cladding_diameter", "coating_diameter")
    if not o.get("core_diameter_um", 0) / 1000 < m["cladding_diameter"] < m["coating_diameter"]:
        raise ValueError("Expected core smaller than cladding and cladding smaller than coating")
    points = fiber.spec_points(record)
    if len({wl for wl, *_ in points}) != len(points) or any(lo <= 0 for _, _, lo, _ in points):
        raise ValueError("Expected distinct wavelengths and positive mode field diameter limits")
    # Fit the staged data directly. fiber.mode would use the already installed part.
    mode = fiber.fit(record)
    if any(not lo - 1e-9 <= mode.mfd_um(wl) <= hi + 1e-9 for wl, _, lo, hi in points):
        return ["Fitted mode field diameter falls outside the stated tolerance"]
    return []


def _mount(m):
    _positive(m, "width", "thickness")
    if m["style"] == "platform":
        _positive(m, "height", "optic_diameter", "axis_height")
        seat = m["axis_height"] - m["optic_diameter"] / 2
        if not 0 < seat <= m["height"] + ROUNDING_MM:
            raise ValueError("Platform seat is outside the mount body")
        return []
    _positive(m, "base_height", "top_height", "max_optic_height")
    for axis, dimension in (("x", "thickness"), ("y", "width")):
        lo, hi = m["body_" + axis]
        start, stop = m["rods"][axis]
        if not lo <= start < stop <= hi or not lo <= m["seat_" + axis] <= hi:
            raise ValueError(f"Clamp seat or rods outside body along {axis}")
        if not math.isclose(hi - lo, m[dimension], abs_tol=ROUNDING_MM, rel_tol=0):
            raise ValueError(f"Clamp bounds disagree with {dimension}")
    return []


def _prism(m, o, nominal):
    span = [max(a) - min(a) for a in zip(*o["profile"])] + [o["height"]]
    if len(m["size"]) != 3 or any(not math.isclose(x, y, abs_tol=ROUNDING_MM, rel_tol=0)
                                  for x, y in zip(m["size"], span, strict=True)):
        raise ValueError("Prism envelope disagrees with optical profile")
    if "min_deviation_deg" in nominal:
        # The dispersive prisms specify minimum deviation between the polished sides of a 60-degree apex.
        vertices = o["profile"]
        if len(vertices) != 3 or any(abs(math.dist(p, vertices[i-1]) - span[0]) > ROUNDING_MM
                                     for i, p in enumerate(vertices)):
            return ["Minimum deviation needs the actual apex angle"]
        n = float(materials.refractive_index(o["material"], nominal["wavelength_nm"] / 1000))
        deviation = 2 * math.degrees(math.asin(n / 2)) - 60
        if not math.isclose(deviation, nominal["min_deviation_deg"], abs_tol=.1):
            return ["Minimum deviation differs from the catalog value by more than 0.1 degree"]
    return []


def _optic(record):
    kind, m, o = record["kind"], record["mechanical"], record["optical"]
    nominal = record.get("nominal", {})
    if kind in {"beamsplitter", "filter", "faraday_rotator", "prism"} and "wavelength_range_nm" not in o:
        raise ValueError("Missing operating band")
    if "wavelength_nm" in nominal and "wavelength_range_nm" in o:
        low, high = o["wavelength_range_nm"]
        if not low <= nominal["wavelength_nm"] <= high:
            raise ValueError("Nominal wavelength outside the operating band")
    if kind not in {"detector", "prism"}:
        _positive(m, "cube_side" if kind == "beamsplitter" and "cube_side" in m else "thickness")
    if "type" in o or "part" in o:
        raise ValueError("Optical parameters cannot override the part identity")

    # Supply the choices normally made in a scene, without looking up a possibly uninstalled part.
    params = catalog.optic_params(record)
    if kind == "waveplate":
        _positive(o, "design_wavelength_nm")
        params["fast_axis_deg"] = 0
    elif kind == "grating":
        params["order"] = 1
    elif kind == "beamsplitter":
        required = {"extinction_ratio"} if o.get("polarizing") else {"reflectance", "transmittance"}
        if not required <= o.keys():
            raise ValueError(f"Missing splitter data {sorted(required - o.keys())}")
        params.update(catalog._splitter_substrate(record) or {})
        if "wedge_deg" in params:
            params["wedge_azimuth_deg"] = 0
    elif kind == "block" and "opening_range" in params:
        params = _iris(params, {"opening": params["opening_range"][1]}, record["part_number"], "candidate")
    _build_element(dict(params, name="candidate", position=[0, 0, 0], axis=[1, 0, 0]))

    if kind == "prism":
        return _prism(m, o, nominal)
    if kind == "grating" and "blaze_angle_deg" in nominal:
        wavelength = o["blaze"]["wavelength_nm"]
        # First-order Littrow angle, allowing the vendor's rounded angle and nominal wavelength.
        angle = math.degrees(math.asin(wavelength * o["lines_per_mm"] / 2e6))
        if wavelength != nominal["wavelength_nm"] or not math.isclose(angle, nominal["blaze_angle_deg"], abs_tol=.05):
            return ["Grating blaze data disagree with the nominal wavelength or first-order Littrow angle"]
    if kind == "detector":
        if "pixel_um" in o and o["pixel_um"] > 1000 * min(o["size"]):
            raise ValueError("Pixel pitch exceeds sensor size")
        if {"axis_height", "height", "tap_offset", "body_offset", "width"} & m.keys():
            _positive(m, "height", "width", "thickness", "axis_height")
            if not all(math.isfinite(m[key]) for key in ("tap_offset", "body_offset")):
                raise ValueError("Expected finite detector offsets")
            if m["axis_height"] > m["height"] or abs(m["tap_offset"] - m["body_offset"]) > m["thickness"]/2:
                raise ValueError("Detector axis or tap outside housing")
    return []


def validate_specialized(record: dict) -> list[str]:
    """Return unresolved functional checks. Invalid records raise ValueError. CAD evidence is checked separately."""
    try:
        catalog._check(record, Path("candidate.yaml"))
        kind = record["kind"]
        if kind == "fiber":
            return _fiber(record)
        if kind == "mount" and record["mechanical"].get("style") in SPECIAL_STYLES:
            return _mount(record["mechanical"])
        if kind in SPECIAL_KINDS:
            return _optic(record)
        return ["Unsupported specialized part"]
    except (TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:
        raise ValueError(f"Invalid specialized record: {exc}") from exc
