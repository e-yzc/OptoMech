"""Infinity objective datums. Positive distances are toward the specimen."""
from __future__ import annotations

import math

from ..parts import catalog
from ..scene.values import SceneError, _offset
from .shapes import Shape


def is_objective(el) -> bool:
    return el.type == "ideal_lens" and el.part is not None


def shoulder(el) -> float:
    optical = catalog.load_part(el.part)["optical"]
    return optical["focal_length"] - optical["parfocal_length"]


def adapter_mechanics(el) -> dict:
    return catalog.load_part(el.mount["objective_adapter"], "objective_adapter")["mechanical"]


def seat_key(adapter: dict) -> str:
    return "thread_seat_x" if adapter["carrier_seat"] == "internal" else "thread_front_x"


def check_carrier(el, carrier: dict, who: str) -> None:
    if not (el.mount or {}).get("objective_adapter"):
        raise SceneError(f"{who}: objective thread needs an objective_adapter")
    a = adapter_mechanics(el)
    m = catalog.load_part(el.part)["mechanical"]
    if m["thread_length"] > a["thread_depth"] + .001000001:
        raise SceneError(f"{who}: objective thread exceeds adapter depth")
    if a["internal_thread"] != m["external_thread"]:
        raise SceneError(f"{who}: incompatible objective thread for {el.part}")
    if (carrier.get("internal_thread") != a["external_thread"] or seat_key(a) not in carrier
            or not {"thread_seat_x", "thread_front_x", "thread_diameter"} <= carrier.keys()):
        raise SceneError(f"{who}: objective adapter needs a verified {a['external_thread']} carrier seat")
    depth = carrier[seat_key(a)] - carrier["thread_seat_x"]
    if depth + a["body_front_z"] < -.001001:
        raise SceneError(f"{who}: objective adapter bottoms out before its seating face")
    if (a["carrier_seat"] == "internal" and depth + a["shoulder_to_seat"] <
            carrier["thread_front_x"] - carrier["thread_seat_x"] and m["diameter"] > carrier["thread_diameter"] + .001001):
        raise SceneError(f"{who}: objective barrel cannot enter the recessed carrier")
    if abs(el.axis[2]) > 1e-12:
        raise SceneError(f"{who}: fixed objective carrier needs a horizontal axis")


def carrier_offset(el, carrier: dict) -> float:
    a = adapter_mechanics(el)
    return shoulder(el) - a["shoulder_to_seat"] - carrier[seat_key(a)]


def adapter_shape(el) -> Shape:
    a = adapter_mechanics(el)
    seat = shoulder(el) - a["shoulder_to_seat"]
    center = _offset(el.position, el.axis, seat + a["body_front_z"] + a["length"]/2)
    return Shape(el.name, "objective_adapter", el.mount["objective_adapter"], center,
                 (a["length"], a["diameter"], a["diameter"]), math.atan2(el.axis[1], el.axis[0]),
                 anchor=_offset(el.position, el.axis, seat), bore_radius=a["clear_aperture"]/2)


def report(el) -> dict:
    record = catalog.load_part(el.part)
    m, o = record["mechanical"], record["optical"]
    s = shoulder(el)
    clearance = o["parfocal_length"] - m["shoulder_to_nose"]
    result = dict(part=el.part, shoulder_mm=_offset(el.position, el.axis, s),
                  nose_mm=_offset(el.position, el.axis, s + m["shoulder_to_nose"]),
                  focus_mm=_offset(el.position, el.axis, o["focal_length"]),
                  working_distance_mm=o["working_distance"], nose_to_focus_mm=clearance,
                  clearance_minus_wd_mm=clearance - o["working_distance"])
    if el.mount:
        result["adapter_seat_mm"] = _offset(el.position, el.axis, s - adapter_mechanics(el)["shoulder_to_seat"])
    return result
