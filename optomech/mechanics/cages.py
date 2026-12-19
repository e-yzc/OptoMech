"""Vertical four-rod fixtures. Opposed jaws grip the mirror rim parallel to the fold plane."""

import math

from .shapes import Shape, _holes, table_geometry

WIDTH = 44.0
BASE = 6.0
TOP = 150.0
PITCH = 36.0
ROD = 4.0
JAW = 4.0


def _bolt(table, xy):
    return min(_holes(table), key=lambda h: math.dist(h, xy))


def validate_cages(scene, cages, names: set[str]) -> dict[str, list[str]]:
    from ..scene.values import SceneError

    table = table_geometry(scene)
    if not isinstance(cages, dict) or not table:
        raise SceneError("cages: give a table and a mapping of cage names to lists of mirror names")
    elements = {el.name: el for el in scene.elements}
    used: set[str] = set()
    result = {}
    for name, entry in cages.items():
        if not isinstance(name, str) or not name.strip() or name in names or name == "table":
            raise SceneError(f"cages: choose a unique nonempty name instead of {name!r}")
        members = entry
        xy = None
        if isinstance(entry, dict):
            members = entry.get("members")
            center = entry.get("center")
            if set(entry) != {"center", "members"} or not isinstance(center, list) or len(center) != 2 or not all(
                    type(v) in (float, int) and math.isfinite(v) for v in center):
                raise SceneError(f"cage '{name}': give center: [x, y] in mm and members: [names]")
            xy = (float(center[0]), float(center[1]))
        if not isinstance(members, list) or not members:
            raise SceneError(f"cage '{name}': list one or more optics")
        for member in members:
            where = f"cage '{name}', element {member!r}"
            if not isinstance(member, str) or member not in elements:
                raise SceneError(f"{where}: name an existing element")
            el = elements[member]
            if member in used or el.mount is not None:
                raise SceneError(f"{where}: use just one cage and remove any individual mount")
            used.add(member)
            face = el.surfaces[0]
            sensor = el.type == "detector" and not el.part and el.aperture.shape == "rectangle"
            if not sensor and (el.type not in ("mirror", "lens") or (el.type == "mirror" and face.curvature)
                               or face.aperture or not math.isclose(el.outer_radius, 12.7, abs_tol=1e-7)):
                raise SceneError(f"{where}: use a round 25.4 mm plane mirror or lens, or a rectangular sensor")
            if xy is None:
                xy = el.position[:2]
            if math.dist(xy, _bolt(table, xy)) > 10:
                raise SceneError(f"{where}: move the cage centre {xy} within 10 mm of a table hole")
            a, b, c = map(abs, el.axis)
            if el.type != "mirror" and c > 1e-8:
                raise SceneError(f"{where}: set a horizontal axis")
            if isinstance(entry, dict) and c <= 1e-8:
                if math.dist(xy, el.position[:2]) + el.outer_radius > WIDTH / 2:
                    raise SceneError(f"{where}: keep the optic within {WIDTH / 2:g} mm of {xy}")
            elif math.dist(xy, el.position[:2]) > 1e-7:
                raise SceneError(f"{where}: set the same x,y as the cage at {xy}")
            if c > 1e-8 and (min(a, b) > 1e-8 or abs(c - math.sqrt(0.5)) > 1e-8):
                raise SceneError(f"{where}: use a horizontal normal or a 45 degree turn in xz or yz")
            reach = 4 if c > 1e-8 else _half_height(el) + JAW
            if not BASE + reach <= el.position[2] <= TOP - reach:
                raise SceneError(f"{where}: set z between {BASE + reach:g} and {TOP - reach:g} mm")
        result[name] = list(members)
        assert xy is not None
        scene.cage_centers[name] = xy
    return result


def _half_height(el):
    return el.aperture.size[1] if el.type == "detector" else el.outer_radius


def add_cages(scene, out, claimed, frozen_bases=None):
    elements = {el.name: el for el in scene.elements}
    shapes = out["shapes"]
    for name, members in scene.cages.items():
        x, y = scene.cage_centers[name]
        fixed = _bolt(out["table"], (x, y)) if frozen_bases is None else frozen_bases[name][0]
        hole = None if fixed is None else tuple(fixed)
        if hole is not None:
            claimed.setdefault(hole, []).append(name)
        out.setdefault("cages", {})[name] = {"members": members, "center_mm": [x, y],
                                            "bolt_hole_mm": None if hole is None else list(hole)}
        shapes.append(Shape(name, "cage_base", None, (x, y, BASE / 2), (WIDTH, WIDTH, BASE), 0))
        for dx in (-PITCH / 2, PITCH / 2):
            for dy in (-PITCH / 2, PITCH / 2):
                shapes.append(Shape(name, "cage_rod", None, (x + dx, y + dy, (TOP + BASE) / 2),
                                    (ROD, ROD, TOP - BASE), 0, round=True))
        for member in members:
            out["unmounted"].remove(member)
            el = elements[member]
            z, r = el.position[2], _half_height(el)
            for sign in (-1, 1):
                if abs(el.axis[2]) <= 1e-8:
                    center = (x, y, z + sign * (r + JAW / 2))
                    size = (WIDTH, WIDTH, JAW)
                else:  # side rails leave the through path along z open
                    offset = sign * (WIDTH / 2 + r) / 2
                    span = WIDTH / 2 - r
                    if abs(el.axis[0]) > 0.5:
                        center, size = (x, y + offset, z), (WIDTH, span, 8.0)
                    else:
                        center, size = (x + offset, y, z), (span, WIDTH, 8.0)
                shapes.append(Shape(name, "cage_clamp", None, center, size, 0))
