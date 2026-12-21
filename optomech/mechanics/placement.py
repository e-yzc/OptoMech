"""Where each mounting base goes: the table hole its slot is bolted to and the way it points (`_placement`), judged
on the holes and bodies near its post. The cache in front of it (`_place_bases`, `_PLACEMENTS`) is in the package
`__init__`, where `build` calls it."""

from __future__ import annotations

import math

from ..parts import catalog
from .primitives import prism_footprint
from .shapes import _TOL, TOUCH_MM, Shape, _corners, _holes, describe, penetration, upright
from .stacks import _clamp_shapes, _mount_offsets, clamp_extent, placeholder, placeholder_holder


def _post_axis(el) -> tuple[float, float]:
    """Where the post of a mounted element stands in the table plane."""
    mount_pn = el.mount.get("optic_mount", el.part)
    flat = math.hypot(el.axis[0], el.axis[1])
    hx, hy = (el.axis[0] / flat, el.axis[1] / flat) if flat > 1e-9 else (1.0, 0.0)
    mount = placeholder_holder(el) if placeholder(el) else catalog.load_part(mount_pn)["mechanical"]
    if mount.get("style") == "clamp":
        across, up = clamp_extent(el, mount_pn, mount, f"element '{el.name}' mount")
        bottom = el.position[2] - up / 2 - mount["base_height"]
        return _clamp_shapes(el, mount_pn, mount, across, up, bottom)[1]
    if el.type == "prism" and mount.get("style") == "platform":
        return prism_footprint(el)[0]
    _, post_off = _mount_offsets(el, mount)
    return el.position[0] + hx * post_off, el.position[1] + hy * post_off


def _base_shape(name: str, pn: str, base: dict, x: float, y: float, z0: float, direction: float) -> Shape:
    """A mounting base under the post at (x, y), its slot turned to `direction` (radians from +x about z)."""
    off = base["length"] / 2 - base.get("hole_from_end", base["width"] / 2)
    t = base["thickness"]
    return Shape(name, "base", pn, (x + off * math.cos(direction), y + off * math.sin(direction), z0 + t / 2),
                 (base["length"], base["width"], t), direction, anchor=(x, y, z0))


def _overrun(s: Shape, table: dict) -> float:
    """How far (mm) the footprint of an upright box reaches past the edge of the table, 0 when it is on it."""
    (tx, ty), (sx, sy) = table["corner"], table["size"]
    return max(0.0, max(max(tx - px, px - tx - sx, ty - py, py - ty - sy) for px, py in _corners(s)))


def _angle_deg(a: float) -> float:
    """An angle in radians as degrees in [0, 360), rounded for a report."""
    d = round(math.degrees(a) % 360.0, 1)
    return 0.0 if d >= 360.0 else d


def _holes_near(t: dict, x: float, y: float, radius: float):
    """The table holes within a square of half-side `radius` (plus a pitch) about (x, y), in the order of `_holes` and
    with the same coordinates (the same expression), so that a filter on them finds what it would find in all."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(radius)):  # NaN or inf: every hole, as before
        yield from _holes(t)
        return
    p, (fx, fy), (nx, ny) = t["pitch"], t["first_hole"], t["holes"]
    i0, i1 = max(0, math.floor((x - radius - fx) / p) - 1), min(nx - 1, math.ceil((x + radius - fx) / p) + 1)
    j0, j1 = max(0, math.floor((y - radius - fy) / p) - 1), min(ny - 1, math.ceil((y + radius - fy) / p) + 1)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            yield (t["first_hole"][0] + i * t["pitch"], t["first_hole"][1] + j * t["pitch"])


def _footprint_radius(s: Shape) -> float:
    """The radius of a circle about the centre of an upright body that holds its footprint."""
    return s.size[0] / 2 if s.round else math.hypot(s.size[0], s.size[1]) / 2



def _placement(scene, table: dict, fixed: list[Shape], diagnostics: list[str], exhaustive: bool = False) -> dict:
    """The table hole and the direction of each mounting base, by element name: {name: (hole or None, radians)}.

    A base takes a hole its slot reaches (reach_min to reach_max from the post). A hole is ruled out where the base
    would reach past the table edge or into a keep-out, a laser box or its stand, or another element's post holder
    (`fixed`). Among the rest it takes one no other element is bolted into, then one that keeps it clear of the bases
    already placed, then one off to the side of the beam, then the nearest. Bases are placed in order of element name,
    so the choice does not depend on the order of the elements in the scene. An element's `base_deg` overrides the
    choice: its base takes the reachable hole nearest that direction, and a diagnostic says what it then hits.

    Only the holes near a post are looked at, and only the bodies a base could reach at any of them (by circles about
    their footprints): a body farther off overlaps the base by less than nothing, which no choice reads. `exhaustive`
    looks at every hole and body (the tests hold the two equal)."""
    z0 = table["top_z"]
    all_holes = list(_holes(table)) if exhaustive else None
    mounted = [el for el in scene.elements if el.mount is not None]
    posts = {el.name: _post_axis(el) for el in mounted}
    # Holes taken by post holders bolted straight to the table: known before any base is placed.
    claimed: dict[tuple[float, float], str] = {}
    for el in mounted:
        if "base" not in el.mount:
            x, y = posts[el.name]
            # A hole within _TOL lies among the near ones, and two holes are never both that close.
            near = all_holes if all_holes is not None else list(_holes_near(table, x, y, _TOL))
            if not near:
                continue
            h = min(near, key=lambda h: math.dist(h, (x, y)))
            if math.dist(h, (x, y)) <= _TOL:
                claimed.setdefault(h, el.name)
    holders = {}
    for el in mounted:
        holder = catalog.load_part(el.mount["post_holder"])["mechanical"]
        base_t = catalog.load_part(el.mount["base"])["mechanical"]["thickness"] if "base" in el.mount else 0.0
        x, y = posts[el.name]
        holders[el.name] = Shape(el.name, "post_holder", el.mount["post_holder"], (x, y, z0 + base_t + holder["height"] / 2),
                                 (holder["diameter"], holder["diameter"], holder["height"]), 0.0, round=True)
    placed: list[Shape] = []
    out: dict[str, tuple[list | None, float]] = {}  # element -> (its hole, or None, and the base's direction)
    for el in sorted((el for el in mounted if "base" in el.mount), key=lambda el: el.name):
        pn = el.mount["base"]
        base = catalog.load_part(pn)["mechanical"]
        x, y = posts[el.name]
        flat = math.hypot(el.axis[0], el.axis[1])
        ux, uy = (el.axis[0] / flat, el.axis[1] / flat) if flat > 1e-9 else (1.0, 0.0)
        near = all_holes if all_holes is not None else _holes_near(table, x, y, base["reach_max"])
        reach = [h for h in near if base["reach_min"] <= math.dist(h, (x, y)) <= base["reach_max"]]
        if not reach:
            direction = math.atan2(uy, ux) + math.pi / 2 if el.base_deg is None else math.radians(el.base_deg)
            diagnostics.append(f"'{el.name}': no table hole is within reach of its {pn} base slot "
                               f"({base['reach_min']:g} to {base['reach_max']:g} mm from the post at [{x:.4g}, {y:.4g}]).")
            out[el.name] = (None, direction)
            placed.append(_base_shape(el.name, pn, base, x, y, z0, direction))
            continue
        others = [(o, upright(o)) for o in fixed + [s for n, s in holders.items() if n != el.name]]
        neighbours = placed
        if not exhaustive:
            # Every base shape at a hole lies in this circle about the post: a body whose footprint circle is apart
            # from it does not overlap the base at any hole (penetration <= 0), so it changes no sum, worst or test.
            off = base["length"] / 2 - base.get("hole_from_end", base["width"] / 2)
            reach_r = abs(off) + math.hypot(base["length"], base["width"]) / 2 + 1e-6

            def within(s):
                return math.hypot(s.center[0] - x, s.center[1] - y) < reach_r + _footprint_radius(s)

            others = [(o, u) for o, u in others if within(u)]
            neighbours = [b for b in placed if within(b)]

        def judge(h):
            """For hole h: (the hard overlaps summed in mm, the deepest of them, what that one is, the deepest overlap
            with a base already placed)."""
            s = _base_shape(el.name, pn, base, x, y, z0, math.atan2(h[1] - y, h[0] - x))
            worst = _overrun(s, table)
            total, what = worst, "the table edge"
            for o, u in others:
                depth = penetration(s, u)
                if depth > TOUCH_MM:
                    total += depth
                    if depth > worst:
                        worst, what = depth, describe(o)
            soft = max((penetration(s, b) for b in neighbours), default=0.0)
            return total, worst, what, soft

        judged = {h: judge(h) for h in reach}

        def bad(h):
            return judged[h][0] > TOUCH_MM

        if el.base_deg is not None:
            want = math.radians(el.base_deg)

            def off_angle(h):
                d = (math.atan2(h[1] - y, h[0] - x) - want) % (2 * math.pi)
                return min(d, 2 * math.pi - d)

            hole = min(reach, key=lambda h: (round(off_angle(h), 6), round(math.dist(h, (x, y)), 6), h))
        else:
            def score(h):
                d = math.dist(h, (x, y))
                along = abs((h[0] - x) * ux + (h[1] - y) * uy) / d
                return (bad(h), round(judged[h][0], 3) if bad(h) else 0.0, h in claimed, judged[h][3] > TOUCH_MM,
                        round(along, 3), round(d, 3), h)

            hole = min(reach, key=score)
        direction = math.atan2(hole[1] - y, hole[0] - x)
        if bad(hole):
            _, depth, what, _ = judged[hole]
            clear = sorted({_angle_deg(math.atan2(h[1] - y, h[0] - x)) for h in reach if not bad(h)})
            how = "past the edge of the table by" if what == "the table edge" else f"into {what} by"
            if el.base_deg is not None:
                fix = (f"Set 'base_deg' to one of {', '.join(f'{d:g}' for d in clear)} (clear directions), or move "
                       f"'{el.name}'." if clear else f"No reachable hole is clear; move '{el.name}'.")
                diagnostics.append(f"'{el.name}': its {pn} base, turned to {_angle_deg(direction):g} deg (the hole at "
                                   f"[{hole[0]:g}, {hole[1]:g}], nearest 'base_deg' {el.base_deg:g}), reaches {how} "
                                   f"{depth:.2f} mm. {fix}")
            else:
                diagnostics.append(f"'{el.name}': no table hole within reach of its {pn} base slot keeps the base clear; "
                                   f"the best, turned to {_angle_deg(direction):g} deg (the hole at [{hole[0]:g}, "
                                   f"{hole[1]:g}]), reaches {how} {depth:.2f} mm. Move '{el.name}' by at least that much "
                                   "away from it, or use a stack without a base.")
        out[el.name] = (list(hole), direction)
        placed.append(_base_shape(el.name, pn, base, x, y, z0, direction))
        claimed.setdefault(hole, el.name)
    return out
