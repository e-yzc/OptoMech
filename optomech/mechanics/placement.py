"""Where each mounting base goes: the table hole its slot is bolted to and the way it points (`_placement`), judged
on the holes and bodies near its post. The cache in front of it (`_place_bases`, `_PLACEMENTS`) is in the package
`__init__`, where `build` calls it."""

from __future__ import annotations

from .._native import native
from ..parts import catalog
from .primitives import prism_footprint
from .shapes import Shape, describe, upright
from .stacks import _clamp_shapes, _mount_offsets, clamp_extent, placeholder, placeholder_holder


def _post_axis(el) -> tuple[float, float]:
    """Where the post of a mounted element stands in the table plane."""
    mount_pn = el.mount.get("optic_mount", el.part)
    mount = placeholder_holder(el) if placeholder(el) else catalog.load_part(mount_pn)["mechanical"]
    if mount.get("style") == "clamp":
        across, up = clamp_extent(el, mount_pn, mount, f"element '{el.name}' mount")
        bottom = el.position[2] - up / 2 - mount["base_height"]
        return _clamp_shapes(el, mount_pn, mount, across, up, bottom)[1]
    if el.type == "prism" and mount.get("style") == "platform":
        return prism_footprint(el)[0]
    _, (x, y), _ = native.mount_pose(el.position, el.axis, *_mount_offsets(el, mount))
    return x, y


def _base_shape(name: str, pn: str, base: dict, x: float, y: float, z0: float, direction: float) -> Shape:
    """A mounting base under the post at (x, y), its slot turned to `direction` (radians from +x about z)."""
    return Shape(name, "base", pn, *native.base_body(base, (x, y), z0, direction))


def _overrun(s: Shape, table: dict) -> float:
    return native.body_overrun(s, table)


def _angle_deg(a: float) -> float:
    """An angle in radians as degrees in [0, 360), rounded for a report."""
    return native.base_angle(a)


def _placement(scene, table: dict, fixed: list[Shape], diagnostics: list[str], exhaustive: bool = False) -> dict:
    """Place the bases with the same search used by standalone traces. Format the diagnostics here."""
    mounted = [el for el in scene.elements if el.mount is not None]
    rows = []
    for el in mounted:
        holder = catalog.load_part(el.mount["post_holder"])["mechanical"]
        base = catalog.load_part(el.mount["base"])["mechanical"] if "base" in el.mount else None
        rows.append((el.name, _post_axis(el), el.axis, holder["diameter"], holder["height"], base, el.base_deg))

    placements = native.place_bases(table, rows, [upright(s) for s in fixed], exhaustive)
    out: dict[str, tuple[list | None, float]] = {}
    for i in sorted(range(len(mounted)), key=lambda i: mounted[i].name):
        el = mounted[i]
        base = rows[i][5]
        if base is None:
            continue
        pn = el.mount["base"]
        x, y = rows[i][1]
        hole, direction, depth, obstacle, angles = placements[i]
        out[el.name] = (hole, direction)
        if hole is None:
            diagnostics.append(f"'{el.name}': no table hole is within reach of its {pn} base slot "
                               f"({base['reach_min']:g} to {base['reach_max']:g} mm from the post at [{x:.4g}, {y:.4g}]).")
        elif depth:
            if obstacle < 0:
                what = "the table edge"
            elif obstacle < len(fixed):
                what = describe(fixed[obstacle])
            else:
                other = mounted[obstacle - len(fixed)]
                what = f"the post holder of '{other.name}' ({other.mount['post_holder']})"
            clear = sorted({_angle_deg(a) for a in angles})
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
    return out
