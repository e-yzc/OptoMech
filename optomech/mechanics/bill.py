"""Price the optics and mounting hardware of a scene."""

from .._native import native
from ..parts import catalog
from .stacks import placeholder


def parts_list(scene) -> dict:
    from ..scene.fiber_ports import hardware_scene

    scene = hardware_scene(scene)
    used: dict[str, list[str]] = {}
    unlisted = []
    for el in scene.elements:
        if el.type == "monitor":  # not hardware
            continue
        if el.part:
            used.setdefault(el.part.upper(), []).append(el.name)
        else:
            unlisted.append(el.name)
        for pn in (el.mount or {}).values():
            used.setdefault(pn.upper(), []).append(el.name)
        fiber = el.mode_field.fiber if el.mode_field is not None else None
        if el.fiber_port and el.fiber_port.cable:
            fiber = el.fiber_port.cable["part"]
        if fiber:  # a detector's catalog fibre: a line of its own, used by that detector
            used.setdefault(fiber.upper(), []).append(el.name)
    unlisted += [f"{src.name} (generic laser box)" for src in scene.sources if src.body]
    for name, members in scene.cages.items():
        unlisted.append(f"{name} (custom cage: 1 base, 4 rods, {2 * len(members)} clamps)")
    unlisted += [f"{el.name} (placeholder holder for {el.part}: no part number, no price; choose a holder)"
                 for el in scene.elements if placeholder(el)]
    if scene.table:
        used.setdefault(scene.table["part"].upper(), []).append("table")
    items = []
    for key, names in used.items():
        record = catalog.load_part(key)
        price = (record.get("commercial") or {}).get("price_usd")
        item = {
            "part_number": record["part_number"], "vendor": record["vendor"],
            "kind": record["kind"], "description": record["description"], "used_by": names,
            "orderable": not record["source"].get("synthetic", False),
            "price_usd": price,
        }
        items.append(item)
    return native.parts_bill(items, unlisted)
