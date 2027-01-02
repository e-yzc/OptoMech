"""Apply workbench edits to the relevant nodes of a scene document."""

from __future__ import annotations

import math

import yaml

from ...parts import catalog
from ...scene import SceneError
from ...scene.articulation import ADJUSTMENT_FIELDS
from ...scene.yaml_input import load_yaml
from .numeric_edits import HARDWARE as HARDWARE
from .numeric_edits import OPTIC_KINDS, SOURCE_FIELDS, _literal, _mapping, _put, _root, _value_end
from .numeric_edits import can_patch_data as can_patch_data
from .numeric_edits import editable_defaults as editable_defaults
from .numeric_edits import numeric_draft as numeric_draft
from .numeric_edits import patch_scene as patch_scene


def catalog_items() -> list[dict]:
    items = []
    for part in catalog.list_parts():
        if part["source"].get("synthetic"):
            continue
        if part["kind"] not in OPTIC_KINDS | set(HARDWARE.values()) | {"breadboard"}:
            continue
        mech = part["mechanical"]
        optical = part.get("optical", {})
        items.append({
            **{key: part[key] for key in ("part_number", "vendor", "kind", "description")},
            **{key: mech[key] for key in ("size", "diameter", "optic_diameter", "also_holds", "style",
                                          "cube_side", "length", "height",
                                          "width", "thickness") if key in mech},
            **{key: optical[key] for key in ("size", "cube_side", "coating", "wavelength_range_nm", "coating_lines_nm", "lines_per_mm", "reflects",
                                              "hole_range", "material") if key in optical},
            "efl": part.get("nominal", {}).get("efl"),
        })
    return items


def _part(number, kinds) -> dict:
    if not isinstance(number, str) or not number:
        raise SceneError("Choose a part from the catalog.")
    part = catalog.load_part(number)
    if part["source"].get("synthetic") or part["kind"] not in kinds:
        raise SceneError(f"Choose a vendor part of type {', '.join(sorted(kinds))}.")
    return part


def _delete_key(text: str, node, key: str) -> str:
    """Delete an entry from a block or flow mapping without rewriting its neighbors."""
    index = next((i for i, (label, _) in enumerate(node.value) if label.value == key), None)
    if index is None:
        return text
    label, value = node.value[index]
    start, end = label.start_mark.index, _value_end(value)
    if node.flow_style:
        next_start = node.value[index + 1][0].start_mark.index if index + 1 < len(node.value) else node.end_mark.index
        previous_end = _value_end(node.value[index - 1][1]) if index else start
        # The adjacent comma can sit on another line, with comments in between.
        delimiters = [(token.start_mark.index, token.end_mark.index)
                      for token in yaml.scan(text, Loader=yaml.SafeLoader) if isinstance(token, yaml.FlowEntryToken)]
        comma = next((span for span in delimiters if end <= span[0] < next_start), None)
        if comma is not None:
            return text[:start] + text[end:comma[0]] + text[comma[1]:]
        comma = next((span for span in delimiters if previous_end <= span[0] < start), None)
        if comma is not None:
            return text[:comma[0]] + text[comma[1]:start] + text[end:]
        return text[:start] + text[end:]
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    if not text[line_start:start].strip():
        return text[:line_start] + text[line_end + 1 if line_end >= 0 else len(text):]
    # The key follows a sequence dash. Keep the dash on its own line.
    newline_start = line_end - int(text[line_end - 1] == "\r") if line_end >= 0 else len(text)
    return text[:start].rstrip(" ") + text[newline_start:]


def _element_node(root, name):
    entries = _mapping(root).get("elements")
    if not isinstance(entries, yaml.SequenceNode):
        raise SceneError("Select an existing element.")
    matches = [node for node in entries.value if getattr(_mapping(node).get("name"), "value", None) == name]
    if len(matches) != 1:
        raise SceneError("Select a uniquely named element.")
    return matches[0]


def _mount(text: str, root, request: dict) -> str:
    name = request.get("name")
    target = _element_node(root, name)
    stack = request.get("mount")
    if not isinstance(stack, dict) or not {"post", "post_holder"} <= stack.keys() or stack.keys() - HARDWARE.keys():
        raise SceneError("Choose a post and post holder.")
    parts = {role: _part(number, {HARDWARE[role]})["part_number"] for role, number in stack.items()}
    text = _put(text, target, "mount", parts)
    text = _delete_key(text, _element_node(_root(text), name), "mount_locks")
    if "table" not in _mapping(root):
        board = _part(request.get("board"), {"breadboard"})
        table = {"part": board["part_number"], "corner": request.get("corner", [-112.5, -137.5])}
        text = _put(text, yaml.compose(text, Loader=yaml.SafeLoader), "table", table)
    return text


def change_mounts(text: str, request: dict) -> str:
    """Apply complete resolved stacks and their locks as one edit."""
    items = request.get("items")
    if not isinstance(items, list) or (not items and request.get("table") is None):
        raise SceneError("Choose one or more elements to mount or unmount.")
    root = _root(text)
    table_field = _mapping(root).get("table")
    table_spec = request.get("table")
    board = _mapping(table_field).get("part")
    board_part = getattr(board, "value", None)
    if table_spec is not None:
        if (not isinstance(table_spec, dict) or set(table_spec) - {"part", "corner"}
                or not isinstance(table_spec.get("part"), str)):
            raise SceneError("Choose a breadboard and its corner.")
        try:
            replacement = catalog.load_part(table_spec["part"], "breadboard")
        except catalog.CatalogError as exc:
            raise SceneError(str(exc)) from exc
        if board_part:
            if catalog.is_synthetic(board_part) != catalog.is_synthetic(replacement["part_number"]):
                raise SceneError("Keep generated and commercial hardware separate.")
            # Preserve comments, the board origin and the block/flow style.
            text = _put(text, table_field, "part", replacement["part_number"])
            if "corner" in table_spec:
                text = _put(text, _mapping(_root(text))["table"], "corner", table_spec["corner"])
        else:
            text = _put(text, root, "table", table_spec)
        board_part = replacement["part_number"]
    seen: set[str] = set()
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str) or "mount" not in item
                or item["name"] in seen):
            raise SceneError("Specify a stack or removal once for each element.")
        name, mount, locks = item["name"], item["mount"], item.get("locks", [])
        seen.add(name)
        target = _element_node(_root(text), name)
        if mount is None:
            for key in ("mount", "mount_locks", "base_deg", *ADJUSTMENT_FIELDS):
                text = _delete_key(text, _element_node(_root(text), name), key)
            continue
        if (not isinstance(mount, dict) or not {"post", "post_holder"} <= mount.keys()
                or mount.keys() - HARDWARE.keys()):
            raise SceneError(f"'{name}': choose a post and post holder and valid hardware roles.")
        if (not isinstance(locks, list) or any(not isinstance(role, str) or role not in HARDWARE for role in locks)
                or len(locks) != len(set(locks))):
            raise SceneError(f"'{name}': locks must list distinct hardware roles.")
        parts, vendors = {}, set()
        for role, number in mount.items():
            if not isinstance(number, str) or not number:
                raise SceneError(f"'{name}': choose catalog hardware for {role}.")
            part = catalog.load_part(number, HARDWARE[role])
            vendors.add(part["vendor"])
            parts[role] = part["part_number"]
        optic = _mapping(target).get("part")
        if optic is not None:
            vendors.add(catalog.load_part(optic.value)["vendor"])
        if board_part:
            vendors.add(catalog.load_part(board_part, "breadboard")["vendor"])
        if "Generic" in vendors and len(vendors) > 1:
            raise SceneError(f"'{name}': choose an optic, hardware and breadboard from one vendor.")
        text = _put(text, target, "mount", parts)
        text = _put(text, _element_node(_root(text), name), "mount_locks", locks)
        if "base" not in parts:
            text = _delete_key(text, _element_node(_root(text), name), "base_deg")
    return text


def _new_entry(request: dict) -> dict:
    name, position, yaw = request.get("name"), request.get("position"), request.get("yaw_deg", 0)
    if not isinstance(name, str) or not name.strip():
        raise SceneError("Enter a name.")
    if (not isinstance(position, list) or len(position) != 3
            or not all(type(x) in (float, int) and math.isfinite(x) for x in [*position, yaw])):
        raise SceneError("Enter a position and yaw.")
    if request["op"] == "paste":
        entry = request.get("entry")
        if not isinstance(entry, dict):
            raise SceneError("Copy a component first.")
        return {**entry, "name": name.strip(), "position": position}
    entry = {"name": name.strip(), "position": position, "yaw_deg": yaw}
    if request.get("type") == "monitor":
        shape = {"size": request["size"]} if "size" in request else {"diameter": request["diameter"]}
        return {**entry, "type": "monitor", "pitch_deg": request.get("pitch_deg", 0),
                "direction": request.get("direction", "forward"), **shape}
    if request.get("group") == "sources":
        kind = request.get("type")
        if kind not in SOURCE_FIELDS:
            raise SceneError("Choose a source type.")
        field = SOURCE_FIELDS[kind]
        if kind == "collimated" and request.get("diffraction") is True:
            entry["diffraction"] = True
        return {**entry, "type": kind, field: request[field],
                **{k: request[k] for k in ("wavelength_nm", "power", "rays", "pitch_deg") if k in request}}
    part = _part(request.get("part"), OPTIC_KINDS)
    entry["part"] = part["part_number"]
    if "pitch_deg" in request:
        pitch = request["pitch_deg"]
        if type(pitch) not in (int, float) or not math.isfinite(pitch):
            raise SceneError("Enter a finite pitch.")
        entry["pitch_deg"] = pitch
    if part["kind"] == "grating":
        entry.update(order=request.get("order", 1), groove_deg=request.get("groove_deg", 0))
    elif part["kind"] == "waveplate":
        entry["fast_axis_deg"] = request.get("fast_axis_deg", 0)
    elif part["kind"] == "polarizer":
        entry["transmission_axis_deg"] = request.get("transmission_axis_deg", 0)
    elif "hole_range" in part.get("optical", {}):
        entry["opening"] = request.get("opening", part["optical"]["hole_range"][1])
    return entry


def delete_components(text: str, names: list[str]) -> str:
    """Remove named entries without serializing the rest of the user's scene."""
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise SceneError("Select components to delete.")
    remaining = set(names)
    if len(remaining) != len(names):
        raise SceneError("Select each component only once.")
    root = _mapping(_root(text))
    expected = load_yaml(text)
    tokens = list(yaml.scan(text, Loader=yaml.SafeLoader))
    edits = []
    for group in ("elements", "sources"):
        seq = root.get(group)
        if not isinstance(seq, yaml.SequenceNode):
            continue
        removed = []
        for i, node in enumerate(seq.value):
            name = getattr(_mapping(node).get("name"), "value", None)
            if name in remaining:
                removed.append(i)
                remaining.remove(name)
        if not removed:
            continue
        selected = set(removed)
        expected[group] = [item for i, item in enumerate(expected[group]) if i not in selected]
        empty = len(removed) == len(seq.value)
        if empty and group == "sources":
            raise SceneError("Keep at least one source in the scene.")
        if seq.flow_style:
            # Remove each mapping and its following comma. A trailing comma is legal YAML.
            commas = [t.start_mark.index for t in tokens if isinstance(t, yaml.FlowEntryToken)]
            for i in removed:
                node = seq.value[i]
                end = node.end_mark.index
                limit = seq.value[i+1].start_mark.index if i+1 < len(seq.value) else seq.end_mark.index
                edits.append((node.start_mark.index, end, ""))
                comma = next((c for c in commas if end <= c < limit), None)
                if comma is not None:
                    edits.append((comma, comma+1, ""))
        else:
            dashes = [t.start_mark.index for t in tokens if isinstance(t, yaml.BlockEntryToken)
                      and seq.start_mark.index <= t.start_mark.index < seq.end_mark.index
                      and t.start_mark.column == seq.start_mark.column]
            if len(dashes) != len(seq.value):
                raise SceneError("Edit this list in the YAML file.")
            for i in removed:
                start = text.rfind("\n", 0, dashes[i]) + 1
                end = text.find("\n", _value_end(seq.value[i]))
                replacement = ""
                if empty and i == 0:
                    replacement = "  []" + ("\r\n" if "\r\n" in text else "\n")
                edits.append((start, end + 1 if end >= 0 else len(text), replacement))
    if remaining:
        raise SceneError("Cannot delete these entries directly: " + ", ".join(sorted(remaining)))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    # Refuse unusual layouts if a splice would alter any unselected value.
    if load_yaml(text) != expected:
        raise SceneError("Could not preserve the remaining scene. Edit this list in the YAML file.")
    return text


def _replace_optic(text: str, root, request: dict) -> str:
    """Change the prescription in place, preserving identity, placement and hardware."""
    name = request.get("name")
    node = _element_node(root, name)
    fields = _mapping(node)
    current = fields.get("part")
    kind = catalog.load_part(current.value)["kind"] if current else getattr(fields.get("type"), "value", None)
    part = _part(request.get("part"), OPTIC_KINDS)
    if part["kind"] != kind:
        raise SceneError("Choose a replacement in the same category.")
    if current and current.value == part["part_number"]:
        raise SceneError("Choose a different part.")
    # For an inline prescription the catalog takes over the optical data.
    # Leave catalog placement options (flips, orders, rotation etc.) intact.
    if current and "cylinder_deg" in fields and "cylinder_deg" not in part.get("optical", {}):
        text = _delete_key(text, node, "cylinder_deg")
        node = _element_node(_root(text), name)
    if not current:
        keep = {"name", "type", "position", "axis", "yaw_deg", "pitch_deg", "mount", "mount_locks", "base_deg",
                "flip", "roll_deg", "fast_axis_deg", "transmission_axis_deg", "groove_deg", "orders", "second_order"}
        if kind == "grating":
            keep.add("order")
        if "cylinder_deg" in part.get("optical", {}):
            keep.add("cylinder_deg")
        for key in fields.keys() - keep - ADJUSTMENT_FIELDS:
            text = _delete_key(text, node, key)
            node = _element_node(_root(text), name)
    if kind == "block":
        # Adjustable irises and fixed pinholes share a category. Only irises take an opening.
        limits = part.get("optical", {}).get("hole_range")
        if limits:
            lo, hi = limits
            old = yaml.safe_load(fields["opening"].value) if "opening" in fields else None
            opening = request.get("opening", old if old is not None and lo <= old <= hi else hi)
            if isinstance(opening, bool) or not isinstance(opening, (int, float)) or not lo <= opening <= hi:
                raise SceneError(f"Choose an opening from {lo:g} to {hi:g} mm.")
            text = _put(text, node, "opening", opening)
        else:
            text = _delete_key(text, node, "opening")
        node = _element_node(_root(text), name)
    return _put(text, node, "part", part["part_number"])


def change_structure(text: str, request: dict) -> str:
    """Edit scene entries without rewriting unrelated YAML."""
    root = _root(text)
    if request["op"] == "replace":
        return _replace_optic(text, root, request)
    if request["op"] in ("direction", "diffraction"):
        key = request["op"]
        if key == "direction":
            group, kind = "elements", "monitor"
            if request.get(key) not in ("both", "forward", "backward"):
                raise SceneError("Choose forward, backward or both.")
        else:
            group, kind = "sources", "collimated"
            if type(request.get(key)) is not bool:
                raise SceneError("Choose whether to trace diffraction.")
        for node in _mapping(root)[group].value:
            fields = _mapping(node)
            if (getattr(fields.get("name"), "value", None) == request.get("name")
                    and getattr(fields.get("type"), "value", None) == kind):
                return _put(text, node, key, request[key])
        raise SceneError(f"Select a {kind} entry.")
    if request["op"] == "mount":
        return _mount(text, root, request)
    if request["op"] == "mounts":
        return change_mounts(text, request)
    group = request.get("group", "elements")
    if group not in ("sources", "elements"):
        raise SceneError("Choose sources or elements.")
    return _insert_entries(text, root, group, [_new_entry(request)])


def paste_components(text: str, request: dict) -> tuple[str, set[str]]:
    """Prepare the entire selection before the document traces or publishes it."""
    items = request.get("items", [request])  # Older clients send a single entry.
    if not isinstance(items, list) or not items:
        raise SceneError("Copy a component first.")
    groups: dict[str, list[dict]] = {"sources": [], "elements": []}
    for item in items:
        if not isinstance(item, dict) or item.get("group", "elements") not in ("sources", "elements"):
            raise SceneError("Choose sources or elements.")
        groups[item.get("group", "elements")].append(_new_entry({**item, "op": "paste"}))
    for group, entries in groups.items():
        if entries:
            text = _insert_entries(text, _root(text), group, entries)
    return text, {entry["name"] for entry in groups["elements"]}


def _insert_entries(text: str, root, group: str, entries: list[dict]) -> str:
    node = _mapping(root).get(group)
    if not isinstance(node, yaml.SequenceNode):
        raise SceneError(f"Expected a {group} list.")
    lines = [_literal(entry) for entry in entries]
    if node.flow_style:
        start = node.end_mark.index - 1
        separator = ", " if node.value and not text[:start].rstrip().endswith(",") else ""
        return text[:start] + separator + ", ".join(lines) + text[start:]
    start = node.start_mark.index
    newline = "\r\n" if "\r\n" in text else "\n"
    indent = " " * node.start_mark.column
    return text[:start] + "".join("- " + line + newline + indent for line in lines) + text[start:]
