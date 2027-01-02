"""Read YAML nodes and apply numeric edits while retaining formatting."""

from __future__ import annotations

import copy
import math

import yaml

from ...parts import catalog
from ...scene import SceneError
from ...scene.articulation import ADJUSTMENT_FIELDS
from ...scene.build import _SOURCE_TYPES

OPTIC_KINDS = {"lens", "mirror", "detector", "filter", "beamsplitter", "waveplate", "prism", "grating",
               "block", "faraday_rotator", "polarizer"}
HARDWARE = {"optic_mount": "mount", "post": "post", "post_holder": "post_holder", "base": "base", "adapter": "adapter"}
SOURCE_FIELDS = {"collimated": "diameter", "gaussian": "waist_diameter", "point": "half_angle_deg"}
VECTORS = {"position", "axis", "size"}
SCALARS = {"yaw_deg", "pitch_deg", "roll_deg", "rotation_deg", "diameter", "wavelength_nm", "power", "rays",
           "order", "groove_deg", "sound_deg", "cylinder_deg", "rf_mhz",
           "fast_axis_deg", "transmission_axis_deg", "opening",
           "waist_position", "half_angle_deg", "waist_diameter", "divergence_deg", "na", "focal_length",
           "thickness", "clear_aperture", *ADJUSTMENT_FIELDS}


def _mapping(node) -> dict:
    if not isinstance(node, yaml.MappingNode):
        return {}
    return {k.value: v for k, v in node.value if isinstance(k, yaml.ScalarNode)}


def _has_aliases(text: str) -> bool:
    return "*" in text and any(isinstance(token, yaml.AliasToken) for token in yaml.scan(text, Loader=yaml.SafeLoader))


def _root(text: str):
    # An edit to an aliased literal may affect multiple scene entries.
    if _has_aliases(text):
        raise SceneError("Edit scenes with YAML aliases in your text editor.")
    return yaml.compose(text, Loader=yaml.SafeLoader)


def can_patch_data(text: str) -> bool:
    """Merged keys and explicit tags may lose their editing semantics when loaded."""
    return "<<" not in text and "!" not in text and not _has_aliases(text)


def _numeric(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_wavelengths(value) -> None:
    numbers = value if isinstance(value, list) else [value]
    if not numbers or not all(_numeric(n) and n > 0 for n in numbers):
        raise SceneError("Enter positive wavelengths in nm.")


def _edit_fields(request: dict) -> tuple[str, str, dict]:
    group, name, changes = request.get("group"), request.get("name"), request.get("changes")
    if group not in ("elements", "sources") or not isinstance(name, str) or not isinstance(changes, dict) or not changes:
        raise SceneError("Select a source or element and change an existing property.")
    return group, name, changes


def editable_defaults(group: str, entry: dict) -> dict[str, float]:
    """Only settings the scene may insert without overriding a part specification."""
    defaults: dict[str, float] = {}
    if "axis" not in entry and ("yaw_deg" in entry or "pitch_deg" in entry):
        defaults.update(yaw_deg=0, pitch_deg=0)
    kind = entry.get("type")
    if group == "sources":
        if kind in _SOURCE_TYPES:
            defaults["power"] = 1
            if kind != "rays":
                defaults["rays"] = _SOURCE_TYPES[kind][2]
            if kind == "gaussian":
                defaults["waist_position"] = 0
    else:
        if "mount" in entry:
            defaults.update(dict.fromkeys(ADJUSTMENT_FIELDS, 0.))
        params = catalog.element_params(entry["part"]) if entry.get("part") else {}
        kind = params.get("type", kind)
        if kind == "lens" and "cylinder_deg" in params:
            defaults["cylinder_deg"] = params["cylinder_deg"]
        if kind == "prism":
            defaults["roll_deg"] = params.get("roll_deg", 0)
        if kind == "grating":
            defaults["groove_deg"] = params.get("groove_deg", 0)
        if kind == "aom":
            defaults["sound_deg"] = params.get("sound_deg", 0)
        if kind in ("aom", "phase_plate") and "orders" not in entry:
            defaults["order"] = params.get("order", 1)
    return {k: v for k, v in defaults.items() if k not in entry}


def numeric_draft(data: dict, changes: list[dict], *, resolve_mounts: bool,
                  share_unchanged: bool = False) -> dict | None:
    """Preview numeric literals and supported implicit settings.

    Keep the original type when numbers compare equal, just as patch_scene does. In particular,
    an unchanged integer ray count must not turn into a float during a multi-property edit.
    A prepared scene can read unchanged entries directly, including large explicit launch lists.
    """
    draft = data.copy() if share_unchanged else copy.deepcopy(data)
    for request in changes:
        group, name, edits = _edit_fields(request)
        entries = [i for i, entry in enumerate(draft[group] or []) if entry.get("name") == name]
        if len(entries) != 1:
            return None
        i = entries[0]
        if share_unchanged:
            if draft[group] is data[group]:
                draft[group] = list(data[group])
            draft[group][i] = draft[group][i].copy()
        entry = draft[group][i]
        if resolve_mounts and group == "elements" and "mount_locks" in entry:
            return None
        for key, value in edits.items():
            old = entry.get(key)
            if group == "sources" and key == "wavelength_nm" and key in entry:
                _check_wavelengths(value)
                if old != value:
                    entry[key] = copy.copy(value)
            elif key in VECTORS and isinstance(old, list) and isinstance(value, list):
                if len(old) != len(value) or len(value) != (2 if key == "size" else 3):
                    return None
                if not all(map(_numeric, old)) or not all(map(_numeric, value)):
                    return None
                entry[key] = [a if a == b else b for a, b in zip(old, value, strict=True)]
            elif key in SCALARS and _numeric(value) and (
                    _numeric(old) or (key not in entry and key in editable_defaults(group, entry))):
                if old != value:
                    entry[key] = value
            else:
                return None
    return draft


def patch_scene(text: str, request: dict) -> str:
    group, name, changes = _edit_fields(request)
    entries = _mapping(_root(text)).get(group)
    if not isinstance(entries, yaml.SequenceNode):
        raise SceneError("No editable entries.")
    matches = [m for m in map(_mapping, entries.value) if getattr(m.get("name"), "value", None) == name]
    if len(matches) != 1:
        raise SceneError("Select a uniquely named scene entry.")
    edits = []
    for key, value in changes.items():
        node = matches[0].get(key)
        if group == "sources" and key == "wavelength_nm" and node is not None:
            _check_wavelengths(value)
            if yaml.safe_load(text[node.start_mark.index:_value_end(node)]) != value:
                edits.append((node.start_mark.index, _value_end(node), _literal(value).removesuffix("\n...")))
            continue
        if node is None and _numeric(value):
            entry = {k: getattr(v, "value", None) for k, v in matches[0].items()}
            if key in editable_defaults(group, entry):
                target = next(n for n in entries.value if getattr(_mapping(n).get("name"), "value", None) == name)
                text = _put(text, target, key, value)
                return patch_scene(text, request)
        if key in VECTORS and isinstance(node, yaml.SequenceNode) and isinstance(value, list) and len(value) == (2 if key == "size" else 3):
            pairs = zip(node.value, value, strict=True)
        elif key in SCALARS:
            pairs = zip([node], [value], strict=True)
        else:
            raise SceneError(f"Cannot edit {key}.")
        for scalar, number in pairs:
            if (not isinstance(scalar, yaml.ScalarNode) or scalar.tag not in ("tag:yaml.org,2002:int",
                    "tag:yaml.org,2002:float") or not _numeric(number)):
                raise SceneError(f"{key} requires finite numeric literals.")
            if yaml.safe_load(scalar.value) == number:
                continue
            replacement = str(number)
            if "e" in replacement and "." not in replacement:
                replacement = replacement.replace("e", ".0e")  # PyYAML requires a decimal point
            edits.append((scalar.start_mark.index, scalar.end_mark.index, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _literal(value) -> str:
    return yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=10000, allow_unicode=True).strip()


def _value_end(node) -> int:
    if isinstance(node, yaml.MappingNode) and not node.flow_style:
        return _value_end(node.value[-1][1])
    if isinstance(node, yaml.SequenceNode) and not node.flow_style:
        return _value_end(node.value[-1])
    return node.end_mark.index


def _put(text: str, node, key: str, value: dict | list | bool | str | float) -> str:
    """Replace an explicit mapping value, or insert one before the first key."""
    literal = _literal(value).removesuffix("\n...")
    existing = _mapping(node).get(key)
    if existing is not None:
        return text[:existing.start_mark.index] + literal + text[_value_end(existing):]
    start = node.value[0][0].start_mark.index
    separator = ", " if node.flow_style else ("\r\n" if "\r\n" in text else "\n") + " " * node.start_mark.column
    return text[:start] + key + ": " + literal + separator + text[start:]
