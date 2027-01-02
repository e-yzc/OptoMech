"""Prepare interactive numeric, mount and optimizer drafts."""

from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np

from ...scene import WAVE_MIN_RAYS, Scene, SceneError, scene_from_dict
from ...scene.articulation import ADJUSTMENT_FIELDS
from ...scene.derive import POSE_KEYS
from ...scene.values import _axis
from ...scene.yaml_input import load_yaml
from .document_trace import Traced
from .editing import change_structure, patch_scene


def _pose_draft(traced: Traced, changes: list[dict]) -> bool:
    """Cages and solver bounds need validation at the new placement."""
    scene = traced.scene
    return (not scene.cages and scene.optimize is None and not any(s.bundle is not None for s in scene.sources)
            and not any(e.adjustment for e in scene.elements)
            and all(e.get("group") == "elements" and isinstance(e.get("changes"), dict)
                    and e["changes"].keys() <= POSE_KEYS for e in changes))


def _detach_draft(scene: Scene) -> None:
    """Leave the packing cache behind after tracing. Only immutable optical values may be shared by previews."""
    scene.nominal = None
    scene.table = copy.deepcopy(scene.table)
    scene.obstacles = copy.deepcopy(scene.obstacles)
    for i, original in enumerate(scene.elements):
        el = scene.elements[i] = copy.copy(original)
        el.mount = copy.copy(el.mount)
        el.surfaces = [copy.copy(surface) for surface in el.surfaces]
        el.edge = copy.copy(el.edge)


def _sample_drawing(scene: Scene, ray_budget: int) -> None:
    """Resample each beam around its chief ray. Preserve explicit weighted launch rows."""
    for src in scene.sources:
        if src.given is None and ray_budget == 9:
            angles = np.arange(8) * (np.pi / 4)
            src.preview_pupil = np.vstack(([0, 0], np.column_stack((np.cos(angles), np.sin(angles)))))
            src.rays = 9
        elif src.given is None:
            limit = max(ray_budget, WAVE_MIN_RAYS) if src.wave else ray_budget
            src.rays = min(src.rays, limit)


_QUICK_FIELD_RAYS = 900


def _quick_field_allowed(scene: Scene) -> bool:
    """Only resample a simple scalar Gaussian. Splits and fibre coupling need the full launch."""
    if len(scene.sources) != 1 or scene.polarized:
        return False
    src = scene.sources[0]
    return (src.type == "gaussian" and src.given is None and src.aim is None and src.bundle is None
            and src.spectral_parent is None and src.linewidth_mhz is None and not src.diffraction
            and all(el.type in ("lens", "mirror", "block", "detector", "monitor") and el.mode_field is None
                    for el in scene.elements))


def _draft_entries(request: dict, *, allow_empty: bool = False) -> list[dict]:
    changes = request.get("entries")
    if changes is None and allow_empty:
        return []
    if not isinstance(changes, list) or (not allow_empty and not changes) or not all(isinstance(e, dict) for e in changes):
        raise SceneError("No pending edits.")
    return changes


def _apply_drafts(text: str, changes: list[dict]) -> str:
    for change in changes:
        text = patch_scene(text, change)
    return text


def _mount_draft(text: str, request: dict, *, allow_empty: bool = False) -> tuple[str, set[str]]:
    op = request.get("op")
    changes = _draft_entries(request, allow_empty=allow_empty or op == "mounts")
    text = _apply_drafts(text, changes)
    moved = {change["name"] for change in changes if change["group"] == "elements"}
    if op == "mounts":
        text = change_structure(text, request)
        moved.difference_update(item["name"] for item in request["items"])
    return text, moved


def _selector_scene(data: dict, automatic: dict[str, dict]) -> Scene:
    """The selector can replace an unlocked carrier that no longer fits the draft optic."""
    try:
        return scene_from_dict(data)
    except SceneError:
        if not automatic:
            raise
    stripped = {"mount", "mount_locks", "base_deg", *ADJUSTMENT_FIELDS}
    scene = scene_from_dict({**data, "elements": [{k: v for k, v in spec.items() if k not in stripped}
                                                 if spec["name"] in automatic else spec for spec in data["elements"]]})
    for el in scene.elements:
        if el.name in automatic:
            spec = automatic[el.name]
            el.mount = spec["mount"]
            el.mount_locks = tuple(spec["mount_locks"])
            el.base_deg = spec.get("base_deg")
    return scene


def _resolve_auto_mounts(text: str, moved: set[str]) -> tuple[str, dict | None]:
    if not moved:
        return text, None
    data = load_yaml(text)
    automatic = {spec["name"]: spec for spec in data["elements"]
                 if spec["name"] in moved and "mount_locks" in spec and not ADJUSTMENT_FIELDS.intersection(spec)}
    if not automatic:
        return text, None
    from ...mechanics.selection import suggest_mounts

    scene = _selector_scene(data, automatic)
    locks = {name: {role: spec["mount"].get(role) for role in spec["mount_locks"]}
             for name, spec in automatic.items()}
    # An explicit base direction also pins the presence of a mounting base.
    for name, spec in automatic.items():
        if "base_deg" in spec:
            locks[name]["base"] = spec["mount"]["base"]
    plan = suggest_mounts(scene, sorted(automatic), locks=locks)
    changed = [{"name": item["name"], "mount": item["mount"], "locks": automatic[item["name"]]["mount_locks"]}
               for item in plan["items"] if item["mount"] and item["mount"] != automatic[item["name"]]["mount"]]
    if changed:
        text = change_structure(text, {"op": "mounts", "items": changed})
    return text, plan


def _optimizer_changes(before: dict, after: dict, variables: list[dict]) -> list[dict]:
    """Map solved numbers back into the editor's original pose representation."""
    fields: dict[str, set[str]] = {}
    for variable in variables:
        names = variable["of"]
        for name in names if isinstance(names, list) else [names]:
            key = variable["vary"]
            fields.setdefault(name, set()).add("position" if key in ("x", "y", "z", "along_axis") else key)
    entries = []
    for group in ("elements", "sources"):
        for old, new in zip(before[group], after[group], strict=True):
            name = old["name"]
            keys = fields.get(name, set())
            changes = {key: new[key] for key in keys if new[key] != old.get(key, 0)}
            if "axis" in old and keys.intersection(("yaw_deg", "pitch_deg")):
                changes.pop("yaw_deg", None)
                changes.pop("pitch_deg", None)
                direction = list(_axis(new, name))
                if not np.allclose(direction, _axis(old, name), atol=1e-13, rtol=0):
                    changes["axis"] = direction
            if changes:
                entries.append({"group": group, "name": name, "changes": changes})
    return entries


class SavedEdit(NamedTuple):
    text: str
    deletion: dict | None = None
    scope: dict | None = None


def _edit_scope(request: dict) -> dict:
    """Describe the next file write even after a viewer reload."""
    op = request["op"]
    actions = {"add": "addition of", "paste": "paste of", "replace": "replacement of",
               "delete": "deletion of", "mount": "mount change for", "mounts": "mount edit for",
               "direction": "direction change for", "diffraction": "diffraction change for",
               "optimize": "optimization"}
    if op == "delete":
        names = request["names"]
    elif op == "paste":
        names = [row["name"] for row in request.get("items", [request])]
    elif op in ("save", "mounts"):
        names = [row["name"] for row in request.get("entries") or []]
        if op == "mounts":
            names.extend(row["name"] for row in request["items"])
            if request.get("table"):
                actions["mounts"] = "breadboard change" if not names else "breadboard and mount changes for"
    elif op == "optimize":
        names = []
    else:
        names = [request["name"]] if "name" in request else []
    return {"action": actions.get(op, "saved changes to"), "names": list(dict.fromkeys(names))}
