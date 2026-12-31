"""Trace and cache the bench shown for a scene file or a recorded tool call."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import sys
import tempfile
import threading
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import yaml

from ..engine.trace import TraceResult, ghost_orders, trace
from ..parts import catalog
from ..scene import WAVE_MIN_RAYS, Scene, SceneError, check_rays, scene_from_dict, set_rays
from ..scene.articulation import ADJUSTMENT_FIELDS
from ..scene.derive import POSE_KEYS, Nominal, _same
from ..scene.values import _axis
from ..scene.yaml_input import load_yaml
from . import notes
from .editing import can_patch_data, change_structure, delete_components, numeric_draft, paste_components, patch_scene
from .payload import _clean, _source_of, build_payload, complete_collisions, ray_point
from .recording import Session

# How far apart two launches are: the distance of their start points plus this lever (mm) times the distance of their
# unit directions, so a point source's rays (one start, many directions) are told apart as well as a collimated one's.
_LAUNCH_LEVER_MM = 100.0


class _Launches:
    """Each traced ray's launch: its first segment's start point and direction, wavelength and source. A note pinned
    to a ray keeps its launch, so it finds the same ray again once the ray ids move (a source's `rays` changed)."""

    def __init__(self, res: TraceResult):
        first = np.nonzero(res.seg_bounce == 0)[0]
        ids, at = np.unique(res.seg_ray[first], return_index=True)  # the first bounce-0 segment of each ray
        rows = first[at]
        d = res.seg_end[rows] - res.seg_start[rows]
        n = np.linalg.norm(d, axis=1, keepdims=True)
        self.ids, self.point, self.wavelength = ids, res.seg_start[rows], res.seg_wavelength_nm[rows]
        self.dir = np.divide(d, n, out=np.zeros_like(d), where=n > 0)
        firsts, names = _source_of(res)
        self.source = [names[int(np.searchsorted(firsts, r, side="right")) - 1] if firsts.size else None
                       for r in ids.tolist()]

    def of(self, ray_id: int) -> dict | None:
        """The launch of a ray, as a note's anchor keeps it; None for a ray with no recorded first segment."""
        k = int(np.searchsorted(self.ids, ray_id))
        if k >= self.ids.size or self.ids[k] != ray_id:
            return None
        # These numbers identify the launch, even for two rays just straddling an edge. Round only for display.
        return {"source": self.source[k], "point_mm": self.point[k].tolist(),
                "dir": self.dir[k].tolist(), "wavelength_nm": float(self.wavelength[k])}

    def match(self, launch: dict, ray_id: int | None = None) -> tuple[int, float] | None:
        """The ray launched nearest to `launch` (of its source and wavelength), and how far off (mm, with the
        direction weighed by _LAUNCH_LEVER_MM); `ray_id` wins a tie. None when no ray of that source and wavelength
        was traced."""
        ok = np.abs(self.wavelength - float(launch.get("wavelength_nm", np.nan))) < 1e-6
        if launch.get("source") is not None:
            ok &= np.array([s == launch["source"] for s in self.source], dtype=bool)
        if not ok.any():
            return None
        cost = (np.linalg.norm(self.point - np.asarray(launch["point_mm"], dtype=float), axis=1)
                + _LAUNCH_LEVER_MM * np.linalg.norm(self.dir - np.asarray(launch["dir"], dtype=float), axis=1))
        cost[~ok] = np.inf
        best = int(np.argmin(cost))
        k = int(np.searchsorted(self.ids, ray_id)) if ray_id is not None else -1
        if 0 <= k < self.ids.size and self.ids[k] == ray_id and cost[k] == cost[best]:
            best = k
        return int(self.ids[best]), float(cost[best])


class StaleVersion(SceneError):
    """A request made for a version of the scene (or of a step) that is no longer the one traced here: the page that
    sent it shows an older bench and must load the scene again before it asks about rays, ghosts, beams or notes."""


def _drawing_order(scene: Scene, show: bool | None) -> int:
    """Follow the scene unless the viewer explicitly requests or hides the ghost layer."""
    if show is None:
        return ghost_orders(scene)
    return (ghost_orders(scene) or 2) if show else 0


class Traced:
    """One scene as shown: the scene, its trace, its payload, and the beam images drawn of it."""

    def __init__(self, scene: Scene, res: TraceResult, raw: dict | None, *, defer_collisions: bool = False):
        self.scene, self.res = scene, res
        self.draft_base: dict | None = None
        self.payload = build_payload(scene, res, raw=raw, defer_collisions=defer_collisions)
        if raw and "optimize" in raw:
            self.payload["optimization"] = _clean(raw["optimize"])
        if raw and "tolerancing" in raw:
            self.payload["tolerancing"] = yaml.safe_dump(raw["tolerancing"], sort_keys=False, allow_unicode=True)
        self.frames = notes.element_frames(scene)
        self.beams: dict[str, bytes] = {}
        self.measurements: dict[str, tuple[tuple, dict]] = {}
        self._launches: _Launches | None = None

    @cached_property
    def ghost_drawing(self) -> TraceResult:
        """Keep only the extra drawing segments for this version, leaving the report and scene untouched."""
        if self.res.ghost_order:
            return self.res
        reflected = trace(self.scene, device=self.res.device, ghost_order=_drawing_order(self.scene, True))
        return replace(self.res, ghost_order=reflected.ghost_order, ghost_segments=reflected.ghost_segments)

    @cached_property
    def draft_nominal(self) -> Nominal:
        """Keep reusable geometry and packing private to this saved version, without viewer ray overrides."""
        assert self.draft_base is not None
        return Nominal(self.draft_base)

    @property
    def launches(self) -> _Launches:
        if self._launches is None:
            self._launches = _Launches(self.res)
        return self._launches

    def beam_png(self, detector: str) -> bytes:
        """The `beam` command's image of the traced field at a detector, drawn once."""
        if detector not in self.beams:
            from .render import beam_hits, render_beam

            hits = beam_hits(self.scene, self.res, detector)
            with tempfile.TemporaryDirectory() as tmp:
                path = render_beam(self.scene, hits, detector, Path(tmp) / "beam.png", result=self.res)
                self.beams[detector] = Path(path).read_bytes()
        return self.beams[detector]

    def placed(self, all_notes: list[dict]) -> list[dict]:
        return notes.place(all_notes, self.frames, lambda i, b, t, branch: ray_point(self.res, i, b, t, branch, self.scene),
                           match_ray=lambda launch, i: self.launches.match(launch, i))


def _build_scene(data: dict, rays: int | None, allow_large: bool, *, nominal: Nominal | None = None) -> Scene:
    scene = scene_from_dict(data) if nominal is None else nominal.copy(data)
    if rays is not None:
        set_rays(scene, rays)
    check_rays(scene, allow_large)
    return scene


def trace_document(data: dict, rays: int | None, device: str, allow_large: bool = False, *,
                   defer_collisions: bool = False) -> Traced:
    scene = _build_scene(copy.deepcopy(data), rays, allow_large)
    return Traced(scene, trace(scene, device=device, ghost_order=ghost_orders(scene)), data,
                  defer_collisions=defer_collisions)


def _trace_yaml(text: str, label: str, mapping_error: str, rays: int | None, device: str,
                allow_large: bool = False, *, drawing: _Drawing | None = None, defer_collisions: bool = False) -> Traced:
    try:
        data = load_yaml(text)
    except yaml.YAMLError as e:
        raise SceneError(f"{label} is not valid YAML: {e}") from None
    if not isinstance(data, dict):
        raise SceneError(mapping_error)
    # Validate the actual serialized candidate and rebuild all mechanics and reports.
    # A sampled drawing or a draft without requested reflections cannot supply a save.
    if (drawing is not None and drawing.rays == rays and drawing.device == device
            and drawing.preview.res.ghost_order == ghost_orders(drawing.preview.scene)
            and _same(data, drawing.data)):
        scene = _build_scene(copy.deepcopy(data), rays, allow_large)
        traced = Traced(scene, drawing.preview.res, data, defer_collisions=defer_collisions)
    else:
        traced = trace_document(data, rays, device, allow_large, defer_collisions=defer_collisions)
    if can_patch_data(text):
        traced.draft_base = data
    return traced


@dataclass
class Preview:
    scene: Scene
    res: TraceResult
    mount_updates: dict | None = None
    measurements: dict[str, tuple[tuple, dict]] = field(default_factory=dict)
    field_ray_limit: int | None = None


class _Drawing(NamedTuple):
    key: str
    ghosts: bool | None
    preview: Preview
    data: dict
    rays: int | None
    device: str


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
    from ..mechanics.selection import suggest_mounts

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
               "optimize": "optimization", "tolerancing": "tolerance study"}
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


def _tolerance_text(text: str, spec: str) -> str:
    from .editing import _put

    if not isinstance(spec, str):
        raise SceneError("Expected a tolerance specification.")
    try:
        block = load_yaml(spec)
        if not isinstance(block, dict) or not block:
            raise SceneError("Enter errors and requirements in the tolerance specification.")
        candidate = _put(text, yaml.compose(text, Loader=yaml.SafeLoader), "tolerancing", block)
        if load_yaml(candidate) != {**load_yaml(text), "tolerancing": block}:
            raise SceneError("Could not isolate the tolerance specification.")
        return candidate
    except yaml.YAMLError as exc:
        raise SceneError(str(exc)) from None


class _SceneDoc:
    """A scene file, traced again whenever it is saved. A version that cannot be traced keeps the last good trace
    (the page keeps showing it), so `traced` and `traced_version` always name the same bench."""

    kind = "scene"

    def __init__(self, scene_path: Path, rays: int | None, device: str, allow_large: bool = False):
        self.path, self.rays, self.device, self.allow_large = scene_path, rays, device, allow_large
        self.lock = threading.Lock()
        self._collision_lock = threading.Lock()
        self.version: str | None = None
        self.body: dict = {}
        self.traced: Traced | None = None
        # One settled drawing per active document. Quick frames and measurement-only
        # traces lack information needed to inspect individual ray paths.
        self._drawing: _Drawing | None = None
        self.traced_version: str | None = None  # the version `traced` was traced from
        self.notes_path = notes.sidecar_path(scene_path)
        self.original = ""
        self.solution: tuple[str, str, str] | None = None
        self.solving = threading.Lock()
        self.undo: deque[SavedEdit] = deque(maxlen=50)
        self.redo: deque[SavedEdit] = deque(maxlen=50)
        # Single-file viewers share a local URL. Identify the design without exposing its path.
        self.design_id = hashlib.sha256(os.fsencode(scene_path.resolve())).hexdigest()

    def release_trace(self) -> None:
        """Keep the saved edit history but drop an inactive design's trace and display data."""
        with self.lock:
            self.traced = self.traced_version = None
            self._drawing = None
            self.body = {}

    def opening_drawing(self) -> dict | None:
        """Non-interactive first frame. The normal current() call still owns all validation and reporting."""
        with self.lock:
            if self.body:
                return None
        try:
            version = str(self.path.stat().st_mtime_ns)
            data = load_yaml(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            scene = _build_scene(data, self.rays, self.allow_large)
            _sample_drawing(scene, 9)
            result = trace(scene, device=self.device, wave=False, ghost_order=0)
            sketch = build_payload(scene, result, drawing_only=True)
            if str(self.path.stat().st_mtime_ns) == version:
                return {"version": version, "opening": True, **sketch}
        except Exception:
            # A failed approximation must never prevent a full trace or mask its diagnostics.
            return None
        return None

    def checked_payload(self, version: str) -> dict:
        """Serialize CAD requests per design without holding up edits, previews or optical reads."""
        with self._collision_lock:
            traced = self.traced_at(version=version)
            if traced.payload["report"]["collisions"] is not None:
                return traced.payload
            checked = complete_collisions(traced.scene, traced.payload)
            with self.lock:
                if self.traced is not traced or self.version != version:
                    raise StaleVersion("The design changed during the collision check.")
                self._check_disk(self.path, version)
                self.body = traced.payload = checked
            return checked

    def current(self, step: int | None = None, have: str | None = None, *, defer_collisions: bool = False) -> dict:
        with self.lock:
            try:
                version = str(self.path.stat().st_mtime_ns)
            except FileNotFoundError:
                return {"version": "missing", "error": f"scene file not found: {self.path}"}
            if version != self.version or not self.body:
                self._drawing = None
                if version != self.version:
                    self.version = version
                    self.undo.clear()
                    self.redo.clear()
                try:
                    self.original = self.path.read_bytes().decode("utf-8")
                    traced = _trace_yaml(
                        self.original, str(self.path),
                        "scene file must be a mapping with 'sources' and 'elements'", self.rays, self.device,
                        self.allow_large, defer_collisions=defer_collisions,
                    )
                    self.traced, self.traced_version = traced, version
                    self.body = traced.payload
                except (SceneError, catalog.CatalogError, RuntimeError) as e:
                    self.body = {"error": str(e)}
                except (OSError, UnicodeDecodeError) as e:
                    self.body = {"error": f"cannot read the scene file {self.path}: {e}"}
                except Exception as e:  # a fault of the engine, not of the scene
                    # Shown on the page all the same, so that the page never keeps the scene before this edit as if
                    # it were this one; the traceback goes to the terminal that runs the viewer.
                    traceback.print_exc(file=sys.stderr)
                    self.body = {"error": f"the engine failed on this version of the scene ({type(e).__name__}: {e}); "
                                          "this is a fault in OptoMech, not a mistake in the scene: please report "
                                          "it with the scene file"}
            data = {"version": version, "mode": "scene", "file": self.path.name, **self.body,
                    "editor": {"undo": bool(self.undo), "redo": bool(self.redo), "rays": self.rays,
                               "undo_scope": self.undo[-1].scope if self.undo else None,
                               "redo_scope": self.redo[-1].scope if self.redo else None,
                               "design_id": self.design_id,
                               "deletions": [e.deletion for e in self.undo if e.deletion],
                               "restored": [e.deletion["id"] for e in self.redo if e.deletion]}}
        if not defer_collisions and "report" in data and data["report"]["collisions"] is None:
            data.update(self.checked_payload(version))
        return data

    def _check_disk(self, path: Path, version: str | None) -> None:
        if (not version or version != self.traced_version or version != self.version
                or str(path.stat().st_mtime_ns) != version or path.read_bytes() != self.original.encode()):
            raise StaleVersion("Scene changed on disk. Review the new version before editing.")

    def _replacement(self, request: dict) -> str:
        candidate = change_structure(self.original, {**request, "op": "replace"})
        return _resolve_auto_mounts(candidate, {request["name"]})[0]

    def preview_replacement(self, request: dict, version: str | None) -> list[dict]:
        """Compare the actual candidate including automatically selected mount parts."""
        def entry(text: str) -> dict:
            return next(el for el in load_yaml(text)["elements"] if el["name"] == request["name"])

        with self.lock:
            self._check_disk(self.path, version)
            candidate = self._replacement(request)
            before, after = entry(self.original), entry(candidate)
        return [{"field": key, "before": before.get(key), "after": after.get(key),
                 "requires_ack": key in before and key != "part"}
                for key in sorted(before.keys() | after.keys())
                if key not in before or key not in after or before[key] != after[key]]

    def check_delete(self, names: list[str], version: str | None) -> None:
        """Resolve references before confirmation, without touching history or disk."""
        with self.lock:
            self._check_disk(self.path, version)
            candidate = delete_components(self.original, names)
        _build_scene(load_yaml(candidate), self.rays, self.allow_large)

    def preview(self, request: dict, version: str | None, *, ray_budget: int | None = None,
                draw_rays: bool = False, include_ghosts: bool | None = None,
                quick_field: bool = False, moving: bool = False) -> Preview | None:
        """Reuse a settled drawing first. A moving quick profile may wait for that drawing."""
        if request.get("op") not in ("save", "mounts"):
            raise SceneError("Only pending property edits can be previewed.")
        # Preserve order, numeric types and the distinction between true and 1.
        key = json.dumps((version, self.rays, self.device, request)) if ray_budget is None else None
        with self.lock:
            self._check_disk(self.path, version)
            if self._drawing and self._drawing.key == key and (not draw_rays or self._drawing.ghosts == include_ghosts):
                return self._drawing.preview
            original = self.original
            saved = self.traced
        data = None
        nominal = None
        if saved is not None and saved.draft_base is not None and request["op"] == "save":
            changes = _draft_entries(request)
            if _pose_draft(saved, changes):
                nominal = saved.draft_nominal
            data = numeric_draft(nominal.data if nominal else saved.draft_base, changes,
                                 resolve_mounts=ray_budget is None, share_unchanged=nominal is not None)
        mount_updates = None
        if data is None:
            nominal = None
            candidate, moved = _mount_draft(original, request)
            if ray_budget is None:
                candidate, mount_updates = _resolve_auto_mounts(candidate, moved)
            data = load_yaml(candidate)
        scene = _build_scene(data, self.rays, self.allow_large, nominal=nominal)
        field_ray_limit = None
        if quick_field and not draw_rays:
            allowed = _quick_field_allowed(scene)
            if not allowed and moving:
                return None
            if allowed and scene.sources[0].rays > _QUICK_FIELD_RAYS:
                field_ray_limit = _QUICK_FIELD_RAYS
                scene = replace(scene, sources=[replace(scene.sources[0], rays=field_ray_limit)])
        if ray_budget is not None:
            if not draw_rays or type(ray_budget) is not int or ray_budget < 1:
                raise SceneError("A drawing preview needs a positive integer ray budget.")
            _sample_drawing(scene, ray_budget)
        # Only a settled drawing can request ghost paths.
        result = trace(scene, device=self.device, record_segments=draw_rays,
                       wave=False if ray_budget is not None else None,
                       ghost_order=_drawing_order(scene, include_ghosts) if draw_rays and ray_budget is None else 0)
        if nominal is not None:
            _detach_draft(scene)
        preview = Preview(scene, result, mount_updates, field_ray_limit=field_ray_limit)
        with self.lock:
            self._check_disk(self.path, version)
            if draw_rays and key is not None:
                self._drawing = _Drawing(key, include_ghosts, preview, data, self.rays, self.device)
        return preview

    def mount_scene(self, request: dict, version: str | None) -> Scene:
        """Read a saved or numerically edited bench for mount selection without tracing it."""
        if request.get("op") not in ("save", "mounts"):
            raise SceneError("Choose pending property edits or a mount proposal.")
        with self.lock:
            self._check_disk(self.path, version)
            original = self.original
        candidate, moved = _mount_draft(original, request, allow_empty=True)
        data = load_yaml(candidate)
        automatic = {spec["name"]: spec for spec in data["elements"] or []
                     if spec["name"] in moved and "mount_locks" in spec}
        scene = _selector_scene(data, automatic)
        with self.lock:
            self._check_disk(self.path, version)
        return scene

    def tolerance(self, request: dict, version: str | None) -> dict:
        """Trace a versioned placement draft without modifying the document or its undo history."""
        from ..tolerancing import ToleranceStudy, tolerance_report

        if not self.solving.acquire(blocking=False):
            raise SceneError("A study or optimization is already running for this design.")
        try:
            with self.lock:
                self._check_disk(self.path, version)
                original = self.original
            draft, moved = _mount_draft(original, {"entries": request.get("entries")}, allow_empty=True)
            if moved:
                draft = _resolve_auto_mounts(draft, moved)[0]
            if "spec" in request:
                draft = _tolerance_text(draft, request["spec"])
            study = ToleranceStudy(draft)
            seed = request.get("seed", 0)
            compensate = request.get("compensate", False)
            if type(compensate) is not bool:
                raise SceneError("Expected a compensation switch.")
            method = request.get("method", "sensitivity")
            if method == "sensitivity":
                result = study.sensitivity(compensate=compensate)
            elif method == "monte_carlo":
                result = study.monte_carlo(request.get("samples", 1000), seed=seed, compensate=compensate)
            elif method == "replay":
                result = study.monte_carlo(1, seed=seed, first=request["index"], details=True, compensate=compensate)
            elif method in ("worst_case", "robust_design", "allocate"):
                result = getattr(study, method)(seed=seed, compensate=compensate)
            else:
                raise SceneError("Unknown tolerance method.")
            response = {"result": result, "html": tolerance_report(result), "csv": tolerance_report(result, "csv")}
            with self.lock:
                self._check_disk(self.path, version)
            return response
        finally:
            self.solving.release()

    def optimize(self, request: dict, version: str | None) -> dict:
        """Compute a preview outside the document lock. Only the server can supply solved YAML."""
        from ..optimize.solver import as_angles, optimize

        iterations = request.get("iterations", 40)
        if type(iterations) is not int or not 1 <= iterations <= 200:
            raise SceneError("Choose 1 to 200 iterations.")
        if not self.solving.acquire(blocking=False):
            raise SceneError("An optimization is already running for this design.")
        try:
            with self.lock:
                self._check_disk(self.path, version)
                original = self.original
                self.solution = None
            draft, moved_before = _mount_draft(original, request, allow_empty=True)
            initial = _resolve_auto_mounts(draft, moved_before)[0] if moved_before else draft
            before = load_yaml(initial)
            settings = before.get("optimize") or {}
            if not settings or request.get("quick"):
                settings = {"targets": [{"at": request["detector"], "measure": "rms_radius_mm"}]}
            variables = request.get("variables", settings.get("variables"))
            if variables is None:
                variables = [{"of": request["move"], "vary": request["vary"], "range": request["range"]}]
            if not isinstance(variables, list) or not variables or not all(isinstance(v, dict) for v in variables):
                raise SceneError("Choose at least one degree of freedom.")
            settings = {**settings, "variables": variables}
            # Solver angles must be explicit scalars. Work on a private copy so a
            # vector axis remains a vector when the draft is eventually saved.
            working = copy.deepcopy(before)
            # The solver writes explicit numeric literals. Preserve the original YAML
            # and insert only changed offsets when the operator accepts the draft.
            mounted = {e["name"]: e for e in working["elements"] if e.get("mount")}
            for v in variables:
                if (isinstance(v.get("vary"), str) and v["vary"] in ADJUSTMENT_FIELDS
                        and isinstance(v.get("of"), str) and v["of"] in mounted):
                    mounted[v["of"]].setdefault(v["vary"], 0.)
            as_angles({"elements": [*working["elements"], *working["sources"]]}, variables)
            source = initial if working == before else yaml.safe_dump(working, sort_keys=False)
            remounted = False
            changes: list[dict] = []

            def finalize(text: str, moved: set[str]) -> str:
                nonlocal remounted, changes
                changes = _optimizer_changes(before, load_yaml(text), variables)
                patched = _apply_drafts(draft, changes)
                resolved, _ = _resolve_auto_mounts(patched, moved_before | moved)
                remounted = resolved != patched
                return resolved

            result, candidate = optimize(source, max_iterations=iterations, allow_large=self.allow_large,
                                         settings=settings, rays=self.rays, finalize=finalize)
            if remounted:
                result["remounted"] = True
                # Slopes used the original mounting hardware.
                result.pop("sensitivity", None)
                if result.get("merit", {}).get("end", 0) is None:
                    result["valid"] = False
            with self.lock:
                self._check_disk(self.path, version)
                if "entries" in request:
                    result["entries"] = changes if result.get("valid", True) and result.get("feasible", True) else []
                elif candidate != original and result.get("valid", True) and result.get("feasible", True):
                    token = hashlib.sha256(candidate.encode()).hexdigest()
                    self.solution = (self.version or "", token, candidate)
                    result["token"] = token
            return result
        finally:
            self.solving.release()

    def edit(self, request: dict, version: str | None, *, defer_collisions: bool = False) -> str:
        """Trace first, then publish a single undoable change against the displayed file."""
        with self.lock:
            path = self.path.resolve(strict=True)

            self._check_disk(path, version)
            op = request.get("op")
            if op == "optimize":
                if not self.solution or self.solution[:2] != (version, request.get("token")):
                    raise SceneError("Run the optimizer again for the current design.")
                candidate = self.solution[2]
            elif op == "tolerancing":
                from ..tolerancing import ToleranceStudy

                candidate = _tolerance_text(self.original, request["spec"])
                ToleranceStudy(candidate)  # Verify the native schema and nominal geometry before publishing.
            elif op == "edit":
                candidate = patch_scene(self.original, request)
                if request["group"] == "elements":
                    candidate, _ = _resolve_auto_mounts(candidate, {request["name"]})
            elif op == "delete":
                candidate = delete_components(self.original, request.get("names", []))
            elif op == "replace":
                candidate = self._replacement(request)
            elif op == "paste":
                candidate, moved = paste_components(self.original, request)
                candidate, _ = _resolve_auto_mounts(candidate, moved)
            elif op in ("add", "mount", "direction", "diffraction"):
                candidate = change_structure(self.original, request)
            elif op in ("save", "mounts"):
                candidate, moved = _mount_draft(self.original, request)
                candidate, _ = _resolve_auto_mounts(candidate, moved)
            elif op == "undo" and self.undo:
                candidate = self.undo[-1].text
            elif op == "redo" and self.redo:
                candidate = self.redo[-1].text
            else:
                raise SceneError("No such edit available.")
            traced = _trace_yaml(candidate, str(path), "Expected a scene mapping.", self.rays, self.device,
                                 self.allow_large, drawing=self._drawing if op in ("save", "mounts") else None,
                                 defer_collisions=defer_collisions)
            scope = (self.undo[-1].scope if op == "undo" else
                     self.redo[-1].scope if op == "redo" else _edit_scope(request))
            with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
                tmp.write(candidate.encode())
                tmp.close()
                saved_mtime = os.stat(tmp.name).st_mtime_ns
                os.chmod(tmp.name, stat.S_IMODE(path.stat().st_mode))
                self._check_disk(path, version)
                os.replace(tmp.name, path)
            if op == "undo":
                self.redo.append(SavedEdit(self.original, self.undo.pop().deletion, scope))
            else:
                if op == "redo":
                    deletion = self.redo.pop().deletion
                else:
                    self.redo.clear()
                    deletion = {"id": str(saved_mtime), "names": request["names"]} if op == "delete" else None
                self.undo.append(SavedEdit(self.original, deletion, scope))
            self.original = candidate
            self._drawing = None
            self.solution = None
            self.traced, self.body = traced, traced.payload
            self.version = self.traced_version = str(saved_mtime)
            return self.version

    def check(self, step: int | None, version: str | None) -> None:
        """Raise StaleVersion unless `version` (the one a page draws; None: not pinned) is the version traced here.
        The file is not read again: a page answered from the trace it shows is never answered from a newer file."""
        with self.lock:
            self._verify(version)

    def _verify(self, version: str | None) -> None:  # with the lock held
        if version is not None and version != self.traced_version:
            raise StaleVersion(f"the scene changed: the page shows version {version} of {self.path.name}, the viewer "
                               f"has traced {self.traced_version or 'no version'} since; load the scene again")

    def traced_at(self, step: int | None = None, version: str | None = None) -> Traced:
        """The trace shown: of exactly `version` where it is given (else StaleVersion), else of the file as it is
        now (the last good trace where that version could not be traced)."""
        if version is None:
            self.current()
        with self.lock:
            self._verify(version)
            traced = self.traced
        if traced is None:
            raise SceneError("the scene has not been traced: fix the error the page shows")
        return traced


class StepSequence(Protocol):
    @property
    def count(self) -> int: ...


class ReplayDoc[Replay: StepSequence]:
    """Base for document providers serving cached, traced steps to the viewer."""

    kind: str

    def __init__(self, folder: Path, rays: int | None, device: str, replay: Replay, notes_path: Path):
        self.folder, self.rays, self.device = folder, rays, device
        self.replay: Replay = replay
        self.lock = threading.Lock()
        self.cache: dict[int, Traced | str] = {}
        self.notes_path = notes_path
        self.metadata = folder / f"{self.kind}.json"
        self.mtime = self.metadata.stat().st_mtime_ns
        # A version from earlier in this run is valid while its step still displays the same bench.
        self.epoch = self.mtime
        self._timeline = 0  # a late call can change the panel without changing the bench

    def _step(self, step: int | None) -> int:
        count = self.replay.count
        return count if step is None else max(0, min(int(step), count))

    def _refresh(self) -> None:
        try:
            mtime = self.metadata.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if mtime != self.mtime:
            self.mtime = mtime
            self._reload()

    def _reload(self) -> None:
        raise NotImplementedError

    def _version_key(self, k: int) -> str:
        """Identify the requested step and the bench to display in _current."""
        return str(k)

    def _verify(self, k: int, version: str | None) -> None:  # with the lock held, after _refresh
        """Raise StaleVersion unless `version` (the one a page draws; None: not pinned) is of step k of this run."""
        key = self._version_key(k)
        if version is not None:
            stamp, _, shown = version.partition("-")
            m, _, timeline = stamp.partition(":")
            if not (m.isdigit() and timeline.isdigit() and self.epoch <= int(m) <= self.mtime and shown == key):
                raise StaleVersion(f"the {self.kind} changed: the page shows version {version}, not step {k} of the "
                                   f"{self.kind} in {self.folder.name} now; load the step again")

    def check(self, step: int | None, version: str | None) -> None:
        with self.lock:
            self._refresh()
            self._verify(self._step(step), version)

    def _current(self, step: int) -> dict:
        raise NotImplementedError

    def current(self, step: int | None = None, have: str | None = None) -> dict:
        """The step shown, or only {'version', 'unchanged'} where `have` (the version the page holds) is still it: an
        idle page's poll checks only file and directory stamps."""
        with self.lock:
            self._refresh()
            k = self._step(step)
            key = self._version_key(k)
            version = f"{self.mtime}:{self._timeline}-{key}"
            if have == version:
                return {"version": version, "unchanged": True}
            return {"version": version, "bench_version": key, "mode": self.kind, **self._current(k)}


class _SessionDoc(ReplayDoc[Session]):
    """A recorded agent session (optomech.view.recording): step k shows the bench as it stood after the k-th tool
    call, traced when first shown and kept per bench (calls that change nothing share one trace)."""

    kind = "session"

    def __init__(self, folder: Path, rays: int | None, device: str, allow_large: bool = False):
        super().__init__(folder, rays, device, Session(folder), folder / "session.notes.yaml")
        self.allow_large = allow_large
        self._shown: dict[int, int | None] = {}
        self._digests: dict[int, str] = {}

    def _reload(self) -> None:
        run = self.replay.identity, self.replay.meta.get("started")
        self.replay.refresh()
        self._shown.clear()
        if (self.replay.identity, self.replay.meta.get("started")) != run:
            self.cache.clear()
            self._digests.clear()
            self.epoch = self.mtime

    def _version_key(self, k: int) -> str:
        # The recorder publishes whole files by rename. A late step can replace a fallback without a
        # session.json edit. Resolve once per request so verification and inspection use the same trace.
        try:
            stamp = (self.folder / "steps").stat().st_mtime_ns
        except FileNotFoundError:
            stamp = 0
        if stamp != self._timeline:
            self._shown.clear()
            self._timeline = stamp
        if k not in self._shown:
            got = self.replay.bench_at(k)
            if got is None:
                self._shown[k] = None
            else:
                j, text = got
                digest = hashlib.sha256(text.encode()).hexdigest()
                if digest != self._digests.get(j):
                    try:
                        self.cache[j] = _trace_yaml(text, f"the scene of step {j}",
                                                    "this step needs a mapping with 'sources' and 'elements'",
                                                    self.rays, self.device, self.allow_large)
                    except (SceneError, catalog.CatalogError, RuntimeError) as e:
                        self.cache[j] = str(e)
                    self._digests[j] = digest
                self._shown[k] = j
        bench = self._shown[k]
        key = "none" if bench is None else f"{bench}-{self._digests[bench]}"
        return f"{self.replay.identity}-{k}-{key}"

    def _current(self, k: int) -> dict:
        shown = self.replay.step(k) or {"k": k}
        call = {key: shown.get(key) for key in ("say", "tool", "ok", "error", "at")}
        args = dict(shown.get("args") or {})
        if isinstance(args.get("scene_yaml"), str):
            args["scene_yaml"] = f"(the scene: {len(args['scene_yaml'].splitlines())} lines, drawn on the bench)"
        result = shown.get("result")
        if isinstance(result, dict) and isinstance(result.get("scene_yaml"), str):
            result = {**result, "scene_yaml": "(the solved scene, drawn on the bench)"}
        bench = self._shown[k]
        got = None if bench is None else self.cache[bench]
        body = ({"error": "no bench yet: the agent has not written a scene by this step"} if got is None
                else {"error": got} if isinstance(got, str) else got.payload)
        session = {**self.replay.summary(), "step": k, "call": call, "args": args, "result": result,
                   "bench_step": bench}
        return {"file": self.folder.name, **body, "session": _clean(session)}

    def traced_at(self, step: int | None = None, version: str | None = None) -> Traced:
        """The bench of a step, traced; where `version` is given, only if it is still that step's (else StaleVersion)."""
        with self.lock:
            self._refresh()
            k = self._step(step)
            self._verify(k, version)
            bench = self._shown[k]
            got = None if bench is None else self.cache[bench]
        if not isinstance(got, Traced):
            raise SceneError(f"step {step} has no bench that could be traced")
        return got
