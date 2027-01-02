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
from dataclasses import replace
from pathlib import Path

import yaml

from ..engine.trace import trace
from ..parts import catalog
from ..scene import Scene, SceneError
from ..scene.articulation import ADJUSTMENT_FIELDS
from ..scene.yaml_input import load_yaml
from .bench.document_trace import Preview as Preview
from .bench.document_trace import StaleVersion as StaleVersion
from .bench.document_trace import Traced as Traced
from .bench.document_trace import _build_scene, _Drawing, _drawing_order, _trace_yaml
from .bench.document_trace import trace_document as trace_document
from .bench.draft import (
    _QUICK_FIELD_RAYS,
    _apply_drafts,
    _detach_draft,
    _draft_entries,
    _edit_scope,
    _mount_draft,
    _optimizer_changes,
    _pose_draft,
    _quick_field_allowed,
    _resolve_auto_mounts,
    _sample_drawing,
    _selector_scene,
)
from .bench.draft import SavedEdit as SavedEdit
from .bench.editing import change_structure, delete_components, numeric_draft, paste_components, patch_scene
from .bench.payload import build_payload, complete_collisions
from .shared import notes
from .shared.replay import ReplayDoc as ReplayDoc
from .shared.replay import StepSequence as StepSequence
from .shared.replay import _SessionDoc as _SessionDoc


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
                result["search"]["model"] = None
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
