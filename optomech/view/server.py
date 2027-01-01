"""Serve one workspace, a single scene, or a recording.

The workspace lists and creates designs at /api/designs. Each /design/<filename>/ page uses
the same endpoints relative to its own URL, so each request identifies its document.

The HTTP handlers read the current scene or step from documents.py. The page draws the payload built in
payload.py and pins notes to points, elements, and rays. Notes live in a sidecar beside the scene or recording.

Hardware is drawn from the vendor STEP bodies when they are cached (`optomech fetch`). The page
asks for each part's triangles once, at /api/mesh, so a scene edit does not resend them.

Endpoints (JSON unless said): GET /api/scene[?step=k&have=version], /api/ray?id=N[&step=k&version=v&ghosts=1]
(one ray's path with optional view-only ghosts), /api/ghosts?layer=1[&step=k&version=v] (sampled ghost overlay),
/api/ghosts?id=N[&step=k&version=v] (all of one ray's saved ghost segments; the scene payload sends at most
`max_ghosts`), /api/beam?detector=NAME[&step=k&version=v] (PNG: the traced field, as the `beam` command draws it),
/api/notes[?step=k&version=v], /api/mesh?part=PN; POST /api/notes[?step=k&version=v] with
{"op": "create" | "update" | "delete", "note": {...}}. Updates and deletes must echo the note's id and revision.

POST /api/edit?version=v saves an edit to an open scene file or undoes or redoes one saved edit.
POST /api/preview?version=v measures draft entries without changing the file or the saved trace.
POST /api/mounts?version=v proposes hardware for the draft and previews the installed shapes.

v is the version the page draws (for a new note: the one it was pinned on). A request that names one is answered from
exactly that trace, or refused with status 409 and {"stale": true} where the scene file or the session has been traced
again since: the page then loads the scene again. Nothing is answered from a newer file than the bench shown.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import cast
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import yaml

from ..parts import catalog
from ..scene import SceneError
from . import notes
from .assets import THREE_MODULES, interface_files, revision
from .documents import StaleVersion, _SceneDoc, _SessionDoc
from .editing import HARDWARE, catalog_items

# The payload (what the page draws and inspects) is built in payload.py; its names are re-exported here.
from .payload import (  # noqa: F401
    _BODY,
    SEGMENT_STATUS,
    STOPS,
    _clean,
    _depth,
    _has_body,
    _lens_mesh,
    _polarization_of,
    _profile,
    _radius,
    _record_file,
    _source_of,
    _span,
    _surface_rows,
    build_payload,
    clean_drawing,
    detector_readouts,
    ghost_path,
    ghost_payload,
    mount_geometry,
    names_in,
    ray_path,
    ray_payload,
    ray_point,
    ray_status,
    record_summary,
)
from .recording import RecordingError
from .workspace import BUILD_ID, Workspace

_PAGE = Path(__file__).parent / "static" / "index.html"
RAY_FORMAT = "application/vnd.optomech.rays-v1"


def drawing_bytes(drawing: dict) -> tuple[bytes, str]:
    """Two row counts, seven little-endian doubles per row, then the JSON metadata.

    Ordinary JSON clients and non-finite coordinates keep their existing encoding.
    """
    if isinstance(drawing["segments"], np.ndarray) and isinstance(drawing["ghost_segments"], np.ndarray):
        metadata = dict(drawing)
        segments, ghosts = metadata.pop("segments"), metadata.pop("ghost_segments")
        # join accepts contiguous array buffers directly. Avoid two full
        # temporary byte strings for each interactive ray refresh.
        return b"".join((struct.pack("<II", len(segments), len(ghosts)), np.ascontiguousarray(segments),
                         np.ascontiguousarray(ghosts), json.dumps(clean_drawing(metadata)).encode())), RAY_FORMAT
    plain = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in drawing.items()}
    return json.dumps(clean_drawing(plain)).encode(), "application/json"


def _measurement(traced, kind: str, params: dict, moving: bool = False) -> dict:
    from ..analysis.field_quality import FIELD_QUALITIES
    from .profiles import physical_profile, profile
    from .throughput import relative_to, throughput

    source = params.get("source") or None
    name = params.get("detector") or ""
    model = params.get("model") or ("rays" if kind == "throughput" else "field")
    direction = params.get("direction") or ("forward" if model == "physical" else "both")
    quality = "full"
    if kind == "profile" and model in ("field", "physical"):
        quality = params.get("field_quality", "quick" if moving else "full")
        if quality not in (*FIELD_QUALITIES, "quick"):
            raise SceneError("Choose quick, fast, progressive or full for field_quality.")
        if quality == "progressive":  # The viewer makes separate requests for each stage.
            quality = "full"
        if moving and model == "physical":
            return {"deferred": True}
        if (moving and params.get("field_quality") == "quick"
                and traced.scene.with_direction(name, direction) is not traced.scene):
            # Selecting one crossing on a two-way monitor needs a separate trace.
            return {"deferred": True}
    # Keep one preview apart from the full profile. Publish (key, result)
    # together because requests may race.
    key: tuple = (source, direction, model, name, moving if kind == "profile" else False, quality)
    slot = "profile_preview" if quality != "full" else kind
    if kind == "profile" and model == "physical":
        # Preserve both grids when comparing with the ray or beamlet profile.
        slot = "physical_" + slot
        key = (*key, tuple((traced.scene.physical_field or {}).items()))
    cached = traced.measurements.get(slot)
    if kind == "throughput":
        reference = params.get("reference") or None
        if cached and cached[0] == key:
            return relative_to(cached[1], reference)
        reading = throughput(traced.scene, traced.res, source, reference, direction, model, moving=moving)
        traced.measurements[kind] = (key, reading)
        return reading
    if cached and cached[0] == key:
        return cached[1]
    if model == "physical":
        out = physical_profile(traced.scene, name, source, direction, preview=quality != "full")
    else:
        samples = {"quick": 65, "fast": 91, "full": 181}[quality]
        out = profile(traced.scene, traced.res, name, source, direction, model, samples=samples)
        if quality != "full":
            out.update(samples=samples, ray_limit=getattr(traced, "field_ray_limit", None))
    if quality != "full":
        out.update(field_quality=quality, provisional=True)
    out["position"] = next(list(e.position) for e in traced.scene.elements if e.name == name)
    out["launched_power"] = sum(s.power for s in traced.scene.sources if not source or s.name == source)
    traced.measurements[slot] = (key, out)
    return out


def _notes_label(doc) -> str:
    return f"session:{doc.replay.identity}" if doc.kind == "session" else doc.path.name


def _notes_for(doc, step: int | None, version: str | None = None) -> list[dict]:
    """The notes of the document, placed on what is shown (in a session: on the step's bench, its own notes
    first and flagged `here`, then those of other steps; also on a step without a bench). `version`: the version
    the page draws; one no longer traced raises StaleVersion."""
    doc.check(step, version)
    stored = [{**n, "revision": notes.revision(n)} for n in notes.read(doc.notes_path, _notes_label(doc))["notes"]]
    try:
        placed = doc.traced_at(step, version).placed(stored)
    except StaleVersion:
        raise
    except (SceneError, ValueError):
        placed = [{**n, "at_mm": n.get("point_mm"), "orphaned": True} for n in stored]
    if doc.kind == "session":
        k = doc._step(step)
        for n in placed:
            n["here"] = n.get("step", 0) == k
    return placed


def _edit_notes(doc, request: dict, step: int | None, version: str | None = None) -> dict:
    """Store one edit of the notes. An element anchor may come as {'element', 'at_mm'} (a picked world point): it
    is kept as the offset in the element's frame, so it follows the element. `version`: the version the page draws
    (for a new note, the one it was pinned on); a scene file or step changed since then is refused (its elements and
    ray ids may have moved), and an anchor is placed on exactly that version. A session's step is its own bench,
    which `step` names."""
    note = request.get("note") if isinstance(request, dict) else None
    if version or doc.kind == "session":
        if doc.kind == "scene":
            doc.current()  # the file as it is now: a note pinned on an older version is refused even before a poll
        try:
            doc.check(step, version)
        except StaleVersion:
            if isinstance(request, dict) and request.get("op") == "create":
                raise notes.StaleNote("the scene changed after this note was pinned (its elements or rays may have "
                                      "moved): pin the note again on the scene shown now") from None
            raise
    if isinstance(note, dict) and isinstance(note.get("anchor"), dict):
        a = note["anchor"]
        if "element" in a and "at_mm" in a:
            frames = doc.traced_at(step, version).frames
            if a["element"] not in frames:
                raise notes.NoteError(f"no element or source '{a['element']}' in the scene shown")
            note["anchor"] = {"element": a["element"], "offset_mm": notes.local_offset(frames, a["element"], a["at_mm"])}
            note.setdefault("point_mm", a["at_mm"])
        if "ray" in a and "element" not in a:
            r = notes._clean_anchor(a)["ray"]
            traced = doc.traced_at(step, version)
            point = ray_point(traced.res, r["id"], r["bounce"], r["t"], r.get("branch"), traced.scene)
            launch = traced.launches.of(r["id"])
            if point is None or launch is None:
                raise notes.NoteError(f"ray {r['id']}, bounce {r['bounce']}: no matching branch in the scene shown; "
                                      "pick the segment again")
            r["launch"] = launch
            note["anchor"], note["point_mm"] = {"ray": r}, point
        if doc.kind == "session" and request.get("op") == "create":
            note["step"] = doc._step(step)
    return notes.apply(doc.notes_path, _notes_label(doc), request)


def _local_origins(port: int) -> set[str]:
    """The Host values (and Origins without their scheme) of this server: its port by a loopback name."""
    return {f"{h}:{port}" for h in ("localhost", "127.0.0.1", "[::1]")}


def _handler(library: Workspace | None, single: _SceneDoc | _SessionDoc | None,
             device: str, rays: int | None, allow_large: bool):
    """Share workspace routing between the local server and the browser worker."""
    from .meshes import MeshStore

    meshes = MeshStore()

    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # bound idle browser connections while draining requests

        def log_message(self, *args):
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if urlparse(self.path).path.endswith("/api/scene"):
                self.send_header("X-OptoMech-UI", revision())
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200):
            self._send(json.dumps(data).encode(), "application/json", status)

        def _refused(self, post: bool = False) -> str | None:
            """Why a request does not come from this page, or None. The Host must be this server by a loopback name
            (a DNS-rebinding page names its own host); a POST must carry JSON and, where the browser sends an
            Origin, come from this server: a page elsewhere could otherwise write notes, which agents read."""
            hosts = _local_origins(cast("tuple[str, int]", self.server.server_address)[1])
            if (self.headers.get("Host") or "") not in hosts:
                return f"Host {self.headers.get('Host')!r} is not this viewer"
            if post:
                origin = self.headers.get("Origin")
                if origin is not None and origin.removeprefix("http://") not in hosts:
                    return f"Origin {origin!r} is not this viewer"
                if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                    return "a viewer request must be sent as Content-Type: application/json"
            return None

        def _route(self, path: str) -> tuple[_SceneDoc | _SessionDoc, str]:
            if single is not None:
                return single, path
            assert library is not None
            prefix, separator, rest = path.removeprefix("/design/").partition("/")
            if not path.startswith("/design/") or not separator:
                raise SceneError("Open a design from the workspace.")
            return library.document(unquote(prefix)), "/" + rest

        def do_GET(self):
            if (why := self._refused()) is not None:
                self._json({"error": why}, 403)
                return
            url = urlparse(self.path)
            q = parse_qs(url.query)
            arg = lambda k: q.get(k, [None])[0]
            step = int(arg("step")) if (arg("step") or "").lstrip("-").isdigit() else None
            version = arg("version") or None  # the version the page draws: what it asks about is answered from it
            try:
                if library is not None:
                    if url.path == "/lens.html":
                        self._send(_PAGE.with_name("lens.html").read_bytes(), "text/html; charset=utf-8")
                        return
                    if url.path in ("/lens.css", "/lens.js"):
                        mime = "text/css" if url.path.endswith(".css") else "text/javascript"
                        self._send(_PAGE.with_name(url.path[1:]).read_bytes(), mime + "; charset=utf-8")
                        return
                    if url.path == "/instrument.css":
                        self._send(_PAGE.with_name("instrument.css").read_bytes(), "text/css; charset=utf-8")
                        return
                    notices = _PAGE.with_name("licenses.txt")
                    if url.path == "/licenses.txt" and notices.is_file():
                        self._send(notices.read_bytes(), "text/plain; charset=utf-8")
                        return
                    if url.path == "/":
                        home = _PAGE.with_name("home.html").read_bytes()
                        if notices.is_file():
                            link = b'<a href="/licenses.txt" target="_blank" rel="noopener" style="color:inherit">Licenses</a>'
                            home = home.replace(b"</nav>", link + b"</nav>", 1)
                        if getattr(sys, "frozen", False):
                            home = home.replace(b'id="quit" hidden', b'id="quit"')
                        self._send(home, "text/html; charset=utf-8")
                        return
                    if url.path == "/api/workspace":
                        self._json({"optomech": str(library.root), "device": device, "rays": rays,
                                    "allow_large": allow_large, "build": BUILD_ID})
                        return
                    if url.path == "/api/designs":
                        self._json(library.listing())
                        return
                    if url.path == "/api/export":
                        self._send(library._path(arg("file") or "").read_bytes(), "application/octet-stream")
                        return
                    if url.path == "/api/update" and getattr(sys, "frozen", False):
                        notice = os.getenv("OPTOMECH_UPDATE_NOTICE")
                        self._json({"ready": bool(notice and Path(notice).is_file())})
                        return
                doc, route = self._route(url.path)
                if route == "/":
                    self._send(_PAGE.read_bytes(), "text/html; charset=utf-8")
                elif route in THREE_MODULES:
                    self._send(THREE_MODULES[route].read_bytes(), "text/javascript; charset=utf-8")
                elif route == "/api/scene":
                    if isinstance(doc, _SceneDoc) and arg("opening") == "1" and not arg("have"):
                        sketch = doc.opening_drawing()
                        if sketch is not None:
                            self._json(sketch)
                            return
                    if isinstance(doc, _SceneDoc) and arg("defer_collisions") == "1" and sys.platform != "emscripten":
                        data = doc.current(step, have=arg("have"), defer_collisions=True)
                    else:
                        data = doc.current(step, have=arg("have"))
                    if arg("have") == data["version"]:
                        data = {"version": data["version"], "unchanged": True}
                    self._json(data)
                elif route == "/api/collisions" and isinstance(doc, _SceneDoc):
                    if not version:
                        raise SceneError("Request collisions for a specific scene version.")
                    checked = doc.checked_payload(version)
                    report = checked["report"]
                    self._json({"version": version, "collisions": report["collisions"],
                                "collision_bodies": report["mechanics"]["collision_bodies"],
                                "diagnostics": report["diagnostics"], "diagnostic_targets": checked["diagnostic_targets"],
                                **{group: {item["name"]: item["diagnostics"] for item in checked[group]}
                                   for group in ("elements", "sources")}})
                elif route == "/api/moments":
                    from ..analysis.report import fields, wave_report

                    result = doc.traced_at(step, version).res
                    hits = result.detector_hits.get(arg("detector") or "")
                    if hits is None or "beam_source" not in hits:
                        raise SceneError("No field at this detector.")
                    self._json(_clean(wave_report(hits, fields(result))))
                elif route == "/api/optics":
                    self._json(catalog_items())
                elif route == "/api/lens-foci" and isinstance(doc, _SceneDoc):
                    from ..scene.elements import _build_element
                    from .payload import focal_offsets

                    part = arg("part")
                    if not part or catalog.load_part(part)["kind"] != "lens":
                        raise SceneError("Choose a catalog lens.")
                    lens = _build_element({"name": "preview", "part": part,
                                           "position": [0, 0, 0], "axis": [1, 0, 0]})
                    wavelength = doc.traced_at(version=version).scene.sources[0].wavelength_nm
                    self._json({"offsets": focal_offsets(lens, wavelength)})
                elif route == "/api/mount-parts":
                    kinds = set(HARDWARE.values()) | {"breadboard"}
                    self._json([{key: p[key] for key in ("part_number", "kind", "vendor", "description")}
                                for p in catalog.list_parts() if p["kind"] in kinds])
                elif route in ("/api/model", "/api/mesh"):
                    data = meshes.get(arg("part") or "", measured=route == "/api/mesh")
                    self._send(data, "application/json")
                elif route.endswith((".js", ".css")) and (asset := interface_files().get(route)):
                    mime = "text/css" if asset.suffix == ".css" else "text/javascript"
                    self._send(asset.read_bytes(), mime + "; charset=utf-8")
                elif route == "/api/ray":
                    t = doc.traced_at(step, version)
                    ray = int(arg("id"))
                    layer = arg("ghosts") == "1"
                    result = t.ghost_drawing if layer else t.res
                    path = ray_path(t.scene, result, ray)
                    if layer:
                        path["ghosts"] = ghost_path(result, ray)["segments"]
                    self._json(path)
                elif route == "/api/ghosts":
                    t = doc.traced_at(step, version)
                    if arg("layer") == "1":
                        ids = np.fromiter(t.payload["rays"], dtype=np.int64)
                        self._json(clean_drawing(ghost_payload(t.ghost_drawing, ids)))
                    else:
                        self._json(ghost_path(t.res, int(arg("id"))))
                elif route in ("/api/throughput", "/api/profile"):
                    traced = doc.traced_at(step, version)
                    self._json(_clean(_measurement(traced, route.split("/")[-1], {k: arg(k) for k in q})))
                elif route == "/api/beam":
                    self._send(doc.traced_at(step, version).beam_png(arg("detector") or ""), "image/png")
                elif route == "/api/notes":
                    self._json({"file": str(doc.notes_path), "notes": _notes_for(doc, step, version)})
                else:
                    self.send_error(404)
            except StaleVersion as e:  # the page draws an older version: it loads the scene again
                self._json({"error": str(e), "stale": True}, 409)
            except (SceneError, RecordingError, notes.NoteError, catalog.CatalogError, ValueError,
                    TypeError, OSError, RuntimeError) as e:
                self._json({"error": str(e)}, 400)

        def do_POST(self):
            if (why := self._refused(post=True)) is not None:
                self._json({"error": why}, 403)
                return
            url = urlparse(self.path)
            q = parse_qs(url.query)
            s = q.get("step", [None])[0]
            step = int(s) if s and s.isdigit() else None
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 1_000_000:
                    raise notes.NoteError("a viewer request must be under 1 MB")
                request = json.loads(self.rfile.read(n) or b"{}")
                version = q.get("version", [None])[0] or None
                if not isinstance(request, dict):
                    raise SceneError("Expected an object.")
                if library is not None and url.path.startswith("/api/lens/"):
                    from . import lens

                    action = url.path.removeprefix("/api/lens/")
                    try:
                        if action in ("open", "save"):
                            result = library.lens_document(request, save=action == "save")
                        else:
                            result = lens.calculate(action, request)
                        self._send(json.dumps(result, allow_nan=False).encode(), "application/json")
                    except (ArithmeticError, AttributeError, IndexError, SyntaxError, yaml.YAMLError) as exc:
                        self._json({"error": str(exc)}, 400)
                    return
                if library is not None and url.path == "/api/quit" and getattr(sys, "frozen", False):
                    self._json({"stopped": True})
                    self.server.shutdown()
                    return
                if library is not None and url.path == "/api/home" and sys.platform != "emscripten":
                    library.set_home(request.get("folder", ""))
                    self._json({"folder": str(library.root)})
                    return
                if library is not None and url.path == "/api/designs":
                    if "action" in request:
                        self._json(library.manage(request))
                    else:
                        self._json(library.create(request), 201)
                    return
                doc, route = self._route(url.path)
                if route == "/api/align" and isinstance(doc, _SceneDoc):
                    from .alignment import align

                    self._json(_clean(align(doc, request, version)))
                    return
                if route == "/api/optimize" and isinstance(doc, _SceneDoc):
                    self._json(_clean(doc.optimize(request, version)))
                    return
                if route == "/api/mounts" and isinstance(doc, _SceneDoc):
                    from ..mechanics.selection import installed_scene, suggest_mounts

                    names = request.get("names")
                    removals = request.get("removals", [])
                    draft = {"op": "save", "entries": request.get("entries", [])}
                    if removals:
                        if (not isinstance(removals, list) or not isinstance(names, list)
                                or not all(isinstance(n, str) and n in names for n in removals)):
                            raise SceneError("Select the components to unmount.")
                        # Check fit and collisions with the removed stacks already absent.
                        draft.update(op="mounts", items=[{"name": n, "mount": None} for n in removals])
                    if request.get("table") is not None:
                        # Resolve retained stacks and table geometry on the proposed board too.
                        draft.update(op="mounts", table=request["table"])
                        draft.setdefault("items", [])
                    scene = doc.mount_scene(draft, version)
                    targets = [n for n in names if n not in removals] if removals else names
                    plan = suggest_mounts(scene, targets, locks=request.get("locks"),
                                          vendor=request.get("vendor"), table=request.get("table"))
                    geometry = mount_geometry(installed_scene(scene, plan))
                    if removals:
                        rows = {item["name"]: item for item in plan["items"]}
                        plan["items"] = [rows.get(n, {"name": n, "mount": None, "remove": True})
                                         for n in dict.fromkeys(names)]
                    self._json(_clean({**plan, **geometry}))
                    return
                if route == "/api/preview" and isinstance(doc, _SceneDoc):
                    edits = {"op": "save", "entries": request.get("entries")}
                    if "ray_quality" in request:
                        # The drawing has its own queue so a slow field measurement cannot stall a drag.
                        quality = request["ray_quality"]
                        budgets = {"quick": 9, "medium": 120, "full": None}
                        if quality not in budgets:
                            raise SceneError("Unknown ray preview quality.")
                        budget = budgets[quality]
                        ghosts = request.get("ghosts")
                        if ghosts is not None and not isinstance(ghosts, bool):
                            raise SceneError("ghosts must be true or false")
                        preview = doc.preview(edits, version, draw_rays=True, ray_budget=budget,
                                              include_ghosts=ghosts)
                        assert preview is not None
                        if "ray_id" in request:
                            if budget is not None:
                                raise SceneError("Pick a ray after the full trace settles.")
                            ray = int(request["ray_id"])
                            path = ray_path(preview.scene, preview.res, ray)
                            if path.get("ghost_segments"):
                                path["ghosts"] = ghost_path(preview.res, ray)["segments"]
                            self._json(_clean(path))
                        else:
                            drawing = ray_payload(preview.scene, preview.res, packed=self.headers.get("Accept") == RAY_FORMAT,
                                                  schematic=budget is None or request.get("schematic") is not False)
                            drawing["ghosts_deferred"] = budget is None and ghosts is False
                            drawing["readouts"] = detector_readouts(preview.scene, preview.res)
                            # Match the saved report's peak per-surface counts, excluding lens edges.
                            counts: dict[str, dict[str, int]] = {}
                            for i, face in enumerate(preview.scene.traced_surfaces):
                                if face.kind == "edge":
                                    continue
                                stat = counts.setdefault(face.element, {"rays_hit": 0, "rays_clipped": 0})
                                stat["rays_hit"] = max(stat["rays_hit"], preview.res.surface_hits[i])
                                stat["rays_clipped"] = max(stat["rays_clipped"], preview.res.surface_clipped[i])
                            drawing["readouts"]["elements"] = counts
                            drawing["rays_launched"] = preview.res.rays_launched
                            if any(el.mount for el in preview.scene.elements):
                                drawing["installed_poses"] = {
                                    el.name: {"position": list(el.position), "axis": list(el.axis),
                                              "frame": [list(row) for row in el.surfaces[0].frame]}
                                    for el in preview.scene.elements if el.mount}
                                drawing["hardware"] = {**mount_geometry(preview.scene),
                                                       "updates": preview.mount_updates}
                            else:
                                drawing["collisions"] = mount_geometry(preview.scene)["collisions"]
                            self._send(*drawing_bytes(drawing))
                        return
                    moving = request.get("moving") is True
                    panel = request.get("profile")
                    # Throughput always needs a full launch. Only a standalone quick
                    # profile may resample a draft, never a saved trace or ray drawing.
                    quick = ("throughput" not in request and isinstance(panel, dict)
                             and panel.get("model", "field") == "field" and panel.get("field_quality") == "quick")
                    traced = doc.preview(edits, version, quick_field=quick, moving=moving)
                    if traced is None:
                        self._json({"profile": {"deferred": True}})
                        return
                    readings = {}
                    for kind in ("profile", "throughput"):
                        if kind not in request:
                            continue
                        params = request[kind]
                        if not isinstance(params, dict) or not all(isinstance(v, str) for v in params.values()):
                            raise SceneError("Expected measurement settings.")
                        try:
                            readings[kind] = _measurement(traced, kind, params, moving)
                        except SceneError as exc:
                            readings[kind] = {"error": str(exc)}
                    self._json(_clean(readings))
                    return
                if route == "/api/preview-replacement" and isinstance(doc, _SceneDoc):
                    self._json(_clean(doc.preview_replacement(request, version)))
                    return
                if route == "/api/check-delete" and isinstance(doc, _SceneDoc):
                    doc.check_delete(request.get("names"), version)
                    self._json({"ok": True})
                    return
                if route == "/api/edit" and isinstance(doc, _SceneDoc):
                    defer = sys.platform != "emscripten" and q.get("defer_collisions") == ["1"]
                    self._json({"version": doc.edit(request, version, defer_collisions=defer)})
                    return
                if route != "/api/notes":
                    self.send_error(404)
                    return
                note = _edit_notes(doc, request, step, version)
                try:
                    self._json({"note": note, "notes": _notes_for(doc, step, version)})
                except StaleVersion:  # stored, then the scene changed before we placed the notes
                    self._json({"note": note, "stale": True})
            except StaleVersion as e:
                self._json({"error": str(e), "stale": True}, 409)
            except notes.StaleNote as e:
                self._json({"error": str(e)}, 409)
            except (SceneError, notes.NoteError, ValueError, TypeError, KeyError, OSError, RuntimeError, IndexError,
                    catalog.CatalogError, OverflowError) as e:
                self._json({"error": str(e)}, 400)

    return Handler


class _LoopbackServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # HTTPServer calls getfqdn even for 127.0.0.1. Waiting for reverse DNS
        # can block a local viewer before it starts accepting connections.
        TCPServer.server_bind(self)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]


def serve(scene_path: str | None, port: int = 8765, rays: int | None = None, device: str = "auto", on_ready=None,
          session: str | None = None, allow_large: bool = False, on_port=None, workspace: Path | None = None,
          open_browser: bool = False, watch: bool = False, history: dict | None = None,
          listener: int | None = None, field_quality: str | None = None) -> None:
    """Display a scene file or, with `session` (a folder written by optomech.view.recording), a recorded session.
    allow_large: trace a scene or replay step even where its rays would take more memory than check_rays allows.
    on_port: called with the port the server listens on (port 0 asks the system for a free one), then on_ready()."""
    from . import field_query

    query = field_query(field_quality)
    if sum(x is not None for x in (workspace, scene_path, session)) != 1:
        raise SceneError("Supply exactly one workspace, scene or session")
    library = Workspace(workspace, rays, device, allow_large) if workspace is not None else None
    single: _SessionDoc | _SceneDoc | None = None
    if session is not None:
        single = _SessionDoc(Path(session), rays, device, allow_large)
    elif scene_path is not None:
        single = _SceneDoc(Path(scene_path), rays, device, allow_large)
    if history:
        from .reload import restore

        for path, saved in history.items():
            try:
                doc = library.document(Path(path).name) if library else single
                if isinstance(doc, _SceneDoc) and str(doc.path) == path:
                    restore(doc, saved)
            except (OSError, SceneError):
                continue  # A renamed or deleted file cannot inherit edits.
    Handler = _handler(library, single, device, rays, allow_large)

    class CodeChanged(Exception):
        pass

    if watch:
        from .reload import Watcher

        watcher = Watcher()

        class ViewerServer(_LoopbackServer):
            # Wait for saves before transferring history.
            daemon_threads = False

            def service_actions(self) -> None:
                if watcher.ready():
                    raise CodeChanged

        server: ThreadingHTTPServer = ViewerServer(("127.0.0.1", port), Handler, bind_and_activate=listener is None)
    else:
        server = _LoopbackServer(("127.0.0.1", port), Handler)
    if listener is not None:
        server.socket.close()
        server.socket = socket.socket(fileno=listener)
        server.socket.set_inheritable(False)
    port = cast("tuple[str, int]", server.server_address)[1]  # port 0: the one the system chose
    what = library.root if library else scene_path or f"session {session}"
    address = f"http://localhost:{port}{query}"
    print(f"OptoMech viewer: {address}  (watching {what}; Ctrl+C to stop)", file=sys.stderr, flush=True)
    if open_browser:
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
    if on_port:
        on_port(port)
    if on_ready:
        on_ready()
    try:
        if sys.platform == "darwin" and getattr(sys, "frozen", False):
            from . import macos

            macos.run(server, address)
        else:
            server.serve_forever()
        server.server_close()
    except CodeChanged:
        from .reload import replace_process

        # Let new connections queue on the same socket while active requests
        # finish and the replacement interpreter imports the updated code.
        with server.socket.dup() as pending:
            server.server_close()
            documents = list(library.docs.values()) if library else [single] if isinstance(single, _SceneDoc) else []
            pending.set_inheritable(True)
            replace_process(dict(scene_path=scene_path, port=port, rays=rays, device=device, session=session,
                                 allow_large=allow_large, workspace=str(library.root) if library else None,
                                 listener=pending.fileno(), field_quality=field_quality), documents)
    except KeyboardInterrupt:
        server.server_close()
