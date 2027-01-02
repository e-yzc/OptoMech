"""Handle local workspace and browser worker requests."""

from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import yaml

from ..parts import catalog
from ..scene import SceneError
from . import notes
from .assets import THREE_MODULES, interface_files, page_source, revision
from .documents import StaleVersion, _SceneDoc, _SessionDoc
from .editing import HARDWARE, catalog_items
from .payload import (
    _clean,
    clean_drawing,
    detector_readouts,
    ghost_path,
    ghost_payload,
    mount_geometry,
    ray_path,
    ray_payload,
)
from .recording import RecordingError
from .responses import RAY_FORMAT, _edit_notes, _measurement, _notes_for, drawing_bytes
from .workspace import BUILD_ID, Workspace

_PAGE = Path(__file__).parent / "static" / "index.html"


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
                    if (url.path.startswith("/lens") or url.path in ("/studio.js", "/studio.css")) and (
                        asset := interface_files().get(url.path)
                    ):
                        mime = "text/css" if url.path.endswith(".css") else "text/javascript"
                        self._send(asset.read_bytes(), mime + "; charset=utf-8")
                        return
                    if url.path == "/instrument.css":
                        self._send(_PAGE.with_name("instrument.css").read_bytes(), "text/css; charset=utf-8")
                        return
                    notices = _PAGE.with_name("licenses.txt")
                    if url.path == "/licenses.txt" and notices.is_file():
                        self._send(notices.read_bytes(), "text/plain; charset=utf-8")
                        return
                    if url.path == "/":
                        home = page_source("home.html").encode()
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
                    self._send(page_source("index.html").encode(), "text/html; charset=utf-8")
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
                if route == "/api/tolerance" and isinstance(doc, _SceneDoc):
                    from .bench_tolerance import run_bench_study

                    self._json(run_bench_study(doc, request, version))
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
