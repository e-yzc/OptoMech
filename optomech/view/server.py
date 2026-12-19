"""3D scene inspector. Serves one page that redraws whenever the scene file changes.

The HTTP handlers read the current scene or step from documents.py. The page draws the payload built in
payload.py and pins notes to points, elements, and rays. Notes live in a sidecar beside the scene or recording.

Hardware is drawn from the vendor STEP bodies when they are cached (`optomech fetch`). The page
asks for each part's triangles once, at /api/mesh, so a scene edit does not resend them.

Endpoints (JSON unless said): GET /api/scene[?step=k&have=version], /api/ray?id=N[&step=k&version=v] (one ray's
path), /api/ghosts?id=N[&step=k&version=v] (all of one ray's ghost segments; the scene payload sends at most
`max_ghosts`), /api/beam?detector=NAME[&step=k&version=v] (PNG: the traced field, as the `beam` command draws it),
/api/notes[?step=k&version=v], /api/mesh?part=PN; POST /api/notes[?step=k&version=v] with
{"op": "create" | "update" | "delete", "note": {...}}. Updates and deletes must echo the note's id and revision.

v is the version the page draws (for a new note: the one it was pinned on). A request that names one is answered from
exactly that trace, or refused with status 409 and {"stale": true} where the scene file or the session has been traced
again since: the page then loads the scene again. Nothing is answered from a newer file than the bench shown.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlparse

from ..parts import catalog
from ..scene import SceneError
from . import notes
from .documents import StaleVersion, _SceneDoc, _SessionDoc

# The payload (what the page draws and inspects) is built in payload.py; its names are re-exported here.
from .payload import (  # noqa: F401
    _BODY,
    SEGMENT_STATUS,
    STOPS,
    _clean,
    _depth,
    _ghost_sample,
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
    ghost_path,
    names_in,
    ray_path,
    ray_point,
    ray_status,
    record_summary,
)
from .recording import RecordingError

_PAGE = Path(__file__).parent / "static" / "index.html"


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


def serve(scene_path: str | None, port: int = 8765, rays: int | None = None, device: str = "auto", on_ready=None,
          session: str | None = None, allow_large: bool = False, on_port=None) -> None:
    """Display a scene file or, with `session` (a folder written by optomech.view.recording), a recorded session.
    allow_large: trace a scene or replay step even where its rays would take more memory than check_rays allows.
    on_port: called with the port the server listens on (port 0 asks the system for a free one), then on_ready()."""
    if (session is None) == (scene_path is None):
        raise SceneError("Supply exactly one scene or session")
    doc: _SessionDoc | _SceneDoc
    if session is not None:
        doc = _SessionDoc(Path(session), rays, device, allow_large)
    else:
        assert scene_path is not None
        doc = _SceneDoc(Path(scene_path), rays, device, allow_large)
    meshes: dict[str, bytes] = {}
    mesh_lock = threading.Lock()

    def part_mesh(part_number: str) -> bytes:
        with mesh_lock:  # OpenCascade loads once; each part is tessellated once
            if part_number not in meshes:
                from ..mechanics import cad

                try:
                    meshes[part_number] = json.dumps(cad.vendor_mesh(part_number)).encode()
                except (catalog.CatalogError, RuntimeError, OSError, ImportError) as e:
                    return json.dumps({"error": str(e)}).encode()
            return meshes[part_number]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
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
                    return "a notes request must be sent as Content-Type: application/json"
            return None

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
                if url.path == "/":
                    self._send(_PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/scene":
                    data = doc.current(step, have=arg("have"))
                    if arg("have") == data["version"]:
                        data = {"version": data["version"], "unchanged": True}
                    self._json(data)
                elif url.path == "/api/mesh":
                    self._send(part_mesh(arg("part") or ""), "application/json")
                elif url.path == "/api/ray":
                    t = doc.traced_at(step, version)
                    self._json(ray_path(t.scene, t.res, int(arg("id"))))
                elif url.path == "/api/ghosts":
                    self._json(ghost_path(doc.traced_at(step, version).res, int(arg("id"))))
                elif url.path == "/api/beam":
                    self._send(doc.traced_at(step, version).beam_png(arg("detector") or ""), "image/png")
                elif url.path == "/api/notes":
                    self._json({"file": str(doc.notes_path), "notes": _notes_for(doc, step, version)})
                else:
                    self.send_error(404)
            except StaleVersion as e:  # the page draws an older version: it loads the scene again
                self._json({"error": str(e), "stale": True}, 409)
            except (SceneError, RecordingError, notes.NoteError, catalog.CatalogError, ValueError,
                    TypeError) as e:
                self._json({"error": str(e)}, 400)

        def do_POST(self):
            if (why := self._refused(post=True)) is not None:
                self._json({"error": why}, 403)
                return
            url = urlparse(self.path)
            q = parse_qs(url.query)
            s = q.get("step", [None])[0]
            step = int(s) if s and s.isdigit() else None
            if url.path != "/api/notes":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 1_000_000:
                    raise notes.NoteError("a notes request must be under 1 MB")
                request = json.loads(self.rfile.read(n) or b"{}")
                version = q.get("version", [None])[0] or None
                note = _edit_notes(doc, request, step, version)
                try:
                    self._json({"note": note, "notes": _notes_for(doc, step, version)})
                except StaleVersion:  # stored, then the scene changed before we placed the notes
                    self._json({"note": note, "stale": True})
            except StaleVersion as e:
                self._json({"error": str(e), "stale": True}, 409)
            except notes.StaleNote as e:
                self._json({"error": str(e)}, 409)
            except (SceneError, notes.NoteError, ValueError, TypeError, KeyError) as e:
                self._json({"error": str(e)}, 400)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)  # bound and listening from here on
    port = cast("tuple[str, int]", server.server_address)[1]  # port 0: the one the system chose
    what = scene_path if scene_path else f"session {session}"
    print(f"OptoMech viewer: http://localhost:{port}  (watching {what}; notes in {doc.notes_path}; Ctrl+C to stop)",
          file=sys.stderr, flush=True)  # never stdout: under the MCP server that is the JSON-RPC channel
    if on_port:
        on_port(port)
    if on_ready:
        on_ready()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
