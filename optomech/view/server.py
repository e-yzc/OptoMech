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

import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler as BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import cast

from ..scene import SceneError

# The payload (what the page draws and inspects) is built in payload.py; its names are re-exported here.
from .bench.payload import (  # noqa: F401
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
from .documents import _SceneDoc, _SessionDoc
from .responses import RAY_FORMAT as RAY_FORMAT
from .responses import _edit_notes as _edit_notes
from .responses import _measurement as _measurement
from .responses import _notes_for as _notes_for
from .responses import drawing_bytes as drawing_bytes
from .routes import _PAGE as _PAGE
from .routes import _handler as _handler
from .routes import _local_origins as _local_origins
from .workspace import Workspace


class _LoopbackServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # HTTPServer calls getfqdn even for 127.0.0.1. Waiting for reverse DNS
        # can block a local viewer before it starts accepting connections.
        TCPServer.server_bind(self)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]


def serve(scene_path: str | None, port: int = 8765, rays: int | None = None, device: str = "auto", on_ready=None,
          session: str | None = None, allow_large: bool = False, on_port=None, workspace: Path | None = None,
          open_browser: bool = False, desktop: bool = False, watch: bool = False, history: dict | None = None,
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
    if open_browser and not desktop:
        threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
    if on_port:
        on_port(port)
    if on_ready:
        on_ready()
    try:
        if sys.platform == "darwin" and getattr(sys, "frozen", False):
            from .desktop import macos

            macos.run(server, address, desktop)
        elif desktop:
            from .desktop import run

            run(server, address)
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
