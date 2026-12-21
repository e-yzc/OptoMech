"""Run the existing scene API in one browser worker, with no socket or native JIT."""

import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse


def _serial(function):
    # Run the same kernel bodies directly. Some geometry code also calls .py_func.
    function.py_func = function
    return function


sys.modules["numba"] = SimpleNamespace(njit=lambda **kwargs: _serial, prange=range,
                                      get_num_threads=lambda: 1, get_thread_id=lambda: 0)

from optomech.view.server import _handler  # noqa: E402
from optomech.view.workspace import Workspace  # noqa: E402

_workspace = Workspace(Path(tempfile.mkdtemp()))
_handler_type = _handler(_workspace, None, "auto", None, False)


def restore_files(files_json):
    """Seed the worker's private filesystem from a browser storage snapshot."""
    for name, text in json.loads(files_json).items():
        if not isinstance(text, str):
            continue
        if name.endswith(".notes.yaml"):
            _workspace._path(name.removesuffix(".notes.yaml") + ".yaml")
        else:
            _workspace._path(name)
        (_workspace.root / name).write_text(text, encoding="utf-8")


class Request(_handler_type):
    """Replace the network transport with one request/response pair in memory."""

    def __init__(self, url, method, body):
        self.path = url
        self.server = SimpleNamespace(server_address=("localhost", 80))
        raw = (body or "").encode()
        self.rfile = io.BytesIO(raw)
        self.headers = {"Host": "localhost:80", "Content-Type": "application/json", "Content-Length": str(len(raw))}
        parsed = urlparse(url)
        if method == "POST":
            self.do_POST()
            if self.response["status"] < 300 and parsed.path.endswith(("/edit", "/notes", "/designs")):
                self.response["files"] = {p.name: p.read_text(encoding="utf-8") for p in _workspace.root.iterdir()
                                          if p.suffix.lower() in (".yaml", ".yml")}
        elif parsed.path == "/api/export":
            name = parse_qs(parsed.query).get("file", [""])[0]
            self._send(_workspace._path(name).read_bytes(), "text/yaml")
        elif parsed.path.endswith(("/api/beam", "/api/model", "/api/mesh")):
            self._json({"error": "This feature requires the native viewer."}, 400)
        else:
            self.do_GET()

    def _send(self, body, content_type, status=200):
        self.response = {"status": status, "body": body.decode()}

    def send_error(self, code, message=None, explain=None):
        self._json({"error": message or "Unknown viewer route."}, code)


def handle(url, method, body):
    try:
        return json.dumps(Request(url, method, body).response)
    except (OSError, ValueError, ImportError) as exc:
        return json.dumps({"status": 400, "body": json.dumps({"error": str(exc)})})
