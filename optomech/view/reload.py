"""Development reload for the standalone viewer. Only the CLI owns its process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .documents import _SceneDoc


def source_checkout() -> bool:
    root = Path(__file__).resolve().parents[2]
    return os.name == "posix" and (root / ".git").exists() and (root / "pyproject.toml").is_file()


def _sources() -> dict[str, int]:
    directory = Path(__file__).parent
    return {str(p.relative_to(directory)): p.stat().st_mtime_ns for p in directory.rglob("*.py")}


class Watcher:
    """Wait for a stable edit and check imports in a clean interpreter before handing over."""

    def __init__(self) -> None:
        self.previous = self.checked = _sources()

    def ready(self) -> bool:
        try:
            current = _sources()
        except OSError:
            return False
        stable = current == self.previous
        self.previous = current
        if not stable or current == self.checked:
            return False
        self.checked = current
        check = ("import sys; from pathlib import Path; from optomech.view import server, reload; "
                 "sys.exit(Path(reload.__file__).resolve() != Path(sys.argv[1]).resolve())")
        return subprocess.run([sys.executable, "-P", "-c", check, __file__], check=False).returncode == 0


def histories(documents: list[_SceneDoc]) -> dict:
    return {str(doc.path): {"version": doc.version, "undo": list(doc.undo), "redo": list(doc.redo)}
            for doc in documents if doc.undo or doc.redo}


def restore(doc: _SceneDoc, saved: dict) -> None:
    from .documents import SavedEdit

    if str(doc.path.stat().st_mtime_ns) == saved["version"]:
        doc.version = saved["version"]
        # A running development server may hand off an older history of bare YAML strings.
        for stack, key in ((doc.undo, "undo"), (doc.redo, "redo")):
            stack.extend(SavedEdit(e) if isinstance(e, str) else SavedEdit(*e) for e in saved[key])


def replace_process(options: dict, documents: list[_SceneDoc]) -> None:
    # Anonymous file, shared only with our replacement. Never store a copy of the
    # user's designs in the workspace or expose them in command-line arguments.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as handoff:
        json.dump([options, histories(documents)], handoff)
        handoff.seek(0)
        os.set_inheritable(handoff.fileno(), True)
        os.execv(sys.executable, [sys.executable, "-P", "-m", "optomech.view.reload", str(handoff.fileno())])


if __name__ == "__main__":
    from .server import serve

    with os.fdopen(int(sys.argv[1]), encoding="utf-8") as stream:
        options, history = json.load(stream)
    if options["workspace"]:
        options["workspace"] = Path(options["workspace"])
    serve(**options, watch=True, history=history)
