"""Read catalog files during CLI imports. Only the catalog loader interprets their contents."""

from __future__ import annotations

import sys
from contextvars import ContextVar
from pathlib import Path

_DIRECTORY = Path(__file__).parent / "parts" / "catalog"
_COMMANDS = {
    "trace", "detectors", "geometric", "converge", "physical", "fiber-scan", "diffraction", "irradiance",
    "beam", "optimize", "bom", "mounts", "step", "parts", "stream", "sequential",
}
_pending: ContextVar[dict[str, bytes] | None] = ContextVar("catalog_files", default=None)


def take(directory: Path) -> dict[str, bytes] | None:
    """Consume this invocation's read once. A cache clear must always read fresh files."""
    if directory != _DIRECTORY:
        return None
    files = _pending.get()
    if files is not None:
        _pending.set(None)
    return files


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    files = None
    worker = None
    if (args and args[0] in _COMMANDS and "--help" not in args and "-h" not in args
            and not getattr(sys, "frozen", False) and sys.platform != "emscripten"):
        from threading import Thread

        from ._native import native

        def read() -> None:
            nonlocal files
            try:
                files = native.read_catalog(str(_DIRECTORY))
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                # An older extension or an unreadable path leaves the ordinary Python loader in charge.
                pass

        worker = Thread(target=read, name="catalog")
        try:
            worker.start()
        except RuntimeError:
            worker = None

    geometric = bool(args and args[0] in ("detectors", "geometric"))
    if geometric:
        from .geometric import main as report
    else:
        from .cli import main as dispatch

    if worker is not None:
        worker.join()
    token = _pending.set(files)
    files = None  # The first catalog load can now release the raw YAML.
    try:
        return report(args[1:]) if geometric else dispatch(argv)
    finally:
        _pending.reset(token)
