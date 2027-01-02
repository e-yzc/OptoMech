"""Local ES modules shared by the bench and catalog viewers."""

import re
from pathlib import Path
from time import time_ns

# Unmodified files from npm three@0.160.0 (MIT, see static/three/LICENSE).
STATIC = Path(__file__).parent / "static"
_START = time_ns()
_THREE = STATIC / "three"
THREE_MODULES = {
    f"/three/{name}": _THREE / name
    for name in ("three.module.min.js", "OrbitControls.js", "CSS2DRenderer.js")
}


def interface_files() -> dict[str, Path]:
    """Discover new viewer modules without restarting the workspace."""
    files: dict[str, Path] = {}
    for area in ("bench", "lens", "shared", "home"):
        directory = STATIC / area
        if directory.is_symlink():
            continue
        for path in directory.glob("*"):
            if path.suffix not in (".js", ".css") or path.name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            key = "/" + path.name
            if key in files:
                raise ValueError(f"Duplicate viewer asset {key} in {directory} and {files[key].parent}")
            files[key] = path
    return files


_PAGES = {"home.html": "home/home.html", "lens.html": "lens/lens.html"}
_INCLUDE = re.compile(r"^(?:// @include ([\w-]+\.js)|<!-- @include ([\w-]+\.html) -->)$", re.MULTILINE)


def page_source(name: str) -> str:
    """Compose the same HTML for the local server and the offline build.

    The inline sources share one module scope per page. Their order in the
    template preserves initialization of the renderer and its event handlers.
    """
    def include(match: re.Match[str]) -> str:
        path = STATIC / "inline" / (match[1] or match[2])
        return path.read_text(encoding="utf8").removesuffix("\n")

    return _INCLUDE.sub(include, (STATIC / _PAGES.get(name, name)).read_text(encoding="utf8"))


def revision() -> str:
    """Small revision token independent of the scene and its undo stack."""
    files = [STATIC / "index.html", *(STATIC / "inline").glob("*"), *interface_files().values(), *THREE_MODULES.values()]
    try:
        return str(hash((_START, tuple((p.name, p.stat().st_mtime_ns) for p in sorted(files)))))
    except FileNotFoundError:  # an editor is replacing a file
        return ""
