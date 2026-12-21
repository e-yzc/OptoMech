"""Local ES modules shared by the bench and catalog viewers."""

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
    return {"/" + path.name: path for path in STATIC.iterdir()
            if path.suffix in (".js", ".css") and not path.name.startswith(".")
            and not path.is_symlink() and path.is_file()}


def revision() -> str:
    """Small revision token independent of the scene and its undo stack."""
    files = [STATIC / "index.html", *interface_files().values(), *THREE_MODULES.values()]
    try:
        return str(hash((_START, tuple((p.name, p.stat().st_mtime_ns) for p in sorted(files)))))
    except FileNotFoundError:  # an editor is replacing a file
        return ""
