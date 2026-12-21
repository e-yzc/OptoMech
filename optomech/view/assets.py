"""Local ES modules shared by the bench and catalog viewers."""

from pathlib import Path

# Unmodified files from npm three@0.160.0 (MIT, see static/three/LICENSE).
_THREE = Path(__file__).parent / "static" / "three"
THREE_MODULES = {
    f"/three/{name}": _THREE / name
    for name in ("three.module.min.js", "OrbitControls.js", "CSS2DRenderer.js")
}
