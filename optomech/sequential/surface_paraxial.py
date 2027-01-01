"""First-order optics shared by aperture import and surface optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..scene.values import SceneError

if TYPE_CHECKING:
    from .exchange.model import System


def paraxial(spec: System, wave: float, dependent=None) -> tuple[float, float, float, float]:
    """Unit collimated ray and its analytic derivative w.r.t. one dependent curvature."""
    h, u, dh, du = 1.0, 0.0, 0.0, 0.0
    n = spec.surfaces[0].index(wave)
    for i, face in enumerate(spec.surfaces[1:-1], 1):
        after = n if face.mirror else face.index(wave)
        ratio = -1.0 if face.mirror else n / after
        bend = (ratio - 1) * (2 * face.a2 + (0 if i == dependent else 1 / face.radius))
        u = ratio * u + bend * h
        du = ratio * du + bend * dh + ((ratio - 1) * h if i == dependent else 0.0)
        if i != len(spec.surfaces) - 2:
            h += face.thickness * u
            dh += face.thickness * du
        n = after
    return h, u, dh, du


def focal(spec, name, wave):
    h, u, _, _ = paraxial(spec, wave)
    if not u:
        raise SceneError("afocal prescription has no finite focal length")
    return -(h if name == "focal_position_mm" else 1.0) / u
