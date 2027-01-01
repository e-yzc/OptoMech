"""Clear apertures derived from the full launch disk of a centered prescription."""

from __future__ import annotations

import math

from .._native import native
from ..scene.values import SceneError, _is_number
from .exchange.model import System
from .surfaces import SurfaceTrace


def aperture_groups(system: System) -> list[list[int]]:
    """A material after a face joins it to the next face, including cemented interfaces."""
    groups: list[list[int]] = []
    for i in range(1, len(system.surfaces) - 1):
        if i == 1 or system.surfaces[i - 1].material is None:
            groups.append([])
        groups[-1].append(i)
    return groups


def validate_apertures(system: System, settings: dict) -> None:
    if not isinstance(settings, dict) or settings.keys() - {"surfaces", "margin_mm", "link_groups"}:
        raise SceneError("adaptive_apertures needs surfaces and optional margin_mm and link_groups")
    rows = settings.get("surfaces")
    if (not isinstance(rows, list) or not rows or
            any(type(i) is not int or not 1 <= i < len(system.surfaces) - 1 for i in rows) or
            len(set(rows)) != len(rows)):
        raise SceneError("choose distinct optical surface numbers for adaptive apertures")
    if not isinstance(settings.get("link_groups", False), bool):
        raise SceneError("link_groups must be a boolean")
    if settings.get("link_groups"):
        selected = set(rows)
        for group in aperture_groups(system):
            if selected.intersection(group) and not selected.issuperset(group):
                raise SceneError(f"Select all surfaces in linked group S{group[0]}–S{group[-1]} or leave it fixed.")
    margin = settings.get("margin_mm", 0)
    if not _is_number(margin) or margin < 0:
        raise SceneError("aperture margin_mm must be finite and nonnegative")
    if (system.entrance_pupil_mm is None or system.image_fno is not None or system.aiming != "paraxial"
            or not math.isinf(system.surfaces[0].thickness) or system.surfaces[-1].semi_diameter is not None
            or any(s.transformed or s.coordinate_break or s.extended or s.mirror or s.asphere or s.a2
                   for s in system.surfaces)):
        raise SceneError("adaptive apertures require centered refractive conics, a collimated object, "
                         "paraxial aiming, an explicit entrance pupil and an unrestricted image")


def _footprint_launch(system: System, pupil_z: float, field) -> float:
    """Bound the incoming intersection depth without using the old diameter."""
    face = system.surfaces[1]
    if face.radius >= 0:
        return -10.0
    slope = math.hypot(*(math.tan(math.radians(a)) for a in field))
    assert system.entrance_pupil_mm is not None
    pupil_radius = system.entrance_pupil_mm / 2
    radius = pupil_radius + abs(pupil_z) * slope
    # At depth d upstream, an incoming line through r at the vertex plane
    # intersects the conic where A d² - 2 B d + |r|² = 0. The front-facing
    # root increases with |r| and decreases with B = |R| + r·slope.
    a = 1 + face.conic + slope**2
    b = abs(face.radius) - pupil_z * slope**2 - pupil_radius * slope
    if a > 0:
        # Up to tangency the smaller root is at most |r|/sqrt(A).
        depth = radius / math.sqrt(a)
        if b > 0:
            depth = min(depth, radius**2 / b)
    elif b > 0:
        depth = radius**2 / (b + math.sqrt(b*b - a*radius**2))
    elif a < 0:
        depth = (math.sqrt(b*b - a*radius**2) - b) / -a
    else:
        raise SceneError("The entrance bundle is tangent to or misses the first surface.")
    return -max(10.0, depth + 1.0)


def fit_apertures(system: System, settings: dict, rays: int, fields=None) -> dict[int, float]:
    """Update selected semi-diameters on a trial copy. Return raw radial footprints in mm."""
    validate_apertures(system, settings)
    trace = SurfaceTrace(system, rays)
    required = dict.fromkeys(trace.numbers[:-1], 0.0)
    for table, wave, pupil_z in zip(trace.tables, system.wavelengths_nm, trace.pupils, strict=True):
        unmasked = table.copy()
        unmasked[:, 2] = math.inf
        for field in trace.fields if fields is None else fields:
            try:
                launch = _footprint_launch(system, pupil_z, field)
                radii = native.ordered_footprint(unmasked, trace.stop_index, launch, trace.pupil, field, rays)
            except ValueError as exc:
                raise SceneError(f"field {field} deg, {wave:g} nm, {exc}") from None
            for i, radius in zip(required, radii, strict=True):
                required[i] = max(required[i], radius)
    adaptive = set(settings["surfaces"])
    for i, radius in required.items():
        fixed = system.surfaces[i].semi_diameter
        if i not in adaptive and fixed is not None and radius > fixed * (1 + 1e-13):
            raise SceneError(f"Fixed S{i} clips the pupil. Diameter {2*fixed:g} mm, "
                             f"required at least {2*radius:.8g} mm. Increase it or select Adaptive.")
    groups = aperture_groups(system) if settings.get("link_groups") else [[i] for i in adaptive]
    for group in groups:
        if group[0] not in adaptive:
            continue
        # Leave numerical headroom even at zero user margin and at an exact focus.
        radius = max(required[i] for i in group) + max(settings.get("margin_mm", 0), 1e-10)
        for i in group:
            system.surfaces[i].semi_diameter = radius
    return required
