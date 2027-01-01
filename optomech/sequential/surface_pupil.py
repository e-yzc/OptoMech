"""Fixed normalized pupil samples shared by surface optimization and reporting."""

import math

import numpy as np

from ..scene.values import SceneError, _is_number


def validate_pupil(plan):
    if "pupil" not in plan:
        return
    pupil = plan["pupil"]
    if not isinstance(pupil, dict) or set(pupil) not in ({"obscuration_ratio"}, {"samples"}):
        raise SceneError("optimize.pupil needs either obscuration_ratio or samples")
    if "obscuration_ratio" in pupil:
        ratio = pupil["obscuration_ratio"]
        if not _is_number(ratio) or not 0 <= ratio < 1:
            raise SceneError("pupil.obscuration_ratio must be in [0, 1)")
    else:
        points = pupil["samples"]
        if not isinstance(points, list) or not 2 <= len(points) <= 5_000_000 or any(
            not isinstance(p, list) or len(p) != 2 or not all(map(_is_number, p))
            or math.hypot(*p) > 1 + 1e-15 for p in points
        ):
            raise SceneError("pupil.samples must be normalized [x, y] pairs inside the unit disk")
        if "verification_rays" in plan:
            raise SceneError("verification_rays requires a generated pupil")


def pupil_boundaries(plan):
    """Unweighted probes around the outer and, for an annulus, inner edge."""
    angle = np.arange(32) * (2 * math.pi / 32)
    rim = np.column_stack((np.cos(angle), np.sin(angle)))
    inner = plan.get("pupil", {}).get("obscuration_ratio", 0.0)
    return np.vstack((rim, inner * rim)) if inner else rim


def pupil_samples(plan, rays, *, verify=False):
    """Keep launch IDs fixed across all trials. Rotate the independent annular check."""
    pupil = (plan or {}).get("pupil", {})
    if "samples" in pupil:
        if len(pupil["samples"]) != rays:
            raise SceneError("pupil.samples must contain exactly one pair per requested ray")
        return np.asarray(pupil["samples"], dtype=np.float64)
    inner = pupil.get("obscuration_ratio", 0.0)
    if not inner and not verify:
        return None
    if rays > 5_000_000:
        raise SceneError("generated pupil supports at most 5000000 rays")
    return _disk_samples(rays, 0, rays, inner, verify)


def independent_pupil_batches(rays: int, batch_size: int = 65536):
    """Stream the same rotated full-disk verification pupil at any trace size."""
    for start in range(0, rays, batch_size):
        yield _disk_samples(rays, start, min(start + batch_size, rays), 0.0, True)


def _disk_samples(rays, start, end, inner, verify):
    # Equal-area bins in squared radius. The obscured area carries no launch power.
    index = np.arange(start, end, dtype=float)
    radius = np.sqrt(inner**2 + (1 - inner**2) * ((index + 0.5) / rays))
    angle = (index + (0.5 if verify else 0.0)) * (math.pi * (3 - math.sqrt(5)))
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
