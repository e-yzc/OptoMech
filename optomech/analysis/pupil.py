"""Sample a single forward scalar field on a named bench plane before a virtual Fourier lens."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import wave
from ..engine.trace import TraceResult
from ..scene import Scene, SceneError
from .diffraction import _grid_size, _positive
from .report import EXPANSION_LIMIT


@dataclass
class Pupil:
    """Field before masking, in sqrt(power)/mm. Coordinates follow the named plane's local x and y."""
    field: np.ndarray
    pitch_mm: float
    wavelength_nm: float
    metadata: dict


def sample_pupil(scene: Scene, result: TraceResult, detector: str, *, source: str, width_mm: float,
                 samples: int = 128) -> Pupil:
    """Select one source after a wave=True trace. Require an unclipped, monochromatic, single path."""
    _grid_size(samples, 1)
    width = _positive(width_mm, "width_mm")
    el, _ = scene.detector_direction(detector, "forward")
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None or not src.wave:
        raise SceneError(f"'{source}' must be a Gaussian source or a collimated source with diffraction: true")
    if scene.polarized or src.linewidth_mhz is not None:
        raise SceneError(f"'{source}' needs a scalar scene without polarization or linewidth")
    hits = result.detector_hits.get(detector)
    if hits is None or "beam_source" not in hits:
        raise SceneError(f"no wave at '{detector}'. Trace with wave=True and check the beam reaches the plane")
    first = result.chief_ray_ids[source]
    # A zero-reflectance return keeps its geometric hit but contributes no optical path.
    select = (hits["ray"] >= first) & (hits["ray"] < first + src.rays) & (hits["power"] > 0)
    selected = {key: values[select] for key, values in hits.items()}
    if (selected["dir"][:, 2] <= 0).any():
        raise SceneError(f"'{detector}' needs a forward field. Set direction: forward on the monitor before tracing")
    groups = wave.groups(selected)
    if len(groups) != 1 or not groups[0].power > 0:
        raise SceneError(f"no field from '{source}' reaches '{detector}'")
    b = groups[0]
    if b.pol is not None:
        raise SceneError(f"'{detector}' needs a scalar field from '{source}'. Interfering paths triggered "
                         "polarization tracking. Use a directional monitor to exclude the return path.")
    if b.missing or b.share is not None or wave.path_count(b) != 1:
        raise SceneError(f"'{detector}' needs one intact path from '{source}'. Place a wide monitor before "
                         "any clipping or recombination and apply the aperture on the sampled grid")
    error = wave.expansion_error(b)
    if not math.isfinite(error) or error > EXPANSION_LIMIT:
        raise SceneError(f"'{detector}' beamlet phase error {error:g} rad exceeds {EXPANSION_LIMIT:g}. "
                         "Move the monitor to a less divergent beam or increase the source rays")
    if len(b.q) * samples**2 > 250_000_000:
        raise SceneError(f"'{detector}' has {len(b.q)} beamlets for {samples} by {samples} points. "
                         "Reduce samples or rays to stay below 250 million evaluations")
    pitch = width / samples
    axis = (np.arange(samples) - (samples - 1) / 2) * pitch
    x, y = np.meshgrid(axis, axis)
    pts = np.column_stack((x.ravel(), y.ravel()))
    try:
        normalization = math.sqrt(b.power / float(wave.field_power(b)))
    except wave.FieldError as exc:
        raise SceneError(f"'{detector}' field cannot be normalized: {exc}") from None
    values, gradient = wave.field(b, pts, grad=True)
    intensity = np.abs(values)**2
    peak = intensity.max()
    if not (math.isfinite(peak) and peak > 0):
        raise SceneError(f"no finite field sampled on '{detector}'. Check width_mm and beam centring")
    bright = intensity > peak * 1e-3
    phase_step = float(np.abs((gradient[bright] / values[bright, None]).imag).max() * pitch)
    if not phase_step < math.pi:
        raise SceneError(f"'{detector}' has {phase_step:.3g} rad per sample in the bright pupil. "
                         "Increase samples or reduce width_mm to stay below pi")
    field = values.reshape(samples, samples) * normalization
    fraction = float(np.sum(np.abs(field)**2) * pitch**2 / b.power)
    if not .99 <= fraction <= 1.01:
        raise SceneError(f"'{detector}' grid captures {fraction:.4g} of the field power. "
                         "Check width_mm and samples to resolve the unmasked beam within 1 percent")
    face = el.surfaces[0]
    metadata = dict(detector=detector, source=source, direction="forward", samples=samples,
                    width_mm=width, pitch_mm=pitch, ray_power=b.power, captured_fraction=fraction,
                    phase_step_rad=phase_step, beamlet_phase_error_rad=error,
                    phase_reference="minimum optical path of the selected beamlets, exp(+i k OPL)",
                    origin_mm=list(face.origin), x_axis=list(face.frame[0]), y_axis=list(face.frame[1]),
                    normal=list(face.frame[2]))
    return Pupil(field, pitch, src.wavelength_nm, metadata)
