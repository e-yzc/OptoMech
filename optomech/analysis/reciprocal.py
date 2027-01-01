"""Polarized single-mode coupling across a common collimated pupil in air."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import mechanics, wave
from ..engine.trace import TraceResult, trace
from ..rays.queries import check_path
from ..scene import Scene, SceneError, Source, Vec
from ..scene.build import check_gaussian_divergence
from ..wave.edge import mode_power
from .field_quality import FieldReport
from .measures import fields
from .report import EDGE_LIMIT, EDGE_RESIDUAL, field_diagnostics, field_limit, wave_report

TOLERANCE_DB = 0.1


def reciprocal_overlap(forward: np.ndarray, backward: np.ndarray, area_mm2: float | np.ndarray) -> complex:
    """Return the complex coupling amplitude between physically counter-propagating fields.

    Both arrays have shape (..., 2) in the SAME transverse axes. Backward is launched
    from a unit-power receiver mode. Reciprocity pairs fields bilinearly: the
    backward launch has already reversed propagation, so do not conjugate it here.
    Supply a scalar pixel area or quadrature weights broadcastable to the grid.
    """
    f, b = np.asarray(forward), np.asarray(backward)
    if f.shape != b.shape or f.shape[-1:] != (2,) or not f.size:
        raise ValueError("Expected matching transverse fields of shape (..., 2)")
    area = np.broadcast_to(np.asarray(area_mm2, dtype=float), f.shape[:-1])
    if not np.isfinite(area).all() or (area < 0).any() or not (area > 0).any():
        raise ValueError("Expected finite nonnegative area weights with nonzero total area")
    if not np.isfinite(f).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite transverse fields")
    return complex(np.sum(np.multiply(f, b, dtype=np.complex128).sum(axis=-1) * area, dtype=np.complex128))


def _field(result: TraceResult, plane: str, label: str, notes: list[str]) -> tuple[wave.Beamlets, float]:
    hits = result.detector_hits.get(plane, {})
    cache = fields(result)
    groups = cache.groups(hits)
    if len(groups) != 1 or not groups[0].power > 0:
        raise SceneError(f"No illuminated field at '{plane}'")
    b = groups[0]
    if b.missing or b.pol is None:
        raise SceneError(f"Incomplete polarized field at '{plane}'")
    reason = field_limit(groups)
    if reason:
        raise SceneError(reason)
    # Reuse the normal report and beamlet cache, without fitting moments.
    report = wave_report(hits, cache, quality=FieldReport("fast", None))
    warnings = field_diagnostics(hits, result, plane, {"wave": report})
    notes.extend(f"{label}: {message}" for message in warnings)
    # A monitor has no local fibre mode, so the standard report doesn't
    # estimate edge errors there. Flag a large cut for the pupil projection.
    if "mode_radius_mm" not in hits and EDGE_RESIDUAL * report.get("edge_power_share", 0)**2 > EDGE_LIMIT:
        notes.append(f"{label}: The field at '{plane}' is blurred at a cut edge. Check overlap with more rays.")
    power = float(wave.port_power(hits, groups)[0])
    if not power > 0:
        raise SceneError(f"No measurable field power at '{plane}'")
    return b, power


def _sample(result: TraceResult, plane: str, pts: np.ndarray, area: float, label: str,
            notes: list[str]) -> tuple[np.ndarray, float]:
    b, power = _field(result, plane, label, notes)
    values = wave.field(b, pts)[0]
    grid_power = float(np.sum(np.abs(values)**2)) * area
    if not math.isclose(grid_power, float(wave.field_power(b)), rel_tol=1e-3):
        notes.append(f"{label}: {plane} grid misses field power. Increase width_mm or samples.")
    # The field sum has arbitrary launch normalization. Match the fibre
    # projection's edge correction without renormalizing a cropped grid.
    values *= math.sqrt(power / mode_power(b))
    return values, power


def _reverse(v: Vec) -> Vec:
    return (-v[0], -v[1], -v[2])


def reciprocal_coupling(scene: Scene, source: str, monitor: str, detector: str, *, width_mm: float,
                        samples: int = 128, direction: str = "forward", analyzer: str | None = None) -> dict:
    """Compare direct and reciprocal LP01 amplitudes in detector x,y for one coherent input.

    Choose a monitor spanning the entire return beam, crossed once in the
    selected direction on every path into the detector. The integration square
    is centred on that monitor. Use a collimated pupil in air. Increase both
    the grid resolution and the number of rays to check weak leakage.
    The two methods have independent global phase references. Coupling here
    is relative to pupil power and includes losses downstream of the monitor.
    Every collected path must pass the monitor and, if provided, the
    analyzer before it. Coupled powers are pre-facet. Guided powers include
    receiver facet transmission (unity without a modelled fibre port).
    """
    if type(samples) is not int or not 2 <= samples <= 2048 or not math.isfinite(width_mm) or width_mm <= 0:
        raise SceneError("Use 2 to 2048 samples per axis and a positive finite width_mm")
    if direction not in ("forward", "backward"):
        raise SceneError("Select forward or backward pupil direction")
    src = next((s for s in scene.sources if s.name == source), None)
    if not src or not src.wave or src.polarization is None or src.linewidth_mhz or src.spectral_parent:
        raise SceneError("Select one polarized monochromatic wave source")
    if scene.min_child_power or scene.ghost_order:
        raise SceneError("Reciprocal coupling requires ghosts and child power pruning to be off")
    if any(s.kind == "faraday" for s in scene.surfaces):
        raise SceneError("Reciprocal coupling does not support Faraday rotators")
    pupil, _ = scene.detector_direction(monitor, direction)
    target, _ = scene.detector_direction(detector, "forward")
    if pupil.type != "monitor" or target.type != "detector" or target.mode_field is None:
        raise SceneError("Select a pupil monitor and a detector with a fibre mode")
    diameter = float(target.mode_field.diameter_mm(src.wavelength_nm)[0])
    check_gaussian_divergence(src.wavelength_nm, diameter, f"Reverse launch from '{detector}'")
    trial = replace(scene.with_direction(monitor, direction), sources=[src], coupling_model="field",
                    trace_blockers=mechanics.blockers(scene), nominal=None)
    step = width_mm / samples
    axis = (np.arange(samples) - (samples - 1) / 2) * step
    pts = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    notes: list[str] = []

    def run(model: Scene, label: str) -> TraceResult:
        result = trace(model, record_paths=True)
        if result.stopped_at_bounce_limit:
            raise SceneError("Bounce limit reached during reciprocal analysis")
        notes.extend(f"{label}: {note}" for note in result.notes)
        # check_path matches the first selected monitor encounter on each
        # branch. Comparing to all arrivals catches repeat crossings too.
        prefix = [analyzer, monitor] if model is trial and analyzer is not None else [monitor]
        for path in ([prefix, [*prefix, detector]] if model is trial else [prefix]):
            arrivals = result.detector_hits.get(path[-1], {}).get("power", np.empty(0))
            count = np.count_nonzero(arrivals > 0)
            if not count:
                if model is trial:
                    raise SceneError(f"No illuminated field at '{path[-1]}'")
                continue
            matches = check_path(model, result, path, strict=False).events
            if np.count_nonzero(matches.power > 0) != count:
                raise SceneError(f"{label}: Every illuminated branch must cross {' then '.join(path)} once in order")
        return result

    result = run(trial, "Forward")
    forward, power = _sample(result, monitor, pts, step**2, "Forward", notes)
    face = result.detector_hits[detector]
    beam, received = _field(result, detector, "Forward", notes)
    direct = wave.mode_overlaps(beam, wave.mode_radius(face))[0] * math.sqrt(received)

    # A right-handed launch frame looking back towards the pupil. Negating
    # the source's local y coefficient keeps both modes in the detector basis.
    x, y, z = target.surfaces[0].frame
    frame = x, _reverse(y), _reverse(z)
    opposite = "backward" if direction == "forward" else "forward"
    surface = replace(pupil.surfaces[0], monitor_direction=opposite, monitor_selection=None)
    elements = [replace(e, surfaces=[surface]) if e is pupil else e for e in scene.elements]
    amplitudes = np.zeros(2, complex)
    reference = None
    for i, pol in enumerate(((1+0j, 0j), (0j, -1+0j))):
        mode = Source(src.name, "gaussian", target.position, frame, src.wavelength_nm, src.rays, 1.,
                      waist_diameter=diameter, polarization=pol, polarization_given=True, reciprocal_basis=True)
        reverse = replace(trial, sources=[mode], elements=elements)
        label = f"Reverse {'xy'[i]}"
        result = run(reverse, label)
        back = result.detector_hits.get(monitor, {})
        if "power" not in back or not (back["power"] > 0).any():
            notes.append(f"{label} launch did not illuminate '{monitor}'. Its amplitude is set to zero.")
            continue
        backward, _ = _sample(result, monitor, pts, step**2, label, notes)
        # groups() removes the shortest OPL separately for each launch.
        # Restore the difference to preserve relative phase after projection.
        origin = float(back["opl"][back["beam_source"] >= 0].min())
        if reference is None:
            reference = origin
        phase = np.exp(1j * beam.k * (origin - reference))
        amplitudes[i] = reciprocal_overlap(forward, backward, step**2) * phase
    if reference is None:
        raise SceneError(f"Neither receiver polarization reached '{monitor}'")
    coupled = float(np.sum(np.abs(amplitudes)**2))
    actual = float(np.sum(np.abs(direct)**2))
    # Absolute errors alone hide arbitrarily large ratios on weak signals.
    if abs(coupled - actual) > 1e-3 * power or max(coupled, actual) > 10**(TOLERANCE_DB / 10) * min(coupled, actual):
        notes.append("Direct and reciprocal powers disagree. Check pupil coverage, sampling and path selection.")
    transmission = target.fiber_port.end.transmission if target.fiber_port else 1.0
    return dict(facet_transmission=transmission, guided_power=coupled * transmission,
                direct_guided_power=actual * transmission,
                amplitudes=amplitudes, direct_amplitudes=direct, coupled_power=coupled, direct_coupled_power=actual,
                coupling=coupled / power, pupil_power=power, diagnostics=list(dict.fromkeys(notes)))
