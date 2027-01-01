"""Polarization extinction measured with a rotating analyzer and a single-mode fibre."""

from dataclasses import replace
from math import isfinite, log10
from sys import float_info

from .. import wave
from ..scene import Scene, SceneError, check_rays
from .reciprocal import TOLERANCE_DB, reciprocal_coupling


def _db(desired: float, leakage: float) -> float | None:
    # Never turn a missing signal into infinite rejection.
    if not (isfinite(desired) and isfinite(leakage) and desired > 0 and leakage > 0):
        return None
    # Discard ratios at the roundoff scale of the Jones amplitudes.
    if min(desired, leakage) <= max(desired, leakage) * (32 * float_info.epsilon)**2:
        return None
    return 10 * (log10(desired) - log10(leakage))


_RATIOS = ("free_space_db", "fiber_db", "reciprocal_fiber_db", "enhancement_db")
_POWERS = ("pupil_power", "coupled_power", "reciprocal_coupled_power", "guided_power", "reciprocal_guided_power")
_EFFICIENCIES = ("coupling", "reciprocal_coupling")


def _refinement(history: list[dict]) -> dict:
    """Check the two analyzer settings separately so shared errors cannot cancel in a ratio."""
    spans: dict[str, float | None] = {}
    for key in _RATIOS:
        values = [item[key] for item in history]
        spans[key] = None if None in values else max(values) - min(values)
    for label in ("desired", "leakage"):
        for key in (*_POWERS, *_EFFICIENCIES):
            values = [item[label][key] for item in history]
            # Use a relative dB span even for a very weak mode. Zero is unresolved.
            spans[f"{label}.{key}"] = _db(max(values), min(values))

    def stable(keys) -> bool:
        return all(v is not None and v <= TOLERANCE_DB for k, v in spans.items()
                   if k.split(".")[-1] in keys)

    return dict(tolerance_db=TOLERANCE_DB, span_db=spans, ratios_stable=stable(_RATIOS),
                powers_stable=stable(_POWERS), efficiencies_stable=stable(_EFFICIENCIES))


def extinction(scene: Scene, source: str, analyzer: str, monitor: str, detector: str, *,
               width_mm: float, samples: int = 128, refine: bool = False, allow_large: bool = False) -> dict:
    """Measure the configured analyzer and its orthogonal setting without changing the scene.

    Put a full-beam monitor downstream of the analyzer in a collimated section
    facing the receiver. Coupling is measured before facet transmission.
    Guided power includes the receiving facet transmission.
    With refine, double rays twice and test a finer pupil grid independently.
    """
    polarizer = next((e for e in scene.elements if e.name == analyzer and e.type == "polarizer"), None)
    if polarizer is None:
        raise SceneError(f"Select a linear polarizer as analyzer, got '{analyzer}'")
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None:
        raise SceneError(f"Unknown source '{source}'")
    if refine and samples > 1024:
        raise SceneError("Use at most 1024 samples per axis with refinement")
    surface = polarizer.surfaces[0]

    def measure(rays: int, grid: int) -> dict:
        pair: dict = {}
        notes: list[str] = []
        for label, offset in (("desired", 0), ("leakage", 90)):
            angle = surface.pol_axis_deg + offset
            changed = replace(polarizer, surfaces=[replace(surface, pol_axis_deg=angle)])
            trial = replace(scene, nominal=None,
                            sources=[replace(s, rays=rays) if s is src else s for s in scene.sources],
                            elements=[changed if e is polarizer else e for e in scene.elements])
            check_rays(trial, allow_large)
            try:
                reading = reciprocal_coupling(trial, source, monitor, detector, width_mm=width_mm, samples=grid,
                                              analyzer=analyzer)
            except (SceneError, wave.FieldError) as exc:
                raise SceneError(f"{label} measurement at {angle:g} degrees: {exc}") from exc
            power = reading["pupil_power"]
            direct = reading["direct_coupled_power"]
            pair[label] = dict(angle_deg=angle, pupil_power=power, coupled_power=direct, coupling=direct / power,
                               facet_transmission=reading["facet_transmission"],
                               guided_power=reading["direct_guided_power"],
                               reciprocal_guided_power=reading["guided_power"],
                               reciprocal_coupled_power=reading["coupled_power"], reciprocal_coupling=reading["coupling"])
            notes.extend(f"{label}: {note}" for note in reading["diagnostics"])
        a, b = pair["desired"], pair["leakage"]
        free = _db(a["pupil_power"], b["pupil_power"])
        direct_db = _db(a["coupled_power"], b["coupled_power"])
        reciprocal_db = _db(a["reciprocal_coupled_power"], b["reciprocal_coupled_power"])
        enhancement = _db(a["coupling"], b["coupling"]) if free is not None and direct_db is not None else None
        if free is None or direct_db is None or reciprocal_db is None or enhancement is None:
            notes.append("Unresolved power ratio. Check the two analyzer settings and sampling.")
        elif abs(direct_db - reciprocal_db) > TOLERANCE_DB:
            notes.append(f"Fibre extinction differs by more than {TOLERANCE_DB} dB between the two projections.")
        return dict(rays=rays, samples=grid, **pair, free_space_db=free, fiber_db=direct_db,
                    reciprocal_fiber_db=reciprocal_db, enhancement_db=enhancement,
                    diagnostics=notes)

    levels = [(src.rays, samples)]
    if refine:
        levels.extend([(2 * src.rays, samples), (4 * src.rays, samples), (4 * src.rays, 2 * samples)])
    history = [measure(*level) for level in levels]
    final = history[-1]
    checks = _refinement(history) if refine else None
    if checks is not None:
        # Keep warnings from earlier samples visible even if the finest run is clean.
        notes = final["diagnostics"]
        seen = set(notes)
        for item in history[:-1]:
            for note in item["diagnostics"]:
                if note not in seen:
                    seen.add(note)
                    notes.append(f'{item["rays"]} rays, {item["samples"]} samples: {note}')
        failed = [key for key, span in checks["span_db"].items() if span is None or span > TOLERANCE_DB]
        if failed:
            notes.append(f"Unresolved or varying by more than {TOLERANCE_DB} dB: " + ", ".join(failed))
    return dict(source=source, analyzer=analyzer, monitor=monitor, detector=detector, width_mm=width_mm,
                model="field", converged=not final["diagnostics"] if refine else None,
                refinement=checks, **final, previous=history[:-1])
