"""Sampling stability of one detector reading at a fixed placement."""

from dataclasses import replace
from math import isfinite

from .. import wave
from ..engine.trace import trace
from ..scene import Scene, SceneError, check_rays, set_rays
from .measures import both_directions, lit, total_power
from .report import field_limit

READINGS = ("power", "port_power", "coupling")


def _reading(scene: Scene, detector: str, reading: str) -> tuple[float | None, str | None]:
    result = trace(scene, record_segments=False)
    hits = result.detector_hits.get(detector)
    if result.stopped_at_bounce_limit or result.notes:
        return None, "; ".join(result.notes) or "Bounce limit reached"
    if hits is None or not lit(hits):
        return None, "No illuminated samples"
    if reading == "power":
        value = total_power(hits)
    else:
        if both_directions(hits):
            raise SceneError(f"Select forward or backward on monitor '{detector}' for {reading}")
        if "beam_source" not in hits or not ((hits["beam_source"] >= 0) & (hits["power"] > 0)).any():
            return None, "No field samples"
        if ((hits["beam_source"] == -2) & (hits["power"] > 0)).any():
            return None, "Some light arrived without a beamlet"
        groups = wave.groups(hits)
        reason = field_limit(groups)
        if reason:
            return None, reason
        evaluate = wave.total_coupling if reading == "coupling" else wave.port_power
        value = float(evaluate(hits, groups)[0])
    if not isfinite(value) or value < 0 or (reading == "coupling" and value > 1 + 1e-10):
        return None, "Invalid detector reading"
    return value, None


def check_convergence(scene: Scene, detector: str, reading: str, *, rays: int = 500,
                      max_rays: int = 32000, atol: float = 0.001, allow_large: bool = False) -> dict:
    """Double samples per source until the last three readings span at most atol (absolute).
    Explicit ray lists stay fixed. Coupling always measures the field, even on a paraxial scene.
    """
    element = next((e for e in scene.elements if e.name == detector and e.type in ("detector", "monitor")), None)
    if element is None or reading not in READINGS:
        raise SceneError(f"Select a detector or monitor and one of {', '.join(READINGS)}")
    if reading == "coupling" and element.mode_field is None:
        raise SceneError(f"'{detector}' needs a fibre mode for coupling")
    if type(rays) is not int or rays < 1:
        raise SceneError("Use a positive integer for rays")
    if not isfinite(atol) or atol <= 0 or type(max_rays) is not int or max_rays < rays:
        raise SceneError("Use a finite positive atol and max_rays at least as large as rays")
    if not any(s.given is None and (reading == "power" or s.wave) for s in scene.sources):
        raise SceneError(f"{reading} needs a sampled source" + (" with a traced field" if reading != "power" else ""))
    trial = replace(scene, sources=[replace(s) for s in scene.sources], coupling_model="field")
    samples: list[dict] = []
    report = dict(detector=detector, measure=reading, atol=atol, samples=samples,
                  converged=False, status="max_rays")
    if reading == "coupling":
        report["model"] = "field"
    window: list[float] = []
    while True:
        set_rays(trial, rays)
        check_rays(trial, allow_large)
        try:
            value, reason = _reading(trial, detector, reading)
        except wave.FieldError as exc:
            value, reason = None, str(exc)
        sample: dict = dict(rays=rays, value=value)
        samples.append(sample)
        if value is None:
            sample["reason"] = reason
            window.clear()
        else:
            window = [*window[-2:], value]
            if len(window) == 3 and max(window) - min(window) <= atol:
                report.update(converged=True, status="converged")
                return report
        if rays == max_rays:
            if value is None:
                report["status"] = "unresolved"
            return report
        rays = min(2 * rays, max_rays)
