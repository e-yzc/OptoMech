"""Ray-resolved Jones pupils at a detector or passive monitor."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .. import wave
from ..engine.trace import trace
from ..scene import Scene, SceneError

_STATES = {"H": (1, 0), "V": (0, 1), "D": (1, 1), "A": (1, -1), "R": (1, -1j), "L": (1, 1j)}


def _unit(state: str | tuple[complex, complex] | np.ndarray) -> np.ndarray:
    if isinstance(state, str):
        if state not in _STATES:
            raise SceneError("Choose H, V, D, A, R or L or provide two Jones amplitudes")
        state = _STATES[state]
    vector = np.asarray(state, dtype=complex)
    norm = np.linalg.norm(vector)
    if vector.shape != (2,) or not np.isfinite(norm) or norm == 0:
        raise SceneError("A Jones state needs two finite amplitudes with nonzero norm")
    return vector / norm


@dataclass(frozen=True)
class JonesPupil:
    """One row per launch ID. Columns of matrix are responses to unit H and V.

    The matrix includes amplitude transmission and polarization phase. Propagation
    phase is separate (opl_mm), including the launch phase for wave sources. This
    is a ray transfer, without diffraction or a ray-density correction. Missing
    columns are zero, absent rows have NaN coordinates and path length. xy_mm is
    always in monitor coordinates. For a backward crossing, flip the detector's
    Jones y axis to keep x,y,k right handed, so R always means (1,-i)/sqrt(2)
    looking into the incident beam.
    """

    matrix: np.ndarray
    ray: np.ndarray
    xy_mm: np.ndarray
    opl_mm: np.ndarray
    present: np.ndarray
    input_power: np.ndarray
    wavelength_nm: float

    @property
    def valid(self) -> np.ndarray:
        """Rays with at least one recorded column, including ideal polarizer outputs."""
        return self.present[:, 0] | self.present[:, 1]

    def circular(self) -> np.ndarray:
        """Return the transfer matrix in the R,L basis for both input and output."""
        basis = np.column_stack((_unit("R"), _unit("L")))
        return basis.conj().T @ self.matrix @ basis

    def powers(self, incident: str | tuple[complex, complex] | np.ndarray,
               analyzer: str | tuple[complex, complex] | np.ndarray) -> tuple[float, float]:
        """Geometric powers in analyzer and orthogonal states, summed over all rays.

        States are H, V, D (+45 degrees), A (-45 degrees), R, L or complex x,y
        pairs. Project each amplitude directly to preserve deep extinction.
        """
        a, b = _unit(analyzer)
        projections = np.array([[a.conjugate(), b.conjugate()], [-b, a]])
        field = self.matrix @ _unit(incident)
        power = self.input_power @ (np.abs(field @ projections.T) ** 2)
        return float(power[0]), float(power[1])


def jones_pupil(scene: Scene, source: str, monitor: str, *, direction: str = "both") -> JonesPupil:
    """Trace H and V probes in one pass, independent of the source's configured polarization.

    Select a single crossing of a detector or monitor per ray. Repeated visits and
    recombined paths require field tracing. Keep all sources for hardware blocking
    and stable launch IDs, but return only the selected source.
    """
    src = next((s for s in scene.sources if s.name == source), None)
    if src is None:
        raise SceneError(f"Unknown source '{source}'")
    probe = replace(src, polarization=None, polarization_given=True)
    trial = replace(scene.with_direction(monitor, direction),
                    sources=[probe if s is src else s for s in scene.sources])
    # A branching threshold could prune one basis vector, violating linearity.
    result = trace(trial.without_couplings(), record_segments=False, wave=False, min_child_power=0)
    if result.stopped_at_bounce_limit or any(note.startswith("stopped:") for note in result.notes):
        raise SceneError("Jones pupil trace incomplete at a tracing limit")
    first = result.chief_ray_ids[source]
    ray = np.arange(first, first + src.rays)
    pupil = JonesPupil(np.zeros((src.rays, 2, 2), complex), ray, np.full((src.rays, 2), np.nan),
                       np.full(src.rays, np.nan), np.zeros((src.rays, 2), bool),
                       result.launch_power[ray], src.wavelength_nm)
    hits = result.detector_hits.get(monitor)
    if hits is None:
        return pupil
    rows = hits["ray"] - first
    keep = (rows >= 0) & (rows < src.rays) & (hits["power"] > 0)
    if not keep.any():
        return pupil
    rows = rows[keep]
    col = hits["pol_copy"][keep]
    if np.unique(2 * rows + col).size != len(rows):
        raise SceneError(f"Multiple crossings of '{monitor}' per ray. Select a single direction or path")
    backward = hits["dir"][keep, 2] < 0
    if backward.any() and not backward.all():
        raise SceneError(f"Select forward or backward at '{monitor}' for a Jones pupil")
    pupil.present[rows, col] = True
    paired = pupil.present.all(axis=1)
    if paired.any():
        # Monitors record the optical path directly. For detectors, remove
        # the copy seed by comparing the two surviving hits of each ray.
        paths = np.empty(pupil.present.shape, dtype=np.int64)
        paths[rows, col] = hits.get("optical_path", hits["path"])[keep]
        h, v = paths[paired].T
        if "optical_path" in hits:
            same = np.array_equal(h, v)
        else:
            deltas = np.unique((v - h) % wave.PATH_MODULUS)
            same = all(int(delta) in wave._SEED_STEPS for delta in deltas)
        if not same:
            raise SceneError(f"Different optical paths for H and V at '{monitor}'")
    pupil.xy_mm[rows] = np.column_stack((hits["x"][keep], hits["y"][keep]))
    pupil.opl_mm[rows] = hits["opl"][keep]
    # The tracer launches two half-power copies with the same ID, each
    # carrying a unit Jones vector and its own surviving optical power.
    scale = np.sqrt(hits["power"][keep] / (0.5 * pupil.input_power[rows]))
    pupil.matrix[rows, :, col] = hits["jones"][keep] * scale[:, None]
    if backward.all():
        pupil.matrix[:, 1, :] *= -1
    return pupil
