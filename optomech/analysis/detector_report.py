"""Polarization, wavefront and detector ray summaries."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from .. import wave
from ..wave.moments import _stokes_field
from .measures import both_directions as _both_directions
from .measures import (
    lit,
    measure,
    spot_summary,
    stokes,
)


def _r(x, digits: int = 6):
    return None if x is None else round(float(x), digits)


def _power(x) -> float:
    """A power for the report: six decimals, and six significant figures below 1e-3, so that a leak through a filter
    (1e-9 of a laser), or a source of small power, does not read as 0."""
    x = float(x)
    return _r(x) if abs(x) >= 1e-3 else float(f"{x:.6g}")


def _stokes_figures(s: np.ndarray) -> dict:
    """The block's numbers from S1..S3 over S0: the Stokes values, the degree of polarization, the angle of the
    polarization ellipse's major axis (deg, in (-90, 90], from local x toward local y; None where the light has no
    linear part) and its ellipticity (minor over major axis of the polarized part, + for right-handed, as S3; None
    where the light is unpolarized)."""
    from .._native import native

    dop, angle, ellipticity = native.polarization_ellipse(s.tolist())
    out = {"stokes_s1": s[0], "stokes_s2": s[1], "stokes_s3": s[2], "dop": min(dop, 1.0), "pol_angle_deg": angle,
           "ellipticity": ellipticity}
    return {k: None if v is None else _r(v, 4 if k == "pol_angle_deg" else 6) + 0.0 for k, v in out.items()}  # no -0.0


# A source whose field puts less than this share of the sources' port power at a detector is left out of the field's
# Stokes there (field_stokes): a dark fringe, whose field may not be measurable, adds at most this much.
DARK_SHARE = 1e-9


def field_stokes(gs: list[wave.Beamlets], n: int = 64) -> np.ndarray | None:
    """Integrated Stokes vector normalized by intensity. For one path, sample its Jones field on
    the moments grid. For multiple paths, integrate the polarization coherency matrix with the
    same path delays and edge corrections as port power. Independent sources add in power."""
    if all(b.pol is None for b in gs):
        return None
    ports = [wave._port(b) for b in gs]
    threshold = DARK_SHARE * sum(ports)
    total = np.zeros(4, dtype=np.float64)
    for b, port in zip(gs, ports):
        if not port > threshold:
            continue  # (all but) dark here: nothing to add
        if b.pol is None:  # independent scalar light in a mixed detector adds intensity only
            total[0] += port
            continue
        if wave.path_count(b) > 1:
            x, y = b.pol.T

            # Analyzer powers recover the diagonal difference and both quadratures of Ex Ey*.
            # Keep the copy labels: orthogonal copies of unpolarized input add incoherently.
            def intensity(component: np.ndarray) -> float:
                projected = replace(b, pol=np.column_stack((component, np.zeros_like(component))))
                return float(wave.port_products(projected)[1].real.sum())

            s0 = float(wave.port_products(b)[1].real.sum())
            if s0 > 0:
                total[0] += port
                total[1:] += port * (np.array([2 * intensity(x), intensity(x + y), intensity(x + 1j * y)]) / s0 - 1)
            continue
        try:
            E, power = _stokes_field(b, n)
        except wave.FieldError:
            return None
        scale = port / max(power, 1e-300)
        for t in range(E.shape[1] // 2):
            ex, ey = E[:, 2 * t], E[:, 2 * t + 1]
            ax, ay, cross = np.abs(ex) ** 2, np.abs(ey) ** 2, ex * np.conj(ey)
            total += scale * np.array([(ax + ay).sum(), (ax - ay).sum(), 2 * cross.real.sum(), 2 * cross.imag.sum()])
    if not total[0] > 0:
        return None
    return total[1:] / total[0]


def polarization_block(hits: dict[str, np.ndarray], gs: list[wave.Beamlets] | None = None) -> dict:
    """A detector's polarization block (polarized scenes only): Stokes S1..S3 over S0, degree of polarization, the
    linear angle (deg from the detector's local x toward its local y) and the ellipticity, from the rays (stokes()).
    With gs, the beamlets of a traced field: the same from the summed field under `field`."""
    out = _stokes_figures(stokes(hits))
    if gs:
        s = field_stokes(gs)
        if s is not None:
            out["field"] = _stokes_figures(s)
    return out


def wavefront_paths(hits: dict[str, np.ndarray]) -> np.ndarray:
    """One geometric fit per optical branch, independent of whether the field is traced.
    A whole-wave step can join two field pieces but still needs separate pistons in raw OPL.
    Passive monitors and polarization copies add no branch."""
    if "optical_path" in hits:
        return hits["optical_path"]
    if "pol_copy" in hits:
        return wave._copy_free_paths(hits["ray"], hits["path"], hits["pol_copy"])
    return hits["path"]


def _path_wavefronts(hits: dict[str, np.ndarray]) -> list[dict]:
    """One source's wavefront fits, split by crossing direction and optical path."""
    if "path" not in hits:
        return []
    path = wavefront_paths(hits)
    z = hits["dir"][:, 2]
    if (path == path[0]).all() and not _both_directions(hits):
        return []
    # Sort once so many paths do not require a scan of all the hits for each one.
    forward = z > 0
    order = np.lexsort((path, forward))
    cuts = np.flatnonzero((np.diff(path[order]) != 0) | np.diff(forward[order])) + 1
    rows = []
    for indices in np.split(order, cuts):
        group = {k: hits[k][indices] for k in ("x", "y", "dir", "opl", "power", "wavelength_nm")}
        if not lit(group):
            continue
        info = _ray_report(group, fit=True)
        first = indices[0]
        rows.append({"direction": "forward" if forward[first] else "backward", "path": int(path[first]),
                     **{key: info[key] for key in ("rays", "power", "mean_opl_mm", "wavefront_reference",
                                                   "wavefront_rms_waves")}})
    return sorted(rows, key=lambda row: -row["power"])


def _ray_report(hits: dict[str, np.ndarray], *, fit: bool) -> dict:
    # Preserve the raw crossing count. Only illuminated rays define spot extent, focus and wavefront.
    rays = hits["power"].size
    lit_rows = hits["power"] > 0
    if not lit_rows.all():
        hits = {key: hits[key][lit_rows] for key in ("x", "y", "dir", "power", "opl", "wavelength_nm")}
    from .._native import native

    out = json.loads(native.ray_report(hits["x"], hits["y"], hits["dir"], hits["power"], hits["opl"],
                                       hits["wavelength_nm"], rays, fit))
    if fit and out.get("collimated") is not None and out["wavefront_reference"] is None:
        # Multiple wavelengths need separate pistons. A nearly rank-deficient
        # pupil requires the general SVD fit too.
        reference = "plane" if out["collimated"] else "focus"
        out["wavefront_reference"] = reference
        out["wavefront_rms_waves"] = _r(measure(hits, "wavefront_rms_waves", reference)[0])
    return out


# A polarizer is named where it passes less than POLARIZER_CROSSED of the forward light that meets it (trace's
# polarizer_light), once that light carries at least POLARIZER_MIN_MET of the launched power.
POLARIZER_CROSSED = 1e-3
POLARIZER_MIN_MET = 1e-3


def ghost_report(signal: dict[str, np.ndarray] | None, ghosts: dict[str, np.ndarray] | None, order: int,
                 surfaces: list, *, alerts: list[dict] | None = None, detector: str = "",
                 diagnostics: list[str] | None = None) -> dict:
    """Rank reflection pairs by power and retain concentrated ghosts outside the display limit."""
    from .._native import native

    if ghosts is None or not lit(ghosts):
        return {"order_traced": order, "rays": 0, "power": 0.0, "paths": []}
    _, _, rms, power = spot_summary(signal) if signal is not None and lit(signal) else (0, 0, 0, 0)
    report, notes, paths = native.ghost_summary(
        ghosts["x"], ghosts["y"], ghosts["power"], ghosts["order"], ghosts["via"], order,
        [s.name for s in surfaces], power, rms, detector, alerts is not None)
    if alerts is not None:
        alerts.extend(json.loads(path) for path in paths)
    if diagnostics is not None:
        diagnostics.extend(notes)
    return json.loads(report)
