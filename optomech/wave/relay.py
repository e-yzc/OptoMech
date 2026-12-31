"""Scalar diffraction between well separated waist and pupil scales.

Project an axial Gaussian into the common pupil using the lens prescription.
The adjoint of that map projects the receiving mode backwards. A scaled
Fourier integral over direction cosines gives the field near the image point.
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import groupby

import numpy as np

from .._native import native, workers
from ..scene import Scene, SceneError, Source
from .angular import AngularGrid
from .physical_path import PathStep
from .surface_transport import PupilMap, pupil_map


def mount_bores(scene: Scene) -> dict[str, float]:
    """Only simple coaxial through bores can be represented by a pupil stop."""
    from ..mechanics import blockers
    from ..mechanics.shapes import frame

    lenses = {e.name: e for e in scene.elements if e.type == "lens" and e.mount}
    bores = {}
    if lenses:
        for b in blockers(scene):
            if b.role != "mount" or b.owner not in lenses or not b.bore_radius or b.bore_end is not None:
                continue
            el = lenses[b.owner]
            axis = frame(b)[0]
            # A seated carrier moves axially relative to the lens midpoint.
            if (b.anchor is not None and np.linalg.norm(np.cross(np.subtract(b.anchor, el.position), axis)) < 1e-8 and
                    abs(np.dot(axis, el.axis)) > 1 - 1e-12):
                bores[b.owner] = b.bore_radius
    return bores


def _map(group: list[PathStep], distance: float, wavelength: float, bores: dict[str, float],
         reverse: bool = False) -> PupilMap:
    faces = [step.surface for step in group]
    bore = bores.get(group[0].element.name)
    if bore:
        faces = [replace(s, aperture_radius=min(s.aperture_radius, bore)) for s in faces]
    axis = group[0].axis
    if reverse:
        faces.reverse()
        if not group[0].reflected:
            axis = -axis
    return pupil_map(faces, axis, distance, wavelength)


def _spectrum(sine: np.ndarray, waist: float, lam: float) -> np.ndarray:
    """Unit-power waist transformed to amplitude per direction-cosine area."""
    return math.sqrt(2 * math.pi) * waist / lam * np.exp(-(math.pi * waist / lam * sine)**2)


def _projection(p: PupilMap, grid: AngularGrid, waist: float, power: float = 0.,
                beam: np.ndarray | None = None, shift=(0., 0.), width: float = 0.):
    """Project the launch into a pupil or propagate a pupil to a receiving waist."""
    if p.radius_mm[-1] > grid.x[-1]:
        raise SceneError(f"Surface pupil needs width_mm above {2*p.radius_mm[-1]*grid.samples/(grid.samples-1):.5g} mm")
    wavelength = grid.wavelength_nm * 1e-6
    step = max(abs(p.exit_sine)) * grid.pitch_mm / wavelength
    if step >= .5:
        raise SceneError("Surface pupil phase exceeds Nyquist. Increase samples or check conjugate distances.")
    if step > .15:
        grid.diagnostics.append("Rapid pupil phase variation. Check convergence with a finer pupil grid.")
    columns = np.stack((p.radius_mm, p.sine, p.opl_mm, p.transmission, p.amplitude))
    try:
        return native.radial_projection(columns, beam if beam is not None else np.empty((0, 0), complex),
                                        grid.samples, grid.pitch_mm, wavelength, waist, power,
                                        float(shift[0]), float(shift[1]), width, workers())
    except ValueError as exc:
        raise SceneError(str(exc)) from exc


def surface_relay(steps: list[PathStep], src: Source, grid: AngularGrid, bores: dict[str, float],
                  output_width_mm: float | None, initial: np.ndarray | None) -> tuple[AngularGrid, np.ndarray, dict]:
    """One objective at focus, or two objectives relaying an on-axis waist."""
    groups = [list(g) for _, g in groupby(steps[:-1], key=lambda step: step.element.name)]
    if len(groups) not in (1, 2) or any(s.surface.kind not in ("mirror", "refract") for s in steps[:-1]):
        raise SceneError("Surface propagation needs a single axial objective or a pair of centred relay lenses")
    end = steps[-1]
    wl, lam = src.wavelength_nm, src.wavelength_nm*1e-6
    path = []
    launch = src.power
    span = groups[-1][0].distance_mm
    if len(groups) == 2:
        if src.type != "gaussian" or src.waist_position or any(s.reflected for s in steps):
            raise SceneError("The two-lens relay needs a Gaussian waist at launch and two transmitting lenses")
        first = groups[0]
        p = _map(first, first[0].distance_mm, wl, bores)
        if first[0].distance_mm < 10 * math.pi * (src.waist_diameter/2)**2 / lam:
            raise SceneError("The launch must be in the far field of the waist at the first lens")
        beam, _, _ = _projection(p, grid, src.waist_diameter/2, launch)
        projected = grid.power(beam)
        if projected > launch * 1.001:
            raise SceneError("Projected pupil power exceeds launch power. Refine the pupil sampling.")
        span -= p.distance_mm
        path.append(dict(element=first[0].element.name, kind="surface_group", incident_power=launch,
                         power=projected, pupil_radius_mm=float(p.radius_mm[-1])))
    else:
        if initial is None:
            raise SceneError("Missing incident field for a single objective")
        beam = initial
        launch = grid.power(initial)
    receiver = groups[-1]
    back = _map(receiver, end.distance_mm, wl, bores, reverse=True)
    span -= back.distance_mm
    if span < 0:
        raise SceneError("Surface reference planes overlap")
    beam = grid.propagate(beam, span)
    if receiver[0].reflected:
        beam *= -1
    mode = end.element.mode_field
    mfd = float(mode.diameter_mm(wl)[0]) if mode else 0.
    shift = -np.asarray(src.frame[:2]) @ end.offset_mm
    offset = float(np.linalg.norm(shift))
    # The receiver centre changes the pupil phase by k s·offset.
    aperture = end.element.aperture
    waist = mfd/2 if aperture.shape == "circle" and aperture.radius >= 2*mfd else 0.
    width = output_width_mm or max(12*lam/back.sine[-1], 10*mfd + 2*offset)
    focus, pupil_power, reciprocal = _projection(back, grid, waist, beam=beam, shift=shift, width=width)
    path.append(dict(element=receiver[0].element.name, kind="surface_group", incident_power=grid.power(beam),
                     power=pupil_power, pupil_radius_mm=float(back.radius_mm[-1])))
    out = AngularGrid(float(width), grid.samples, wl, grid.padding)
    out.diagnostics.extend(grid.diagnostics)
    out.unresolved |= grid.unresolved
    focus_power = out.power(focus)
    error = abs(focus_power - pupil_power) / max(pupil_power, 1e-300)
    if error > 1e-3:
        out.diagnostics.append(f"Focal window power differs from the pupil integral by {error:.2%}. "
                               "Check both grid widths and sampling.")
    if error > .01:
        out.unresolved = True
    details = dict(path=path, pupil_width_mm=grid.width_mm, sampled_power=launch,
                   pupil_power=pupil_power, focus_power=focus_power, focus_power_error=float(error))
    if waist:
        details["reciprocal_power"] = reciprocal
    used = {s.element.name: bores[s.element.name] for s in steps if s.element.name in bores}
    if used:
        details["mount_bore_radius_mm"] = used
    return out, focus, details
