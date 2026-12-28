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

from ..scene import Scene, SceneError, Source
from .angular import AngularGrid
from .physical_path import PathStep
from .scaled import fourier
from .surface_transport import PupilMap, pupil_map


def mount_bores(scene: Scene) -> dict[str, float]:
    """Only simple coaxial through bores can be represented by a pupil stop."""
    from ..mechanics import blockers

    lenses = {e.name: e for e in scene.elements if e.type == "lens" and e.mount}
    bores = {}
    if lenses:
        for b in blockers(scene):
            if b.role != "mount" or b.owner not in lenses or not b.bore_radius or b.bore_end is not None:
                continue
            el = lenses[b.owner]
            axis = [math.cos(b.yaw), math.sin(b.yaw), 0.]
            if (b.anchor is not None and math.dist(b.anchor, el.position) < 1e-8 and
                    not b.pitch and abs(np.dot(axis, el.axis)) > 1 - 1e-12):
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


def _sample(field: np.ndarray, grid: AngularGrid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of the slowly varying pupil envelope."""
    u, v = (x-grid.x[0])/grid.pitch_mm, (y-grid.x[0])/grid.pitch_mm
    i, j = (np.clip(np.floor(a).astype(int), 0, grid.samples-2) for a in (u, v))
    u, v = u-i, v-j
    return ((1-v)*((1-u)*field[j, i] + u*field[j, i+1])
            + v*((1-u)*field[j+1, i] + u*field[j+1, i+1]))


def _pupil(p: PupilMap, grid: AngularGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.hypot(grid.x[:, None], grid.x)
    if p.radius_mm[-1] > grid.x[-1]:
        raise SceneError(f"Surface pupil needs width_mm above {2*p.radius_mm[-1]*grid.samples/(grid.samples-1):.5g} mm")
    sine = np.interp(r, p.radius_mm, p.sine)
    opl = np.interp(r, p.radius_mm, p.opl_mm)
    amplitude = np.interp(r, p.radius_mm, p.amplitude, right=0.)
    # d²s = cos(theta) dOmega. Project the full OPL, including its axial piston.
    wavelength = grid.wavelength_nm * 1e-6
    transfer = amplitude * (1-sine*sine)**.25 * np.exp(1j*math.tau/wavelength * opl)
    step = max(abs(p.exit_sine)) * grid.pitch_mm / wavelength
    if step >= .5:
        raise SceneError("Surface pupil phase exceeds Nyquist. Increase samples or check conjugate distances.")
    if step > .15:
        grid.diagnostics.append("Rapid pupil phase variation. Check convergence with a finer pupil grid.")
    return r, sine, transfer


def _focus(field: np.ndarray, grid: AngularGrid, p: PupilMap, output: AngularGrid) -> np.ndarray:
    """Adjoint pupil projection in sine coordinates with the area Jacobian."""
    lam = grid.wavelength_nm * 1e-6
    n = grid.samples
    u = (np.arange(n) - (n-1)/2) * (2*p.sine[-1]/n)
    if output.width_mm * (u[1]-u[0]) > lam or output.pitch_mm * 2*p.sine[-1] > lam:
        raise SceneError("Focal grid exceeds the sampled angular bandwidth. Increase samples or reduce output_width_mm.")
    # Reverse the annulus map including the area Jacobian dr_x dr_y / (ds_x ds_y).
    factor = np.divide(p.transmission, p.amplitude, out=np.zeros_like(p.amplitude), where=p.amplitude > 0)
    factor /= (1-p.sine*p.sine)**.25
    angular = np.empty_like(field)
    for row in range(0, n, 64):
        sl = slice(row, row+64)
        s = np.hypot(u, u[sl, None])
        ratio = np.interp(s, p.sine, p.radius_mm) / np.where(s > 0, s, 1.)
        values = _sample(field, grid, ratio*u, ratio*u[sl, None])
        opl = np.interp(s, p.sine, p.opl_mm)
        angular[sl] = values * np.interp(s, p.sine, factor, right=0.) * np.exp(1j*math.tau/lam * opl)
    return fourier(angular, u, output.x / lam) / (1j*lam)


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
        radius, sine, forward = _pupil(p, grid)
        beam = -1j * math.sqrt(launch) * _spectrum(sine, src.waist_diameter/2, lam) * forward
        del radius, sine, forward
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
    r, sine, transfer = _pupil(back, grid)
    mode = end.element.mode_field
    mfd = float(mode.diameter_mm(wl)[0]) if mode else 0.
    shift = -np.asarray(src.frame[:2]) @ end.offset_mm
    offset = float(np.linalg.norm(shift))
    # The receiver centre changes the pupil phase by k s·offset.
    reciprocal = None
    aperture = end.element.aperture
    if mfd and aperture.shape == "circle" and aperture.radius >= 2*mfd:
        scale = np.divide(sine, r, out=np.zeros_like(sine), where=r > 0)
        tilt = scale * (shift[0]*grid.x + shift[1]*grid.x[:, None])
        mode_pupil = transfer * _spectrum(sine, mfd/2, lam) * np.exp(-1j*math.tau/lam*tilt)
        reciprocal = float(abs(np.einsum("ij,ij->", beam, mode_pupil) * grid.pitch_mm**2)**2)
        del scale, tilt, mode_pupil
    pupil_power = float(np.sum(abs(beam)**2 * np.interp(r, back.radius_mm, back.transmission, right=0.))
                        * grid.pitch_mm**2)
    del r, sine, transfer
    path.append(dict(element=receiver[0].element.name, kind="surface_group", incident_power=grid.power(beam),
                     power=pupil_power, pupil_radius_mm=float(back.radius_mm[-1])))
    width = output_width_mm or max(12*lam/back.sine[-1], 10*mfd + 2*offset)
    out = AngularGrid(float(width), grid.samples, wl, grid.padding)
    out.diagnostics.extend(grid.diagnostics)
    out.unresolved |= grid.unresolved
    focus = _focus(beam, grid, back, out)
    focus_power = out.power(focus)
    error = abs(focus_power - pupil_power) / max(pupil_power, 1e-300)
    if error > 1e-3:
        out.diagnostics.append(f"Focal window power differs from the pupil integral by {error:.2%}. "
                               "Check both grid widths and sampling.")
    if error > .01:
        out.unresolved = True
    details = dict(path=path, pupil_width_mm=grid.width_mm, sampled_power=launch,
                   pupil_power=pupil_power, focus_power=focus_power, focus_power_error=float(error))
    if reciprocal is not None:
        details["reciprocal_power"] = reciprocal
    used = {s.element.name: bores[s.element.name] for s in steps if s.element.name in bores}
    if used:
        details["mount_bore_radius_mm"] = used
    return out, focus, details
