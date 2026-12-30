"""Two-dimensional pupil transport and coherent superposition before a focus.

A point in the focal plane indexes rays by their transverse direction cosines.
Trace them through the actual prescription to an air plane perpendicular to
the intervening beam. The area determinant converts density in direction
cosines to density on that plane. The receiver uses the adjoint change of
variables, then a Fourier integral in its own tilted frame.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np

from ..engine.packing import _sag_bound
from ..scene import Element, SceneError, Source, Surface, _is_number
from ..scene.values import frame_from_axis
from .angular import AngularGrid
from .launch import gaussian_beam
from .mesh_map import jacobian, remap
from .mesh_trace import trace_mesh
from .relay import _spectrum
from .scaled import fourier


@dataclass
class _Sheet:
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    opl: np.ndarray
    transmission: np.ndarray
    area: np.ndarray
    z: float
    pitch: float

    def phase(self, lam: float, weight: np.ndarray) -> np.ndarray:
        # The eikonal is unwrapped. An apparently smooth complex field alone
        # cannot reveal a slope aliased by a whole wavelength per sample.
        lit = self.valid & (weight > 1e-4 * weight.max())
        for i in (0, 1):
            mask = lit[1:] & lit[:-1] if i == 0 else lit[:, 1:] & lit[:, :-1]
            if np.any(mask & (np.abs(np.diff(self.opl, axis=i)) >= .5 * lam)):
                raise SceneError("Pupil phase exceeds Nyquist. Increase samples or check the image plane.")
        return np.exp(1j * (math.tau / lam) * self.opl)


def _project(faces: list[Surface], origins: np.ndarray, directions: np.ndarray, pitch: float,
             base: np.ndarray, frame: np.ndarray, grid: AngularGrid, *, reverse: bool = False,
             aperture: np.ndarray | None = None) -> _Sheet:
    """Intersect every outgoing ray with the same plane just clear of the last face."""
    hits, rays, opl, power, valid = trace_mesh(faces, origins, directions, grid.wavelength_nm)
    if aperture is not None:
        valid = valid & aperture
    if np.count_nonzero(valid) < 16:
        raise SceneError("Too few rays in the 2D pupil. Check alignment, clear apertures and sampling.")
    sign = -1 if reverse else 1
    dz = rays @ frame[2]
    if np.any(sign * dz[valid] <= 1e-8):
        raise SceneError("The pupil has grazing or backward rays at the reference plane")
    hits -= base
    height = hits @ frame[2]
    z = sign * float(np.max(sign * height[valid]))
    distance = np.divide(z - height, dz, where=valid, out=np.zeros_like(opl))
    opl += distance
    hits += rays * distance[..., None]
    x, y = hits @ frame[0], hits @ frame[1]
    area = jacobian(x, y, valid, pitch)
    valid = valid & (area > 0)
    if not np.any(valid):
        raise SceneError("No resolved pupil cells remain. Increase samples.")
    power[~valid] = 0
    opl[~valid] = 0
    return _Sheet(x, y, valid, opl, power, area, z, pitch)


def _cone(point: np.ndarray, axes: np.ndarray, faces: list[Surface], base: np.ndarray,
          frame: np.ndarray, grid: AngularGrid, *, reverse: bool) -> tuple[_Sheet, np.ndarray, np.ndarray]:
    """Sample a square around the first aperture in the point's local sine space."""
    s = faces[0]
    delta = np.asarray(s.origin) - point
    distance = float(np.linalg.norm(delta))
    if distance <= 0:
        raise SceneError("The focal point must be separated from the pupil")
    centre = axes[:2] @ delta / distance
    half = 1.12 * s.aperture_radius / distance
    for _ in range(4):
        pitch = 2 * half / grid.samples
        a = (np.arange(grid.samples) - (grid.samples-1)/2) * pitch
        u, v = a + centre[0], a + centre[1]
        r2 = u**2 + v[:, None]**2
        if r2.max() >= 1:
            raise SceneError("The angular pupil extends beyond the forward hemisphere")
        rays = np.sqrt(1-r2)[..., None] * (-axes[2] if reverse else axes[2])
        rays += u[:, None] * axes[0]
        rays += v[:, None, None] * axes[1]
        sheet = _project(faces, point, rays, pitch, base, frame, grid, reverse=reverse)
        if not (sheet.valid[[0, -1]].any() or sheet.valid[:, [0, -1]].any()):
            return sheet, u, v
        half *= 1.25
    raise SceneError("Angular mesh truncates the clear aperture. Check the pupil geometry.")


def _forward(sheet: _Sheet, amplitude: np.ndarray, grid: AngularGrid) -> tuple[np.ndarray, float]:
    """Transport differential power and reconstruct the envelope on a uniform plane."""
    lam = grid.wavelength_nm * 1e-6
    weight = abs(amplitude)**2 * sheet.transmission
    expected = float(weight.sum() * sheet.pitch**2)
    scale = np.divide(sheet.transmission, sheet.area, out=np.zeros_like(weight), where=sheet.valid)
    field = amplitude * np.sqrt(scale) * sheet.phase(lam, weight)
    sampled = remap(sheet.x, sheet.y, sheet.valid, field, grid.x, opl=sheet.opl,
                    live=weight > 1e-4 * weight.max(), half_wave=.5*lam)
    if expected:
        error = abs(grid.power(sampled) / expected - 1)
        if error > .001:
            grid.diagnostics.append(f"2D pupil mapping changes power by {error:.2%}. Check width_mm and samples.")
        if error > .01:
            grid.unresolved = True
    return sampled, expected


def _islands(valid: np.ndarray) -> Iterable[np.ndarray]:
    """Flood complete horizontal runs. Raster triangles always share axial edges."""
    pending = valid.copy()
    rows, cols = pending.shape
    while pending.any():
        mask = np.zeros_like(valid)
        stack = [divmod(int(pending.argmax()), cols)]
        while stack:
            i, j = stack.pop()
            if not pending[i, j]:
                continue
            row = pending[i]
            left = j + 1 - int(np.argmin(row[j::-1])) if not row[:j].all() else 0
            right = j + int(np.argmin(row[j:])) if not row[j:].all() else cols
            row[left:right] = False
            mask[i, left:right] = True
            for k in (i-1, i+1):
                if 0 <= k < rows:
                    run = pending[k, left:right]
                    starts = np.flatnonzero(run & ~np.r_[False, run[:-1]])
                    stack.extend((k, left + int(col)) for col in starts)
        yield mask


@dataclass(frozen=True)
class PupilSheet:
    """A calibrated ray mesh on a common transverse plane in air.

    x_mm and y_mm locate each sample in the plane. amplitude is a real,
    nonnegative input density amplitude (sqrt(power)/mm), including losses
    but before geometric area correction. pitch_mm is its input pitch.
    opl_mm is unwrapped and includes all relative phase offsets. To recover
    a folded footprint supply forward unit directions in this plane's frame
    and the unobstructed distance back to a regular pupil in propagate_sheets.
    """

    x_mm: np.ndarray
    y_mm: np.ndarray
    valid: np.ndarray
    amplitude: np.ndarray
    opl_mm: np.ndarray
    pitch_mm: float
    directions: np.ndarray | None = None

    def _fields(self, grid: AngularGrid, back: float) -> Iterable[np.ndarray]:
        if any(np.iscomplexobj(v) for v in (self.x_mm, self.y_mm, self.amplitude, self.opl_mm)):
            raise SceneError("Provide a real amplitude and put the phase in opl_mm")
        x, y, a, opl = (np.asarray(v, dtype=float) for v in (self.x_mm, self.y_mm, self.amplitude, self.opl_mm))
        valid = np.asarray(self.valid, dtype=bool)
        if (valid.ndim != 2 or any(v.shape != valid.shape or not np.isfinite(v[valid]).all()
                                  for v in (x, y, a, opl)) or np.any(a[valid] < 0)):
            raise SceneError("Use matching finite pupil arrays with non-negative amplitudes")
        if back:
            if self.directions is None or np.iscomplexobj(self.directions):
                raise SceneError("Backprojection requires forward unit directions for each pupil sample")
            d = np.asarray(self.directions, dtype=float)
            if (d.shape != (*valid.shape, 3) or not np.isfinite(d[valid]).all()
                    or np.any(d[..., 2][valid] <= 1e-8)
                    or np.any(abs(np.linalg.norm(d[valid], axis=1)-1) > 1e-9)):
                raise SceneError("Use forward unit pupil directions shaped (rows, columns, 3)")
            # Undo only the geometric flight in clear air. Diffraction then
            # accounts for the phase through *all* folds on that interval.
            length = np.divide(back, d[..., 2], out=np.zeros_like(opl), where=valid)
            x, y, opl = x-length*d[..., 0], y-length*d[..., 1], opl-length
        try:
            yield self._deposit(grid, x, y, a, opl, valid)
        except SceneError as exc:
            if not str(exc).startswith(("Overlapping pupil", "Folded pupil")):
                raise
            islands = iter(_islands(valid))
            first = next(islands)
            if np.array_equal(first, valid):
                raise
            yield self._deposit(grid, x, y, a, opl, first)
            for island in islands:
                yield self._deposit(grid, x, y, a, opl, island)

    def _deposit(self, grid: AngularGrid, x: np.ndarray, y: np.ndarray, a: np.ndarray, opl: np.ndarray,
                 valid: np.ndarray) -> np.ndarray:
        area = jacobian(x, y, valid, self.pitch_mm)
        if np.any(valid & (area <= 0) & (a > 0)):
            raise SceneError("Unresolved illuminated pupil cells. Refine the pre-focus mesh.")
        a = np.where(valid, a, 0.)
        opl = np.where(valid, opl, 0.)
        sheet = _Sheet(x, y, valid, opl, valid.astype(float), area, 0., self.pitch_mm)
        field, _ = _forward(sheet, a, grid)
        return field


def propagate_sheets(sheets: Iterable[PupilSheet], grid: AngularGrid, distance_mm: float,
                     *, output: AngularGrid | None = None, clear_air_mm: float = 0.) -> np.ndarray:
    """Superpose registered coherent sheets before diffracting through a caustic.

    distance_mm is measured from the supplied plane. With clear_air_mm,
    project each ray back that distance to a known regular plane before
    applying diffraction. This requires geometric OPL without any extra
    caustic phase for that interval. The input grid covers the earlier plane.
    """
    if not _is_number(clear_air_mm) or clear_air_mm < 0 or not _is_number(distance_mm) or distance_mm < 0:
        raise SceneError("Use nonnegative finite propagation and clear-air distances")
    if clear_air_mm:
        distance_mm += clear_air_mm
    total = np.zeros((grid.samples, grid.samples), complex)
    correction = np.zeros_like(total)
    seen = False
    for sheet in sheets:
        for field in sheet._fields(grid, clear_air_mm):
            seen = True
            term = field - correction
            result = total + term
            correction = (result-total)-term
            total = result
    if not seen:
        raise SceneError("Provide at least one pupil sheet")
    if output is None:
        return grid.propagate(total, distance_mm)
    from .scaled import scaled_fresnel

    if output is not grid:
        output.diagnostics.extend(grid.diagnostics)
    return scaled_fresnel(total, grid, output, distance_mm)


def _sample(beam: np.ndarray, grid: AngularGrid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Remove the mean phase ramp before cubic interpolation, then restore it.

    Even a small collimator displacement can produce many cycles across the
    pupil. Interpolating the phasors directly would attenuate a tilted wave.
    """
    def slope(a: np.ndarray) -> float:
        return float(np.angle(np.einsum("ij,ij->", a[:, 1:], a[:, :-1].conj())) / grid.pitch_mm)

    kx, ky = slope(beam), slope(beam.T)
    envelope = beam * np.exp(-1j * (kx * grid.x + ky * grid.x[:, None]))

    def weights(z: np.ndarray) -> tuple[np.ndarray, tuple]:
        u = (z - grid.x[0]) / grid.pitch_mm
        i = np.clip(u.astype(int), 1, grid.samples-3)
        t = u - i
        return i, (-t*(t-1)*(t-2)/6, (t+1)*(t-1)*(t-2)/2, -(t+1)*t*(t-2)/2, (t+1)*t*(t-1)/6)

    sampled = np.empty_like(beam)
    for start in range(0, grid.samples, 64):
        sl = slice(start, start+64)
        i, wx = weights(x[sl])
        j, wy = weights(y[sl])
        values = np.zeros_like(sampled[sl])
        for row, a in enumerate(wy, -1):
            for col, b in enumerate(wx, -1):
                values += a*b * envelope[j+row, i+col]
        sampled[sl] = values * np.exp(1j * (kx*x[sl] + ky*y[sl]))
    return sampled


def _receive(beam: np.ndarray, grid: AngularGrid, back: _Sheet, u: np.ndarray, v: np.ndarray,
             target: Element, output_width_mm: float | None) -> tuple[AngularGrid, np.ndarray, dict]:
    lam = grid.wavelength_nm * 1e-6
    mode = target.mode_field
    mfd = float(mode.diameter_mm(grid.wavelength_nm)[0]) if mode else 0.
    half = back.pitch * grid.samples / 2
    inside = np.maximum(abs(back.x), abs(back.y)) <= grid.x[-1]
    if (back.valid & ~inside).any():
        raise SceneError("The mapped receiving pupil exceeds width_mm. Increase the pupil window.")
    x, y = np.where(back.valid, back.x, 0.), np.where(back.valid, back.y, 0.)
    incident = _sample(beam, grid, x, y)
    angular = incident * np.sqrt(back.area * back.transmission)
    pupil = float(np.sum(abs(angular)**2) * back.pitch**2)
    angular *= back.phase(lam, abs(angular)**2)
    # A linear pupil phase moves the focus. Use nearest-neighbour coherence
    # to include the expected displacement when choosing the image window.
    def displacement(a: np.ndarray) -> float:
        phase = np.angle(np.einsum("ij,ij->", a[:, 1:], a[:, :-1].conj()))
        return float(abs(phase) * lam / (math.tau * back.pitch))

    shift = max(displacement(angular), displacement(angular.T))
    width = output_width_mm or (max(14 * lam / half, 10 * mfd) + 2*shift)
    out = AngularGrid(width, grid.samples, grid.wavelength_nm, grid.padding)
    if width * back.pitch > lam or out.pitch_mm * 2 * (half + max(abs(u.mean()), abs(v.mean()))) > lam:
        raise SceneError("Focal window exceeds the angular sampling range. Increase samples or reduce output_width_mm.")
    # The Fourier helper uses one common axis. Remove each axis offset from
    # the integration grid and restore its phase carrier at the detector.
    focus = fourier(angular, u - u.mean(), out.x / lam) / (1j * lam)
    focus *= np.exp(-1j * math.tau / lam * (u.mean()*out.x + v.mean()*out.x[:, None]))
    measured = out.power(focus)
    if pupil > grid.power(beam) * 1.001:
        out.diagnostics.append("Mapped pupil exceeds incident power. Refine the two-dimensional mesh.")
        out.unresolved = True
    error = abs(measured - pupil) / max(pupil, 1e-300)
    out.diagnostics.extend(grid.diagnostics)
    out.unresolved |= grid.unresolved
    if error > .001:
        out.diagnostics.append(f"Focal window power differs from the pupil integral by {error:.2%}. "
                               "Check output_width_mm and sampling.")
    if error > .01:
        out.unresolved = True
    details = dict(pupil_power=pupil, focus_power=measured, focus_power_error=error)
    if mfd and target.aperture.shape == "circle" and target.aperture.radius >= 2*mfd:
        mode_spectrum = _spectrum(np.hypot(u, v[:, None]), mfd / 2, lam)
        overlap = np.einsum("ij,ij->", angular, mode_spectrum) * back.pitch**2
        details["reciprocal_power"] = float(abs(overlap)**2)
    return out, focus, details


def _clear_extent(face: Surface, axis: np.ndarray) -> float:
    """Bound the axial extent of the whole face, including tilt and sag."""
    r = face.aperture_radius
    return float(r * np.linalg.norm(np.cross(face.frame[2], axis))) + _sag_bound(face, r)


def _focus_gap(optics: list[Surface], src: Source) -> int | None:
    """Find an interior focus between two complete refracting elements.

    In air the transverse Jacobian of a narrow pencil is affine in z.
    Its determinant is quadratic, so a point focus can have the same
    orientation on both sides. Check the extremum as well as both ends.
    """
    split = next((i for i, s in enumerate(optics) if s.element != optics[0].element), None)
    if split is None or any(s.kind != "refract" or s.element != optics[split].element for s in optics[split:]):
        return None
    front = optics[:split]
    if any(s.kind != "refract" for s in front) or not any(s.curvature or s.curvature_y or s.asphere for s in front):
        return None
    base = np.asarray(front[-1].origin)
    gap = np.asarray(optics[split].origin) - base
    length = float(np.linalg.norm(gap))
    if not length:
        return None
    frame = np.asarray(frame_from_axis(gap))
    near = _clear_extent(front[-1], frame[2])
    far = length - _clear_extent(optics[split], frame[2])
    if far <= near:
        return None
    hit, rays, _, _, valid = _pencil(front, src)
    dz = rays @ frame[2]
    if not valid.all() or np.any(dz <= 1e-8):
        return None
    slopes = rays[0] @ frame[:2].T / dz[0, :, None]
    xy = (hit[0]-base) @ frame[:2].T + (near - (hit[0]-base) @ frame[2])[:, None]*slopes
    a = xy[1:] - xy[0]
    b = (slopes[1:] - slopes[0]) * (far-near)
    c0, c2 = np.linalg.det(a), np.linalg.det(b)
    c1 = np.linalg.det(a+b) - c0 - c2
    t = -c1/(2*c2) if c2 else 0.
    if (c0 * (c0+c1+c2) <= 0 or
            (0 < t < 1 and (c0 + t*(c1+t*c2))*np.sign(c0) <= abs(c0)*1e-10)):
        return split
    return None


def _pencil(optics: list[Surface], src: Source):
    frame = np.asarray(src.frame)
    step = optics[0].aperture_radius * 1e-4
    origins = np.asarray(src.position) + step * np.vstack((np.zeros(3), frame[:2]))
    return trace_mesh(optics, origins[None], frame[2], src.wavelength_nm)


def _near_focus(optics: list[Surface], src: Source, detector: Surface) -> bool:
    """Probe the local transverse magnification from a parallel pencil of rays."""
    if not any(s.curvature or s.curvature_y or s.asphere for s in optics):
        return False
    step = optics[0].aperture_radius * 1e-4
    hit, rays, _, _, valid = _pencil(optics, src)
    normal = np.asarray(detector.frame[2])
    dz = rays @ normal
    if not valid.all() or np.any(dz <= 1e-8):
        return True
    distance = (np.asarray(detector.origin) - hit) @ normal / dz
    points = hit + rays * distance[..., None]
    # A narrow focus benefits from a separately sampled detector window.
    return bool(np.min(np.linalg.norm(points[0, 1:] - points[0, 0], axis=1)) < .25 * step)


def _incident(optics: list[Surface], initial: np.ndarray, src: Source, grid: AngularGrid,
              origin: np.ndarray, axes: np.ndarray) -> tuple[_Sheet, np.ndarray]:
    frame = np.asarray(src.frame)
    base = np.asarray(src.position)
    # Keep the incident field and eikonal referenced to the same air plane.
    first = optics[0]
    lead = max(0., float((np.asarray(first.origin) - base) @ frame[2]) - 2*first.aperture_radius)
    beam = grid.propagate(initial, lead)
    origins = base + lead*frame[2] + grid.x[:, None]*frame[0] + grid.x[:, None, None]*frame[1]
    return _project(optics, origins, frame[2], grid.pitch_mm, origin, axes, grid), beam


def _through(optics: list[Surface], initial: np.ndarray, src: Source, grid: AngularGrid,
             detector: Surface) -> tuple[AngularGrid, np.ndarray, dict]:
    """Carry a broad beam through a prescription and diffract to a non-focal plane."""
    sheet, beam = _incident(optics, initial, src, grid, np.asarray(detector.origin), np.asarray(detector.frame))
    if sheet.z > 0:
        raise SceneError("The detector overlaps the final pupil. Check its position and tilt.")
    pupil, projected = _forward(sheet, beam, grid)
    if sum(s.kind == "mirror" for s in optics) % 2:
        pupil *= -1
    result = grid.propagate(pupil, -sheet.z)
    step = dict(element=optics[-1].element, kind="mesh_group", surfaces=[s.name for s in optics],
                incident_power=grid.power(beam), power=grid.power(pupil), projected_power=projected)
    return grid, result, dict(path=[step], sampled_power=grid.power(initial), pupil_width_mm=grid.width_mm,
                              pupil_power=grid.power(pupil), focus_power=grid.power(result), mesh_method="forward")


def mesh_relay(faces: list[Surface], src: Source, target: Element, grid: AngularGrid, bores: dict[str, float],
               output_width_mm: float | None, initial: np.ndarray | None) -> tuple[AngularGrid, np.ndarray, dict]:
    """Join the launch and receiver via parallel reference planes in the air gap."""
    used = {s.element: bores[s.element] for s in faces if s.element in bores}
    if any(s.aperture and s.element in used for s in faces):
        raise SceneError("A mount bore combined with a shaped pupil is unsupported")
    optics = [replace(s, aperture_radius=min(s.aperture_radius, used[s.element])) if s.element in used else s
              for s in faces[:-1]]
    if (initial is not None and target.mode_field is None and output_width_mm is None
            and not _near_focus(optics, src, faces[-1])):
        out, image, details = _through(optics, initial, src, grid, faces[-1])
        if used:
            details["mount_bore_radius_mm"] = used
        return out, image, details
    path = []
    position = np.asarray(src.position)
    frame = np.asarray(src.frame)
    base = position
    z = 0.
    sampled = src.power
    if initial is None:
        # Expand the angular spectrum of a small waist through its collimator.
        split = next((i for i, s in enumerate(optics) if s.element != optics[0].element), None)
        if split is None or math.dist(position, optics[0].origin) < 10 * gaussian_beam(src)[2]:
            raise SceneError("A point launch needs a collimator at least ten Rayleigh ranges from the waist")
        base = np.asarray(optics[split-1].origin)
        frame = np.asarray(frame_from_axis(np.asarray(optics[split].origin) - base))
        front, u, v = _cone(position, np.asarray(src.frame), optics[:split], base, frame, grid, reverse=False)
        lam = src.wavelength_nm * 1e-6
        source = -1j * math.sqrt(sampled) * _spectrum(np.hypot(u, v[:, None]), src.waist_diameter/2, lam)
        beam, projected = _forward(front, source, grid)
        z = front.z
        del front
        if projected > sampled * 1.001:
            raise SceneError("Projected pupil power exceeds launch power. Refine the mesh.")
        path.append(dict(element=optics[0].element, kind="mesh_group", incident_power=sampled,
                         power=grid.power(beam), projected_power=projected))
        receiver = optics[split:]
    elif (split := _focus_gap(optics, src)) is not None:
        # Preserve the complex launch field on the exit pupil. Only the
        # homogeneous gap is crossed by diffraction, including its Gouy phase.
        base = np.asarray(optics[split-1].origin)
        frame = np.asarray(frame_from_axis(np.asarray(optics[split].origin) - base))
        front, incident = _incident(optics[:split], initial, src, grid, base, frame)
        sampled = grid.power(initial)
        beam, projected = _forward(front, incident, grid)
        z = front.z
        del front
        path.append(dict(element=optics[0].element, kind="mesh_group", incident_power=grid.power(incident),
                         power=grid.power(beam), projected_power=projected, propagation="angular_spectrum"))
        receiver = optics[split:]
    else:
        beam = initial
        sampled = grid.power(beam)
        receiver = optics
    # Use the same focal reference as the radial solver in the axial limit.
    # A detector displacement translates the Fourier window, independently
    # of the lens prescription. A folded route has no common launch axis.
    origin = np.asarray(target.position)
    detector = np.asarray(faces[-1].frame)
    offset = np.zeros(2)
    if not any(s.kind == "mirror" for s in optics):
        axis = np.asarray(src.frame[2])
        cosine = axis @ detector[2]
        if cosine > 0:
            reference = position + axis * ((origin - position) @ detector[2] / cosine)
            offset = detector[:2] @ (origin - reference)
            origin = reference
    back, u, v = _cone(origin, detector, receiver[::-1], base, frame, grid, reverse=True)
    back.opl -= u*offset[0] + v[:, None]*offset[1]
    if back.z < z:
        raise SceneError("The mapped pupil planes overlap. Check the air gap and lens orientations.")
    beam = grid.propagate(beam, back.z - z)
    if sum(s.kind == "mirror" for s in optics) % 2:
        beam *= -1
    out, focus, details = _receive(beam, grid, back, u, v, target, output_width_mm)
    path.append(dict(element=receiver[-1].element, kind="mesh_group", surfaces=[s.name for s in receiver],
                     incident_power=grid.power(beam), power=details["pupil_power"], distance_mm=back.z - z))
    details.update(path=path, sampled_power=sampled, pupil_width_mm=grid.width_mm, mesh_method="focal")
    if used:
        details["mount_bore_radius_mm"] = used
    return out, focus, details
