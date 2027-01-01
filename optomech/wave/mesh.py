"""Two-dimensional pupil transport and coherent superposition before a focus.

A point in the focal plane indexes rays by their transverse direction cosines.
Trace them through the actual prescription to an air plane perpendicular to
the intervening beam. The area determinant converts density in direction
cosines to density on that plane. The receiver uses the adjoint change of
variables, then a Fourier integral in its own tilted frame.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..engine.packing import _sag_bound
from ..scene import Element, SceneError, Source, Surface
from ..scene.values import frame_from_axis
from .angular import AngularGrid
from .launch import gaussian_beam
from .mesh_map import jacobian
from .mesh_trace import trace_mesh
from .pupil_sheet import PupilSheet as PupilSheet
from .pupil_sheet import _forward, _Sheet
from .pupil_sheet import propagate_sheets as propagate_sheets
from .relay import _spectrum
from .scaled import fourier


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


def _sample(beam: np.ndarray, grid: AngularGrid, x: np.ndarray, y: np.ndarray, *, refocus: bool) -> np.ndarray:
    """Remove resolved phase ramps before interpolation, then restore them.

    A pupil that crossed a real focus can have many cycles of quadratic
    phase. Estimate its curvature from consecutive local phase steps and
    accept it only if it reduces variation after linear tilt is removed.
    """
    def slope(a: np.ndarray) -> complex:
        return complex(np.einsum("ij,ij->", a[:, 1:], a[:, :-1].conj()))

    def quadratic(a: np.ndarray) -> float:
        return float(np.angle(slope(a[:, 1:]*a[:, :-1].conj())) / (2*grid.pitch_mm**2))

    sx, sy = slope(beam), slope(beam.T)
    qx = qy = 0.
    if refocus:
        qx, qy = quadratic(beam), quadratic(beam.T)
        flat = beam * np.exp(-1j * (qx*grid.x**2 + qy*grid.x[:, None]**2))
        tx, ty = slope(flat), slope(flat.T)
        if abs(tx) + abs(ty) > abs(sx) + abs(sy):
            beam, sx, sy = flat, tx, ty
        else:
            qx = qy = 0.
        del flat
    kx, ky = np.angle(sx) / grid.pitch_mm, np.angle(sy) / grid.pitch_mm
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
        phase = kx*x[sl] + ky*y[sl]
        if qx or qy:
            phase += qx*x[sl]**2 + qy*y[sl]**2
        sampled[sl] = values * np.exp(1j * phase)
    return sampled


def _receive(beam: np.ndarray, grid: AngularGrid, back: _Sheet, u: np.ndarray, v: np.ndarray,
             target: Element, output_width_mm: float | None, *, refocus: bool) -> tuple[AngularGrid, np.ndarray, dict]:
    lam = grid.wavelength_nm * 1e-6
    mode = target.mode_field
    mfd = float(mode.diameter_mm(grid.wavelength_nm)[0]) if mode else 0.
    half = back.pitch * grid.samples / 2
    inside = np.maximum(abs(back.x), abs(back.y)) <= grid.x[-1]
    if (back.valid & ~inside).any():
        raise SceneError("The mapped receiving pupil exceeds width_mm. Increase the pupil window.")
    x, y = np.where(back.valid, back.x, 0.), np.where(back.valid, back.y, 0.)
    incident = _sample(beam, grid, x, y, refocus=refocus)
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


def _focus_gaps(optics: list[Surface], src: Source, *, point: bool = False) -> list[int]:
    """Air gaps where at least one illuminated pencil crosses a caustic.

    Between complete elements the transverse Jacobian of a pencil is affine
    in z. Its determinant is quadratic. Check its extremum as well as both
    ends to detect a point focus with equal parity on either side.
    """
    gaps = []
    powered = False
    for i, face in enumerate(optics[:-1], 1):
        if face.curvature or face.curvature_y or face.asphere:
            powered = True
        if not powered or face.element == optics[i].element:
            continue
        base = np.asarray(face.origin)
        gap = np.asarray(optics[i].origin) - base
        length = float(np.linalg.norm(gap))
        if not length:
            continue
        frame = np.asarray(frame_from_axis(gap))
        near = _clear_extent(face, frame[2])
        far = length - _clear_extent(optics[i], frame[2])
        if far <= near:
            continue
        # Probe a sparse set first. At a clipped rim, a nearly singular
        # pencil, or a rapidly varying determinant, refine the radial and
        # angular spacing before treating this air gap as a single sheet.
        for rings in (2, 4, 8):
            hit, rays, _, _, valid = _pencil(optics[:i], src, rings=rings, point=point)
            dz = rays @ frame[2]
            ok = np.all(valid & (dz > 1e-8), axis=1)
            if not ok.any():
                continue
            slopes = rays[ok] @ frame[:2].T / dz[ok, :, None]
            delta = hit[ok] - base
            xy = delta @ frame[:2].T + (near - delta @ frame[2])[..., None]*slopes
            a = xy[:, 1:] - xy[:, :1]
            b = (slopes[:, 1:] - slopes[:, :1]) * (far-near)
            c0, c2 = np.linalg.det(a), np.linalg.det(b)
            c1 = np.linalg.det(a+b) - c0 - c2
            t = np.divide(-c1, 2*c2, out=np.zeros_like(c1), where=c2 != 0)
            if np.any((c0 * (c0+c1+c2) <= 0) |
                      ((0 < t) & (t < 1) & ((c0 + t*(c1+t*c2))*np.sign(c0) <= abs(c0)*1e-10))):
                gaps.append(i)
                break
            margin = np.minimum(abs(c0), abs(c0+c1+c2))
            valley = (0 < t) & (t < 1) & (c0*c2 > 0)
            margin[valley] = np.minimum(margin[valley], abs(c0 + t*(c1+t*c2))[valley])
            if ok.all() and margin.min() > .25*abs(c0).max() and np.ptp(margin) < .15*margin.max():
                break
    return gaps


def _pencil(optics: list[Surface], src: Source, *, rings: int = 0, point: bool = False):
    frame = np.asarray(src.frame)
    step = optics[0].aperture_radius * 1e-4
    origins = np.asarray(src.position) + step * np.vstack((np.zeros(3), frame[:2]))
    if not rings:
        return trace_mesh(optics, origins[None], frame[2], src.wavelength_nm)
    radius = 2 * gaussian_beam(src)[3] if src.type == "gaussian" else src.diameter/2
    if point:
        lam, waist, _, _, _ = gaussian_beam(src)
        distance = math.dist(src.position, optics[0].origin)
        radius = 2 * distance * lam / (math.pi * waist)
    radius = min(radius, optics[0].aperture_radius)
    phi = np.arange(6*rings) * (math.tau / (6*rings))
    angles = np.cos(phi)[:, None]*frame[0] + np.sin(phi)[:, None]*frame[1]
    r = radius * np.minimum(np.arange(1, rings+1)/rings, 1-.1/rings)
    offsets = np.vstack((np.zeros(3), (r[:, None, None]*angles).reshape(-1, 3)))
    mesh = origins[None] + offsets[:, None]
    if point:
        directions = mesh - np.asarray(src.position) + distance * frame[2]
        directions /= np.linalg.norm(directions, axis=2, keepdims=True)
        return trace_mesh(optics, np.asarray(src.position), directions, src.wavelength_nm)
    return trace_mesh(optics, mesh, frame[2], src.wavelength_nm)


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


def _next_group(optics: list[Surface], beam: np.ndarray, grid: AngularGrid, base: np.ndarray,
                frame: np.ndarray, z: float, origin: np.ndarray, axes: np.ndarray) -> tuple[_Sheet, np.ndarray]:
    """Restart a ray sheet from a diffracted field just before the next lens.

    The wrapped phase between adjacent pixels gives the local transverse
    direction cosines. Carry the incident eikonal into the output sheet so
    both its projected slope and its accumulated phase include that tilt.
    """
    first = optics[0]
    lead = float((np.asarray(first.origin)-base) @ frame[2]) - _clear_extent(first, frame[2]) - 1e-6
    if lead <= z:
        raise SceneError("No clear air to restart the pupil mesh before the next lens.")
    incident = grid.propagate(beam, lead-z)
    lam = grid.wavelength_nm * 1e-6
    amplitude = abs(incident)
    # Anchor each unwrapped row at the brightest column. A phase singularity
    # inside the illuminated pupil cannot define a single incident sheet.
    col = int(np.argmax(amplitude) % grid.samples)
    phase = np.unwrap(np.angle(incident), axis=1)
    anchor = phase[:, col:col+1]
    phase += np.unwrap(anchor, axis=0) - anchor
    live = amplitude > .001 * amplitude.max()
    for axis in (0, 1):
        adjacent = live[1:] & live[:-1] if axis == 0 else live[:, 1:] & live[:, :-1]
        if np.any(abs(np.diff(phase, axis=axis)[adjacent]) >= .9*math.pi):
            raise SceneError("Intermediate pupil phase approaches Nyquist. Increase samples or separate wavefront sheets.")
    opl = phase * (lam / math.tau)
    dy, dx = np.gradient(opl, grid.pitch_mm)
    # Do not infer a normal from a dark node or noisy discarded tail.
    valid = live.copy()
    valid[:, 1:] &= live[:, :-1]
    valid[:, :-1] &= live[:, 1:]
    valid[1:] &= live[:-1]
    valid[:-1] &= live[1:]
    if np.sum(amplitude[~valid]**2) > 1e-4 * np.sum(amplitude**2):
        raise SceneError("Intermediate pupil has unresolved internal edges. Refine the mesh.")
    dx[~valid] = dy[~valid] = 0.
    r2 = dx**2 + dy**2
    if np.any(r2 >= 1):
        raise SceneError("Intermediate pupil has non-propagating directions. Refine the mesh.")
    rays = np.sqrt(1-r2)[..., None]*frame[2]
    rays += dx[..., None]*frame[0] + dy[..., None]*frame[1]
    origins = base + lead*frame[2] + grid.x[:, None]*frame[0] + grid.x[:, None, None]*frame[1]
    del phase, incident, dx, dy, r2, live
    sheet = _project(optics, origins, rays, grid.pitch_mm, origin, axes, grid, aperture=valid)
    sheet.opl += opl
    return sheet, amplitude


def mesh_relay(faces: list[Surface], src: Source, target: Element, grid: AngularGrid, bores: dict[str, float],
               output_width_mm: float | None, initial: np.ndarray | None) -> tuple[AngularGrid, np.ndarray, dict]:
    """Join the launch and receiver via parallel reference planes in the air gap."""
    used = {s.element: bores[s.element] for s in faces if s.element in bores}
    if any(s.aperture and s.element in used for s in faces):
        raise SceneError("A mount bore combined with a shaped pupil is unsupported")
    optics = [replace(s, aperture_radius=min(s.aperture_radius, used[s.element])) if s.element in used else s
              for s in faces[:-1]]
    forward = (initial is not None and target.mode_field is None and output_width_mm is None
               and not _near_focus(optics, src, faces[-1]))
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
        start = split
    else:
        beam = initial
        sampled = grid.power(beam)
        start = 0
    gaps = [i for i in _focus_gaps(optics, src, point=initial is None) if i > start]
    if forward:
        gaps.append(len(optics))
    for stop in gaps:
        group = optics[start:stop]
        if stop == len(optics):
            origin = np.asarray(faces[-1].origin)
            axes = np.asarray(faces[-1].frame)
        else:
            origin = np.asarray(group[-1].origin)
            axes = np.asarray(frame_from_axis(np.asarray(optics[stop].origin) - origin))
        if start == 0:
            front, incident = _incident(group, beam, src, grid, origin, axes)
        else:
            front, incident = _next_group(group, beam, grid, base, frame, z, origin, axes)
        base, frame, z = origin, axes, front.z
        beam, projected = _forward(front, incident, grid)
        del front
        path.append(dict(element=group[-1].element, kind="mesh_group", surfaces=[s.name for s in group],
                         incident_power=grid.power(incident), power=grid.power(beam), projected_power=projected,
                         propagation="angular_spectrum"))
        del incident
        start = stop
    if forward:
        if z > 0:
            raise SceneError("The detector overlaps the final pupil. Check its position and tilt.")
        if sum(s.kind == "mirror" for s in optics) % 2:
            beam *= -1
        image = grid.propagate(beam, -z)
        details = dict(path=path, sampled_power=sampled, pupil_width_mm=grid.width_mm,
                       pupil_power=grid.power(beam), focus_power=grid.power(image), mesh_method="forward")
        if used:
            details["mount_bore_radius_mm"] = used
        return grid, image, details
    receiver = optics[start:]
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
    out, focus, details = _receive(beam, grid, back, u, v, target, output_width_mm, refocus=len(path) > 1)
    path.append(dict(element=receiver[-1].element, kind="mesh_group", surfaces=[s.name for s in receiver],
                     incident_power=grid.power(beam), power=details["pupil_power"], distance_mm=back.z - z))
    details.update(path=path, sampled_power=sampled, pupil_width_mm=grid.width_mm, mesh_method="focal")
    if used:
        details["mount_bore_radius_mm"] = used
    return out, focus, details
