"""Local derivatives along the ordered paths recorded by a 3D trial."""

import math

import numpy as np

from .._native import native, workers
from ..engine.packing import index_table


def eligible(problem):
    # Keep the ordinary single-probe path for one control. Bound history and
    # tangent storage, and exclude launches that move with an element.
    scene = problem.scene
    m = len(problem.variables)
    return (problem._pose_trials and not problem.installed and not problem.wave
            and not scene.polarized and not problem.objective and 2 <= m <= 64
            and all(t.measure in ("centroid_mm", "rms_radius_mm") for t in problem.targets)
            and all(s.aim is None for s in scene.sources)
            and sum(s.rays for s in scene.sources)*m <= 1_000_000
            and all(s.kind in ("mirror", "refract", "detector", "edge")
                    and not s.cylinder and s.curvature_y is None for s in scene.traced_surfaces))


def _motion(problem, elements, path):
    velocities = np.zeros((len(path), len(problem.variables), 6))
    for i, face in enumerate(path):
        element = elements[face.element]
        for j, var in enumerate(problem.variables):
            if face.element not in var.of:
                continue
            if var.vary in ("yaw_deg", "pitch_deg"):
                x, y, _ = element.axis
                horizontal = math.hypot(x, y)
                if horizontal < 1e-8:
                    return None
                axis = (0., 0., 1.) if var.vary == "yaw_deg" else (y/horizontal, -x/horizontal, 0.)
                omega = np.radians(axis)
                velocities[i, j, 3:] = omega
                velocities[i, j, :3] = np.cross(omega, np.subtract(face.origin, element.position))
            else:
                velocities[i, j, :3] = problem._motion(j, face.element)
    return velocities.reshape(len(path), -1)


def _replay(problem, scene, result, rows, wavelength):
    indices = result.seg_surface[rows]
    if np.any(indices < 0) or not np.all(indices == indices[0]):
        return None
    path = [scene.traced_surfaces[i] for i in indices[0]]
    if path[-1].kind != "detector" or any(s.kind not in ("mirror", "refract") for s in path[:-1]):
        return None
    motion = _motion(problem, {e.name: e for e in scene.elements}, path)
    if motion is None:
        return None
    table = np.zeros((len(path), 7 + max(len(s.asphere) for s in path)))
    materials = index_table(path, np.array([wavelength]))
    frames, throughput = [], []
    for k, s in enumerate(path):
        n1, n2, coating = materials[k, 0, :3]
        if s.kind == "refract":
            segments = rows[:, k]
            sign = (result.seg_end[segments] - result.seg_start[segments]) @ s.frame[2]
            if np.all(sign < 0):
                n1, n2 = n2, n1
            elif not np.all(sign > 0):
                return None
            throughput.append(-1. if coating < 0 else 1. - coating)
        else:
            n1 = n2 = 1.
            throughput.append(-1. if s.kind == "detector" else 1.)
        frames.append([*s.origin, *np.ravel(s.frame)])
        table[k, :7] = (0., s.curvature, s.aperture_radius, n1, n2, s.conic, len(s.asphere))
        table[k, 7:7+len(s.asphere)] = s.asphere
    starts = result.seg_start[rows[:, 0]]
    directions = result.seg_end[rows[:, 0]] - starts
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths < 1e-9):
        return None
    launches = np.column_stack((starts, directions/lengths[:, None]))
    try:
        return native.surface_bundle(
            table, 0., math.inf, 1., 1., (0., 0.), 0, False, [0.]*len(path),
            [s.kind == "mirror" for s in path], throughput, len(rows), 65536, workers(),
            [(0, -1, 0.)]*len(problem.variables), full=True, frames=frames, motions=motion, launches=launches)
    except ValueError:
        return None


def jacobian(problem, run):
    from ..sequential.surface_derivatives import spot_columns

    scene, result = run
    order = np.lexsort((result.seg_bounce, result.seg_ray))
    counts = np.bincount(result.seg_ray)
    first = counts.cumsum() - counts
    blocks = []
    previous = None
    for target in problem.targets:
        h = problem.hits(run, target)
        ids = h["ray"]
        if not len(counts) or ids.max() >= len(counts) or len(np.unique(ids)) != len(ids):
            return None
        depth = counts[ids]
        if not depth.min() or depth.min() != depth.max():
            return None
        rows = order[first[ids, None] + np.arange(depth[0])]
        xy = np.column_stack((h["x"], h["y"]))
        key = (target.at, target.source)
        if previous is None or previous[0] != key:
            slopes = np.empty((len(problem.variables), len(ids), 3))
            for wavelength in np.unique(h["wavelength_nm"]):
                mask = h["wavelength_nm"] == wavelength
                data = _replay(problem, scene, result, rows[mask], wavelength)
                if data is None or not np.allclose(data[0][:, :2], xy[mask], rtol=1e-10, atol=1e-8):
                    return None
                slopes[:, mask] = data[1].reshape(len(slopes), -1, 7)[:, :, :3]
            previous = (key, slopes)
        else:
            slopes = previous[1]
        rays = np.zeros((len(ids), 6))
        rays[:, :2], rays[:, 5] = xy, h["power"]
        if target.measure == "centroid_mm":
            block = np.vstack([spot_columns(rays, slopes, f"centroid_{a}_mm", 0, None, 0) for a in "xy"])
        else:
            w = h["power"]/h["power"].sum()
            signed = (np.sqrt(w[:, None])*(xy-w@xy)).ravel()
            block = spot_columns(rays, slopes, target.measure, np.linalg.norm(signed), signed, target.target[0])
            if block is None:
                return None
        blocks.append(block/target.tolerance)
    columns = np.vstack(blocks)
    return columns if np.isfinite(columns).all() else None
