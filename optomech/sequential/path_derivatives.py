"""Pose velocities and reference-sphere derivatives for fixed optical paths."""

import math
from bisect import bisect_left

import numpy as np


def frame_motion(trace, variables):
    """World translation and angular velocity of every optical vertex."""
    faces = trace.system.surfaces
    frames = list(trace.system.frames())
    poses = np.array([[*frames[i-1][0], *frames[i-1][1].T.ravel()] for i in trace.numbers])
    motion = np.zeros((len(poses), len(variables), 6))
    axes = np.eye(3)
    parents = [axes]
    for i, face in enumerate(faces[1:]):
        parents.append(axes)
        if face.coordinate_break:
            axes = frames[i][1]
    for j, row in enumerate(variables):
        index, key = row["surface"], row["vary"]
        face = faces[index]
        lo, hi = row["bounds"]
        scale = hi - lo
        first = bisect_left(trace.numbers, index)
        if key == "thickness":
            motion[bisect_left(trace.numbers, index+1):, j, :3] = scale * parents[index+1][:, 2]
            continue
        moving = motion[first:None if face.coordinate_break else first+1, j]
        if key.startswith("decenter_"):
            moving[:, :3] = scale * parents[index][:, int(key == "decenter_y_mm")]
        if key.startswith("tilt_"):
            # In Rz Ry Rx the instantaneous axes are local X, yawed Y and parent Z.
            vertex, rotation = frames[index-1]
            yaw = math.radians(face.tilt_deg[2])
            axis = {"x": rotation[:, 0], "y": parents[index] @ [-math.sin(yaw), math.cos(yaw), 0],
                    "z": parents[index][:, 2]}[key[5]]
            omega = math.radians(scale) * axis
            moving[:, 3:] = omega
            moving[:, :3] = np.cross(omega, poses[first:first+len(moving), :3] - vertex)
    return poses.tolist(), motion


def _pupil_derivative(trace, i, changes):
    """Signed axial exit-pupil distance and incident image index derivatives."""
    t = trace.tables[i]
    size = len(changes)
    dc, gap, dn = np.zeros((3, len(t), size))
    for j, (k, kind, scale) in enumerate(changes.seeds[i]):
        if kind == -3:
            dn[k+1, j] = scale
        elif kind == -2:
            gap[k, j] = scale
        elif kind in (-1, 1):
            dc[k, j] = scale if kind == -1 else 2 * scale
    if changes.dependent is not None:
        dc[changes.dependent] += changes.dc
    for k in range(len(t)-1):
        if trace.mirror[k]:
            dn[k+1] = dn[k]
    y, u = 0., 1.
    dy, du = np.zeros(size), np.zeros(size)
    for k in range(trace.stop_index+1, len(t)):
        length = t[k, 0] - t[k-1, 0]
        y += length*u
        dy += length*du + gap[k]*u
        mu = -1. if trace.mirror[k] else t[k, 3] / t[k, 4]
        dm = (dn[k]-mu*dn[k+1])/t[k, 4] if not trace.mirror[k] and k+1<len(t) else 0.
        c = t[k, 1] + 2*trace.a2[k]
        du = mu*du + dm*(u+c*y) + (mu-1)*(dc[k]*y+c*dy)
        u = mu*u + (mu-1)*c*y
    if abs(u) <= 1e-12:
        return None, None, dn[-1]
    return y/u, (dy-(y/u)*du)/u, dn[-1]


def opd_columns(trace, i, changes, rays, slopes, custom):
    """Differentiate the intersection with the moving reference sphere and remove piston."""
    from .surface_imaging import _radius

    w = rays[:, 5] / rays[:, 5].sum()
    xy, direction = rays[:, :2], rays[:, 2:5]
    log = slopes[:, :, 2]
    relative = log - (log @ w)[:, None]
    if custom:
        origin = w @ xy
        center = np.einsum("n,mni->mi", w, slopes[:, :, :2]) + (relative*w) @ xy
    else:
        origin, center = xy[0], slopes[:, 0, :2]
    radius = _radius(trace, i, origin, 0.)
    length, dl, dn = _pupil_derivative(trace, i, changes)
    if trace.frames or length is None:
        if changes.motion is None:
            return None
        poses = np.asarray(changes.frames)
        offset = origin @ poses[-1, 3:9].reshape(2, 3)
        vector = poses[-1, :3] + offset - poses[-2, :3]
        delta = changes.motion[-1, :, :3] - changes.motion[-2, :, :3]
        delta += np.cross(changes.motion[-1, :, 3:], offset) + center @ poses[-1, 3:9].reshape(2, 3)
        dr = (delta @ vector) / radius
    else:
        dr = (center @ origin + length*dl) / radius
    # |q + t*d|² = R². Corrected path uses t+R, avoiding cancellation.
    q = xy-origin
    along = (q*direction[:, :2]).sum(axis=1)
    perpendicular = -along[:, None]*direction
    perpendicular[:, :2] += q
    sq = (perpendicular**2).sum(axis=1)
    chord = np.sqrt(radius**2 - sq)
    if np.any(chord <= 1e-10*radius):
        return None
    correction = -along + sq/(radius+chord)
    t = correction-radius
    hit = perpendicular - chord[:, None]*direction
    product = np.einsum("ni,mni->mn", hit[:, :2], slopes[:, :, :2]-center[:, None, :])
    product += t * np.einsum("ni,mni->mn", hit, slopes[:, :, 3:6])
    dcor = (product - dr[:, None]*(sq/(radius+chord))) / chord
    index = trace.tables[i][-1, 3]
    path = (rays[:, 6] - rays[0, 6]) + index*(correction - correction[0])
    deriv = slopes[:, :, 6] + index*dcor + dn[:, None]*correction
    deriv -= (deriv @ w + (relative*w) @ path)[:, None]
    return ((deriv + .5*relative*(path-w@path))*np.sqrt(w)).T
