"""Polarization against optiland: its polarization ray trace (a 3x3 matrix P per ray, built from the Fresnel
amplitudes t_s, t_p of each face in the face's s, p basis) against the engine's Jones vector per ray
(`hits["jones"]`) and against tests/helpers/polar_reference.py.

Rays are followed one by one, skew to the faces and with a polarization that is neither s nor p at any face, so the
state turns and the transmitted power depends on it. optiland's P does not depend on the input state: the field it
gives out is E = P E0 for the engine's own launch field E0. Rotate each outgoing ray to the detector
normal, then compare the normalized coherency matrix J J^H / tr in detector x, y (free of the global phase).
Also compare power: optiland's |E|^2 is the squared amplitude transmission; the power a ray
carries through a face is |t|^2 (n2 cos t) / (n1 cos i), from the geometry of each hit.

optiland's z axis is the engine's x: optiland (X, Y, Z) = engine (y, z, x), a proper rotation.

optiland takes the s direction at a face as k0 x k1 and falls back to a fixed basis only where that is exactly zero;
at a face that leaves the direction unchanged (its stop and image surfaces) rounding can leave it at 1e-16, and its s
is then noise. _Rays treats such a face as leaving the direction exactly unchanged.

Adapted from branch `polarization` (6c0afac), which compared a coherency-matrix engine.
"""

import math
import sys
from pathlib import Path

import engine as E
import numpy as np
import pytest
import reference as ref

pytest.importorskip("optiland")

from optiland import optic  # noqa: E402
from optiland.rays import PolarizedRays, create_polarization  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent))
import polar_reference as pref  # noqa: E402

WL = 633.0
N_BK7 = ref.index("N-BK7", WL)
# Optiland 0.7.1 uses the catalog extinction coefficient in its complex
# Fresnel amplitudes. This comparison is for lossless interfaces. Evaluate
# the real index from Optiland's own glass data at the test wavelength.
LOSSLESS_BK7 = ref.material(N_BK7)
JONES = ["0.6", "0.48+0.64j"]  # elliptical, along the source's local x and y


class _Rays(PolarizedRays):
    @staticmethod
    def get_local_basis(k0, k1):
        same = np.linalg.norm(np.cross(np.asarray(k0), np.asarray(k1)), axis=1) < 1e-12
        return PolarizedRays.get_local_basis(k0, np.where(same[:, None], k0, k1))


def _to_optiland(v):
    return np.array([v[1], v[2], v[0]])


def _optiland(faces, image_z: float) -> optic.Optic:
    """A coaxial system of (z, radius, material after) faces with optiland's Fresnel coating, image at z."""
    o = ref.optic_with_stop(faces[0][0])
    for i, (z, r, mat) in enumerate(faces):
        nxt = faces[i + 1][0] if i + 1 < len(faces) else image_z
        o.surfaces.add(index=i + 2, thickness=nxt - z, radius=r, material=mat, coating="fresnel")
    o.surfaces.add(index=len(faces) + 2)
    ref.set_on_axis_field(o, WL)
    o.updater.set_polarization(create_polarization("H"))  # P does not depend on it
    return o


def _optiland_rays(faces, image_z, starts, dirs):
    """Per ray the 3x3 P (engine coordinates), the product of the faces' (n2 cos t) / (n1 cos i), and the final
    direction (engine coordinates)."""
    o = _optiland(faces, image_z)
    p0 = np.array([_to_optiland(s) for s in starts], float)
    d0 = np.array([_to_optiland(d) for d in dirs], float)
    n = len(starts)
    rays = _Rays(p0[:, 0], p0[:, 1], p0[:, 2], d0[:, 0], d0[:, 1], d0[:, 2], np.ones(n), np.full(n, WL / 1000))
    o.surfaces.trace(rays)
    P = np.asarray(rays.p)
    swap = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # engine = swap @ optiland
    P = swap @ P @ swap.T
    surfs = o.surfaces.surfaces
    tube = np.ones(n)
    n_before = 1.0
    for k, (_, r, mat) in enumerate(faces):
        s_in, s_out = surfs[k + 1], surfs[k + 2]
        d_in = np.stack([np.asarray(s_in.L, float), np.asarray(s_in.M, float), np.asarray(s_in.N, float)], 1).reshape(n, 3)
        d_out = np.stack([np.asarray(s_out.L, float), np.asarray(s_out.M, float), np.asarray(s_out.N, float)],
                         1).reshape(n, 3)
        x, y = np.asarray(s_out.x, float).ravel(), np.asarray(s_out.y, float).ravel()
        if math.isinf(r):
            normal = np.tile([0.0, 0.0, 1.0], (n, 1))
        else:
            normal = np.stack([-x / r, -y / r, np.sqrt(1 - (x * x + y * y) / (r * r))], 1)
        n_after = 1.0 if mat == "air" else N_BK7
        tube *= n_after * np.abs((d_out * normal).sum(1)) / (n_before * np.abs((d_in * normal).sum(1)))
        n_before = n_after
    last = surfs[-1]
    d_end = np.stack([np.asarray(last.L, float), np.asarray(last.M, float), np.asarray(last.N, float)], 1).reshape(n, 3)
    return P, tube, d_end @ swap.T


def _coherency(j) -> list[float]:
    j = np.asarray(j, dtype=complex)
    c = np.outer(j, j.conj()) / float(np.vdot(j, j).real)
    return [*c.real.ravel(), *c.imag.ravel()]


def _launch(d) -> np.ndarray:
    return pref.field([complex(JONES[0]), complex(JONES[1])], d)


def _expected(faces, det_x, starts, dirs):
    """Per ray: the detector-frame coherency and the power, from optiland."""
    P, tube, d_end = _optiland_rays(faces, det_x, starts, dirs)
    out = []
    normal = np.array([1., 0., 0.])
    for p, t, d, k in zip(P, tube, dirs, d_end):
        e = p @ _launch(d)
        # Independently transport Optiland's final field with Rodrigues' rotation formula.
        axis = np.cross(k, normal)
        sine = np.linalg.norm(axis)
        cosine = np.dot(k, normal)
        assert cosine > 0  # Both benches illuminate the detector from the front.
        if sine:
            axis /= sine
            e = cosine * e + sine * np.cross(axis, e) + (1 - cosine) * np.dot(axis, e) * axis
        out.append((_coherency(pref.jones_of(e, normal)), float(np.vdot(e, e).real) * t))
    return out


def _engine(element, det_x, starts, dirs):
    sources = [{**E.ray(f"r{i}", s, d, WL), "polarization": {"jones": JONES}} for i, (s, d) in enumerate(zip(starts, dirs))]
    scene, res, _ = E.run(sources, [element, E.detector(det_x, 400)], report=False)
    hits = res.detector_hits["det"]
    by_id = {int(r): i for i, r in enumerate(hits["ray"].tolist())}
    out = []
    for i in range(len(starts)):
        row = by_id[res.chief_ray_ids[f"r{i}"]]
        out.append((_coherency(hits["jones"][row]), float(hits["power"][row])))
    return out


def _compare(element, faces, det_x, starts, dirs, label, record):
    want = _expected(faces, det_x, starts, dirs)
    got = _engine(element, det_x, starts, dirs)
    record(f"{label}: transmitted power per ray", [g[1] for g in got], [w[1] for w in want], 1e-12, "optiland")
    record(f"{label}: coherency per ray (detector x, y)", [g[0] for g in got], [w[0] for w in want], 1e-12, "optiland")


def _skew(yaw, pitch):
    a, b = math.radians(yaw), math.radians(pitch)
    return [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]


WINDOW_ANGLES = [(0, 0), (20, 0), (0, 35), (30, 25), (-45, 30), (50, -35), (10, 58)]
WINDOW_FACES = [(17.0, np.inf, LOSSLESS_BK7), (23.0, np.inf, "air")]


def test_optiland_and_the_reference_agree_on_a_tilted_window(record):
    # The reference itself (tests/helpers/polar_reference.py, world field vectors) against optiland, before the engine has
    # any polarization: two oblique faces of a window, elliptical light, skew rays.
    dirs = [_skew(*a) for a in WINDOW_ANGLES]
    P, tube, d_end = _optiland_rays(WINDOW_FACES, 40, [(0, 0, 0)] * len(dirs), dirs)
    got_c, want_c, got_p, want_p = [], [], [], []
    for p, t, d in zip(P, tube, dirs):
        e, k = pref.refract_field(_launch(d), d, [1, 0, 0], 1.0, N_BK7)
        factor = 1.0
        ci = abs(np.dot(d, [1, 0, 0]))
        factor *= N_BK7 * abs(k[0]) / ci
        e, k2 = pref.refract_field(e, k, [1, 0, 0], N_BK7, 1.0)
        factor *= abs(k2[0]) / (N_BK7 * abs(k[0]))
        o = p @ _launch(d)
        got_c += _coherency(pref.jones_of(e, [1, 0, 0]))
        want_c += _coherency(pref.jones_of(o, [1, 0, 0]))
        got_p.append(float(np.vdot(e, e).real) * factor)
        want_p.append(float(np.vdot(o, o).real) * t)
    record("tilted N-BK7 window: transmitted power per ray (reference)", got_p, want_p, 1e-12, "optiland")
    record("tilted N-BK7 window: coherency per ray (reference)", got_c, want_c, 1e-12, "optiland")


def test_a_tilted_window_polarizes_as_optiland(record):
    # A window met at up to 60 degrees, in skew planes: two oblique faces, the state turned at each.
    dirs = [_skew(*a) for a in WINDOW_ANGLES]
    window = E.lens("W", 20, math.inf, math.inf, 6, "N-BK7", diameter=80)
    _compare(window, WINDOW_FACES, 40, [(0, 0, 0)] * len(dirs), dirs, "tilted N-BK7 window, elliptical input", record)


def test_a_lens_polarizes_as_optiland(record):
    # A biconvex lens met off axis and skew: every ray crosses both curved faces at its own plane of incidence.
    starts = [(0, 0, 0), (0, 5, 0), (0, 0, -6), (0, 4, 4), (0, -7, 3), (0, 8, -8)]
    dirs = [_skew(0, 0), _skew(5, 0), _skew(0, 8), _skew(-6, -4), _skew(10, 6), _skew(-3, 12)]
    lens = E.lens("L", 20, 40, -40, 8, "N-BK7", diameter=30)
    faces = [(16.0, 40.0, LOSSLESS_BK7), (24.0, -40.0, "air")]
    _compare(lens, faces, 60, starts, dirs, "biconvex N-BK7 lens, skew rays, elliptical input", record)
