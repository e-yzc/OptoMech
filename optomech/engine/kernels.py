"""Compiled CPU kernels of the tracer (Numba): the nearest hit of every ray, and what the surface it meets does to it.

These are the tracer's reference kernels (`trace.trace`, float64). The physics is written one ray at a time
(`_nearest_ray`, `_interact_ray` and the functions they call, listed in PHYSICS), as scalar code on the packed arrays
with no allocation; the prange loops `nearest` and `interact` below are the entry points. That form is what the
frozen GPU engines needed (the CUDA engine compiled this same source as device functions, the
Metal kernels mirrored it by hand), and it is kept so that they can come back.

The float type of the physics is the global F: every constant is written F(...) and every integer that enters float
arithmetic is converted with F, so the code stays in F throughout (Numba would otherwise widen a float32 to float64
wherever it meets a Python int or float). With F = float64 that changes no bit of the CPU results.

Each object first gets a bounding-sphere test: a ray whose segment up to the nearest hit found so far misses the
sphere can neither meet the object nor pass close enough to be reported as clipped by it. That is exact; it only saves
work. A scene of many objects also has a spatial index (packing.pack_index, _nearest_indexed): a hierarchy of boxes
that skips whole groups of objects the segment misses, with the same result bit for bit; a small scene tests every
object in turn (_nearest_ray).

Scenes are packed into these flat arrays by packing.py (`pack_geometry`, `index_table`; pure NumPy, re-exported here),
and several scenes are stacked into one batch by `stack`: every array gains a leading scene axis, padded to the
largest scene, and each ray carries the index of its scene. A batch is how the optimizer traces all its trial scenes in
one call. The column layout is the constants below; they stay in this file, with the physics that reads them, because
Numba freezes a global into the compiled code and caches each kernel against its own source file only: a constant or
a compiled callee in another file could change without the cached kernels noticing.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .. import _jit as nb

KIND = {"refract": 0, "mirror": 1, "split": 2, "detector": 3, "monitor": 4, "ideal": 5, "absorber": 6, "edge": 7,
        "filter": 8, "phase": 9, "phase_mirror": 10, "polarizer": 11, "waveplate": 12, "faraday": 13, "pbs": 14}
(_REFRACT, _MIRROR, _SPLIT, _DETECTOR, _MONITOR, _IDEAL, _ABSORBER, _EDGE, _FILTER, _PHASE, _PHASE_R, _POLARIZER,
 _WAVEPLATE, _FARADAY, _PBS) = range(15)
SHAPE = {None: -1, "rectangle": 0, "ellipse": 1, "circle": 2, "annulus": 3, "polygon": 4}

# Surface float columns: origin (3), R row-major (9, R[i, j] at R0 + 3 i + j, columns are the local axes), ...
# WY weighs the local y terms of the surface: 1 for a surface of revolution, 0 for a cylinder curved along local x
# only (its sag depends on x alone). With 1 every product it enters is exact, so it changes no bit of the others.
# A phase surface (kinds phase, phase_mirror: a grating, a phase plate): the order of its traced order j at PH_M + j
# (j < I_NORD <= NORD_MAX), the design wavelength in mm of a phase given as an optical path (PH_WL0; 0: a phase in
# radians, which acts at each ray's own wavelength) and the charge of a vortex term (PH_VORTEX); the slope of a
# radial (axicon) term c r in rad / mm at PH_AXICON (c < 0: towards the axis). A blazed grating
# (I_BLAZE 1): the tangent of its facet angle (BL_TAN, signed: positive favours the positive orders; the facet depth is
# that times the local period) and its peak efficiency for light polarized along the grooves (BL_S) and across them
# (BL_P). An acousto-optic cell (I_BLAZE BRAGG, _bragg) uses the same three columns: its interaction length in mm
# (BR_L), its first-order efficiency at the Bragg angle (BR_ETA) and its crystal's index (BR_N).
O, R0, C, K1, APRAD, STOPRAD, EDGE0, EDGE1, REFL, TRANS, FOCAL, AP0, AP1, BR2, WY = (
    0, 3, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
NORD_MAX = 8
PH_M = 25
PH_WL0, PH_VORTEX, BL_TAN, BL_S, BL_P = 33, 34, 35, 36, 37
BR_L, BR_ETA, BR_N = BL_TAN, BL_S, BL_P
# A mirror's, split's or filter's reflectance (j = 0) and transmittance (j = 1) where it is a spectrum that moves with
# the angle of incidence (scene.Spectrum with an n_eff; pack_spectra): 1 / n_eff^2 at SPEC + 2 j and
# sqrt(1 - sin^2(design angle) / n_eff^2) at SPEC + 2 j + 1.
SPEC = 38
# Polarization elements (scene.POLARIZING_KINDS): POL_C, POL_S the cosine and sine of a polarizer's transmission axis
# or a waveplate's fast axis in local x, y (from x toward y), or of a Faraday rotator's turn, or of a plain split's
# reflection phase (its r against its t: 0, 1 for the lossless i); POL_X a polarizer's
# Tmin / Tmax (1 / extinction ratio, 0 for an ideal one) or a waveplate's retardance as an optical path in mm
# ((order + retardance) x design wavelength); PBS_TS, PBS_TP, PBS_RS, PBS_RP a polarizing beamsplitter's power
# fractions (scene.pbs_shares).
POL_C, POL_S, POL_X, PBS_TS, PBS_TP, PBS_RS, PBS_RP = 42, 43, 44, 45, 46, 47, 48
PH_AXICON = 49
# A coating that treats s and p light apart (I_SP 1; scene.Surface.sp_coated): its p light's spectra that move with
# the angle of incidence as SPEC holds the s light's (j = 2 reflectance, 3 transmittance; _spectral), and the cosine
# and sine of the phase of its reflected p amplitude against its reflected s one (SP_C, SP_S).
SPEC_P, SP_C, SP_S = 50, 54, 55
# A graded-transmission filter (an apodizer; I_PROF > 0, _profile): its profile's 1/e^2 radius (unused by a table)
# at PR_W and its second number at PR_B (a super-Gaussian's order, an inverse Gaussian's floor).
PR_W, PR_B = 56, 57
# A toroidal face (I_TOR 1; scene.Surface.curvature_y, _toroid_terms): the curvature of its sweep, 1 / the radius of
# the circle its local x-z profile (C, K1 and the asphere terms) is swept about an axis parallel to local x on.
CY = 58
# The tilted back of a plate intersects its cylindrical barrel in an ellipse. AP_COS projects
# local x onto the round aperture. EDGE_X,Y are the axial rim slopes in the front frame.
AP_COS, EDGE_X, EDGE_Y = 59, 60, 61
STOP_X, STOP_Y = 62, 63  # physical half lengths of a rectangular mirror, independently of its coating aperture
NF = 64
# Surface int columns. A phase surface's polynomial phase is in the asphere array (it has no asphere terms of its
# own): I_NPHASE is its degree + 1 (0: none), its coefficients in the order of _phase. I_NORD: its traced orders.
# I_NSPEC + j: the samples of that spectrum (pack_spectra; 0: the fraction is the index table's, the same at every
# angle). I_BLAZE: 1 for a blazed grating (its efficiencies from the facet, _blaze), BRAGG for an acousto-optic cell
# (_bragg), else 0.
I_KIND, I_SHAPE, I_NASPH, I_NPOLY, I_NPHASE, I_NORD, I_NSPEC, I_BLAZE = 0, 1, 2, 3, 4, 5, 6, 8
BRAGG = 2
# I_NSPEC_P + j: those of the p light's spectra (j = 0, 1) of a coating that treats s and p apart (I_SP 1; else 0).
# I_SP >= 2 counts angular intervals of a two-sided complex film in the eight spectral rows.
I_NSPEC_P, I_SP = 9, 11
# I_PROF: a filter's transmission profile (PROFILE; 0 none), I_NPROF the samples of a table one, whose radii (mm) are
# in the asphere array at 0 .. n - 1 and its transmission at n .. 2 n - 1 (a filter has no asphere or phase terms).
I_PROF, I_NPROF = 12, 13
PROFILE = {"gaussian": 1, "super_gaussian": 2, "inverse_gaussian": 3, "table": 4}
# I_TOR: 1 for a toroidal face (CY; its sag is _toroid_terms', solved by Newton's method as an asphere's), else 0.
I_TOR = 14
I_SPEC_OFFSET = 15  # first column of this coating in the scene's eight spectral rows
NI = 16
# Body float columns: centre (3), the local axes in world coordinates (9, component j of axis i at B_AX + 3 i + j),
# half sizes (3), round, bore radius, bore offset along local z from the centre, bore end (nan: open), bounding radius
# squared, coincident front optical surface index + 1 (0: none). If a scene has convex blockers, rows also have a
# plane count at NB (0 for ordinary bodies), then that many (unit world normal, offset from body centre) rows of four.
B_C, B_AX, B_H, B_ROUND, B_BORE, B_BOREZ, B_BOREEND, B_BR2, B_FRONT = 0, 3, 12, 15, 16, 17, 18, 19, 20
NB = 21
# The spatial index of a scene (packing.pack_index; _nearest_indexed): a bounding volume hierarchy whose nodes are
# boxes along the world axes, in depth-first order. Node floats: the box's low corner (X_LO, 3) and high corner (X_HI,
# 3). Node ints: X_FIRST and X_COUNT, the node's run in the object list (X_COUNT 0: an inner node, whose first child is
# the next node), and X_SKIP, the node after its subtree. An object in the list is a surface below the scene's own
# surface count n, else body (object - n).
X_LO, X_HI, NX = 0, 3, 6
X_FIRST, X_COUNT, X_SKIP, NXI = 0, 1, 2, 3

# Ray status after `interact`.
# GHOST: a refracted ray whose Fresnel reflection goes on as a child (a ghost ray, see _interact_ray).
# EVANESCENT: a ray none of whose diffraction orders at a phase surface propagates: it stops there. DIFFRACTED: a ray
# that goes on in a phase surface's first propagating order while more of its orders propagate (children, made by
# `orders`).
(CONTINUES, ESCAPED, BLOCKED, RING, EDGE_STOP, DETECTED, FROM_BEHIND, MONITORED, ABSORBED, SPLIT, GHOST, EVANESCENT,
 DIFFRACTED) = range(13)

# The float type of the physics functions, and its constants (the frozen CUDA engine rebound these per engine).
F = np.float64
_INF = F(np.inf)
_PI = F(math.pi)
_TWO_PI = F(2 * math.pi)
# Newton's tolerance on an asphere, relative to the sag (float32 engines use 1e-4).
NEWTON_TOL = F(1e-9)


# Columns of the index table: the index before and after the surface, and the reflectance of its coating (BARE where
# the surface is bare glass at that wavelength: the Fresnel equations decide); then the power fractions a mirror,
# split or filter surface reflects (NT_REFL) and transmits (NT_TRANS) at that wavelength; for a phase surface the
# same two columns hold the efficiency of its first traced order (NT_EFF1) and of its second (NT_EFF2), and NT_EFFX on
# those of its third and later (eff_column; unused on a blazed grating, whose facet sets them). NT_WL: the vacuum
# wavelength itself, in mm, on every surface (what a phase surface turns a phase into a path with). NT_FACET: the index
# of a blazed transmission grating's teeth (its blaze material). NT_REFL_P, NT_TRANS_P: the fractions of p light of
# a coating that treats s and p apart (I_SP 1), whose NT_REFL and NT_TRANS are then those of s light.
NTAB_COLS, BARE = 6 + NORD_MAX - 2 + 2, -1.0
NT_REFL, NT_TRANS, NT_WL = 3, 4, 5
NT_FILM = 6  # offset of this wavelength in a splitter plate stack (overlaps phase orders)
NT_REFL_P, NT_TRANS_P = 6 + NORD_MAX - 2, 7 + NORD_MAX - 2
NT_EFF1, NT_EFF2, NT_EFFX, NT_FACET = NT_REFL, NT_TRANS, 6, 0


# ---------------------------------------------------------------------------------------------- geometry
#
# Every function from here to the CPU entry points is per ray, in the float type F, and compiles for the CPU (here)
# and, for the frozen CUDA engine, as a device function: scalar code only, no allocation, no numpy calls.


@nb.njit(cache=True, inline="always")
def _max(a, b):
    """max(a, b) as Python and Numba's CPU target take it (b where b > a, else a), whatever the target's own max."""
    return b if b > a else a


@nb.njit(cache=True, inline="always")
def _min(a, b):
    """min(a, b): b where b < a, else a."""
    return b if b < a else a


@nb.njit(cache=True, inline="always")
def _local(k, x, y, z, sf):
    """`local = v @ R` for a direction v (_local_point without the origin)."""
    return (x * sf[k, R0] + y * sf[k, R0 + 3] + z * sf[k, R0 + 6],
            x * sf[k, R0 + 1] + y * sf[k, R0 + 4] + z * sf[k, R0 + 7],
            x * sf[k, R0 + 2] + y * sf[k, R0 + 5] + z * sf[k, R0 + 8])


@nb.njit(cache=True, inline="always")
def _local_point(k, x, y, z, sf):
    return _local(k, x - sf[k, O], y - sf[k, O + 1], z - sf[k, O + 2], sf)


@nb.njit(cache=True, inline="always")
def _world(k, x, y, z, sf):
    """`world = v @ R.T`."""
    return (x * sf[k, R0] + y * sf[k, R0 + 1] + z * sf[k, R0 + 2],
            x * sf[k, R0 + 3] + y * sf[k, R0 + 4] + z * sf[k, R0 + 5],
            x * sf[k, R0 + 6] + y * sf[k, R0 + 7] + z * sf[k, R0 + 8])


@nb.njit(cache=True, inline="always")
def _touches(cx, cy, cz, r2, px, py, pz, dx, dy, dz, tmax):
    """Whether the ray segment from t = 0 to tmax (direction of unit length) comes within the sphere."""
    vx, vy, vz = cx - px, cy - py, cz - pz
    t = vx * dx + vy * dy + vz * dz
    if t < F(0):
        t = F(0)
    elif t > tmax:
        t = tmax
    ex, ey, ez = vx - t * dx, vy - t * dy, vz - t * dz
    return ex * ex + ey * ey + ez * ez <= r2


@nb.njit(cache=True)
def _inside(k, x, y, scale, sf, si, sp):
    """Whether a local point lies in the opening grown by `scale` (an annulus' hole stays its size)."""
    shape = si[k, I_SHAPE]
    if shape == 0:
        return abs(x) <= scale * sf[k, AP0] and abs(y) <= scale * sf[k, AP1]
    if shape == 1:
        return (x / (scale * sf[k, AP0])) ** 2 + (y / (scale * sf[k, AP1])) ** 2 <= F(1)
    if shape == 2 or shape == 3:
        r2 = x * x + y * y
        out = r2 <= (scale * sf[k, AP1]) ** 2
        if shape == 3:
            return out and r2 >= sf[k, AP0] ** 2
        return out
    x, y = x / scale, y / scale
    inside = False
    m = si[k, I_NPOLY]
    for e in range(m):
        x1, y1 = sp[k, e, 0], sp[k, e, 1]
        x2, y2 = sp[k, (e + 1) % m, 0], sp[k, (e + 1) % m, 1]
        if y1 == y2:
            continue
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


@nb.njit(cache=True)
def _asphere_terms(k, u, sf, si, sa):
    """Sag and d(sag)/d(r^2) at u = r^2 (u = x^2 + WY y^2: on a cylinder, x^2)."""
    c, k1 = sf[k, C], sf[k, K1]
    root = math.sqrt(_max(F(1) - k1 * c * c * u, F(1e-12)))
    z = c * u / (F(1) + root)
    dz = c / (F(2) * root)
    p = u  # u^(i + 1)
    for i in range(si[k, I_NASPH]):
        a = sa[k, i]
        dz = dz + F(i + 2) * a * p
        p = p * u
        z = z + a * p
    return z, dz


@nb.njit(cache=True)
def _toroid_terms(k, x, y, sf, si, sa):
    """A toroidal face's sag at local (x, y), its slopes dz/dx and dz/dy, and whether (x, y) lies on the sheet that is
    hit. Its profile zx(x) in local x-z (the conic and asphere terms of C, K1) is swept about the axis parallel to
    local x through z = 1 / CY: at x the face is the circle of signed radius 1 / CY - zx(x) in y-z, so
    z = zx + kap y^2 / (1 + s), kap = CY / (1 - CY zx), s = sqrt(1 - kap^2 y^2), and dz/dx = zx' / s, dz/dy = kap y / s.
    CY = 0 is the cylinder of the profile; CY = C on a sphere's profile is that sphere."""
    c, k1, cy = sf[k, C], sf[k, K1], sf[k, CY]
    u = x * x
    zx, du = _asphere_terms(k, u, sf, si, sa)
    den = F(1) - cy * zx
    ok = F(1) - k1 * c * c * u > F(0) and den > F(0)
    kap = cy / (den if den > F(0) else F(1))
    q = F(1) - kap * kap * y * y
    ok = ok and q > F(0)
    s = math.sqrt(_max(q, F(1e-12)))
    return zx + kap * y * y / (F(1) + s), F(2) * x * du / s, kap * y / s, ok


@nb.njit(cache=True)
def _toroid_root(k, px, py, pz, dx, dy, dz, eps, sf, si, sa):
    """The first hit ahead of a ray on a toroidal face (_toroid_terms), as _asphere_root finds an asphere's: Newton's
    method from the nearer root of the quadric c x^2 + CY y^2 + c K1 z^2 - 2 z = 0 that osculates the face at its
    vertex (exact for a sphere's profile swept at its own radius), checked to be the first crossing (_asphere_first),
    and a bracketed search where that does not converge."""
    ta, tb = _asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa)
    if not tb > ta:
        return _INF
    c, k1, cy = sf[k, C], sf[k, K1], sf[k, CY]
    A = c * dx * dx + cy * dy * dy + c * k1 * dz * dz
    B = F(2) * (c * px * dx + cy * py * dy + c * k1 * pz * dz) - F(2) * dz
    Cc = c * px * px + cy * py * py + c * k1 * pz * pz - F(2) * pz
    disc = B * B - F(4) * A * Cc
    t = _INF
    if disc >= F(0):
        sq = math.sqrt(disc)
        q = F(-0.5) * (B + (sq if B >= F(0) else -sq))
        for j in range(2):
            r = (q / A if abs(A) > F(0) else _INF) if j == 0 else (Cc / q if abs(q) > F(0) else _INF)
            if math.isfinite(r) and r > eps and c * k1 * (pz + r * dz) <= F(1 + 1e-6):  # the profile's near half
                t = _min(t, r)
    if not math.isfinite(t):
        t = -pz / dz if abs(dz) > F(1e-12) else F(0)
    for _ in range(12):
        z, gx, gy, _ok = _toroid_terms(k, px + t * dx, py + t * dy, sf, si, sa)
        f = pz + t * dz - z
        df = dz - gx * dx - gy * dy
        t = t - f / (df if abs(df) > F(1e-12) else F(1))
    for attempt in range(2):
        if attempt == 1:
            t = _asphere_bracket(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa)
        z, _gx, _gy, ok = _toroid_terms(k, px + t * dx, py + t * dy, sf, si, sa)
        hz = pz + t * dz
        converged = abs(hz - z) <= NEWTON_TOL * (F(1) + abs(z)) and ok
        # As for an asphere, a root at the departure point still needs the forward search.
        if converged and math.isfinite(t) and t > eps:
            if attempt == 0:
                t = _asphere_first(k, px, py, pz, dx, dy, dz, ta, tb, t, sf, si, sa)
            return t
    return _INF


# Where Newton's method does not converge on an asphere, or its root may not be the first crossing, the root is
# bracketed instead: the ray's path through the surface's bounding sphere is sampled at this many intervals for the
# first sign change, which is then bisected (_asphere_bracket; a piece that may hide a pair of crossings is sampled
# this many times finer).
ASPHERE_SAMPLES = 64
ASPHERE_BISECTIONS = 60


@nb.njit(cache=True)
def _asphere_f(k, px, py, pz, dx, dy, dz, t, sf, si, sa):
    """z(t) - sag(r(t)) along a ray, and whether r(t) lies where the base conic is defined."""
    hx, hy, hz = px + t * dx, py + t * dy, pz + t * dz
    if si[k, I_TOR] == 1:
        zt, _gx, _gy, ok = _toroid_terms(k, hx, hy, sf, si, sa)
        return hz - zt, ok
    u = hx * hx + sf[k, WY] * hy * hy
    z, _ = _asphere_terms(k, u, sf, si, sa)
    return hz - z, F(1) - sf[k, K1] * sf[k, C] * sf[k, C] * u > F(0)


@nb.njit(cache=True)
def _sag_reach(k, r2, sf, si, sa):
    """_sag_bound at distance sqrt(r2) from the axis: an upper bound on |sag| of the hittable surface within it."""
    c, k1 = sf[k, C], sf[k, K1]
    if c == F(0):
        z = F(0)
    elif F(1) - k1 * c * c * r2 > F(0):
        z = abs(c) * r2 / (F(1) + math.sqrt(F(1) - k1 * c * c * r2))
    else:
        z = F(1 + 1e-6) / (abs(c) * k1)
    p = r2 * r2
    for i in range(si[k, I_NASPH]):
        z += abs(sa[k, i]) * p
        p *= r2
    if si[k, I_TOR] == 1 and r2 > F(0):
        # A toroid adds its sweep's circle at y (_toroid_terms): |kap| y^2 / (1 + s), at most the profile's bound
        # makes |kap| and never more than r (a circle's near half within r of its axis).
        cy = abs(sf[k, CY])
        kap = cy / (F(1) - cy * z) if cy * z < F(1) else _INF
        kap = _min(kap, F(1) / math.sqrt(r2))
        z += kap * r2 / (F(1) + math.sqrt(_max(F(1) - kap * kap * r2, F(0))))
    return z * F(1 + 1e-6) + F(1e-6)


@nb.njit(cache=True)
def _asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa):
    """The stretch (ta, tb) of the ray beyond eps where it can meet the asphere, or (inf, -inf).

    A hit or near miss lies within both the bounding sphere and twice the aperture radius. An extrapolated
    high-order sag can inflate the sphere so much that the bracket steps over the entire optic. On the chord
    there |sag| <= _sag_reach(r) for the largest r on that stretch (r^2 is convex in t, so it is largest at an
    end). Where z stays above that bound, or below minus it, along the whole stretch, the ray cannot meet the
    surface: neither Newton's method nor the bracket is run for it. Exact: it only saves work. (On a cylinder the
    sag is taken at x^2 <= r^2, so the bound holds there too.)"""
    b = px * dx + py * dy + pz * dz
    cc = px * px + py * py + pz * pz - sf[k, BR2]
    disc = b * b - cc
    if disc <= F(0):
        return _INF, -_INF
    sq = math.sqrt(disc)
    ta, tb = _max(-b - sq, eps), -b + sq
    ta, tb = _aperture_chord(k, px, py, dx, dy, ta, tb, sf, si, F(2))
    if not tb > ta:
        return _INF, -_INF
    za, zb = pz + ta * dz, pz + tb * dz
    ra2 = (px + ta * dx) ** 2 + (py + ta * dy) ** 2
    rb2 = (px + tb * dx) ** 2 + (py + tb * dy) ** 2
    bound = _sag_reach(k, _max(ra2, rb2), sf, si, sa)
    margin = F(10) * eps * (F(1) + bound)
    if _min(za, zb) > bound + margin or _max(za, zb) < -bound - margin:
        return _INF, -_INF
    return ta, tb


@nb.njit(cache=True)
def _profile_range(k, ulo, uhi, sf, si, sa):
    """Bounds (zlo, zhi, glo, ghi, ok) on the sag and on d(sag)/du of _asphere_terms for u in [ulo, uhi], 0 <= ulo.
    Each of its terms (the conic's c u / (1 + root), its slope c / (2 root), a_i u^(i + 2), (i + 2) a_i u^(i + 1)) is
    monotone in u >= 0, so each takes its extremes at the ends and their sums bound the whole; ok is False where the
    base conic is not defined (or clamped) somewhere on it."""
    c, k1 = sf[k, C], sf[k, K1]
    kc = k1 * c * c
    qa, qb = F(1) - kc * ulo, F(1) - kc * uhi
    if not _min(qa, qb) > F(1e-12):
        return F(0), F(0), F(0), F(0), False
    ra, rb = math.sqrt(qa), math.sqrt(qb)
    za, zb = c * ulo / (F(1) + ra), c * uhi / (F(1) + rb)
    ga, gb = c / (F(2) * ra), c / (F(2) * rb)
    zlo, zhi, glo, ghi = _min(za, zb), _max(za, zb), _min(ga, gb), _max(ga, gb)
    pa, pb = ulo, uhi
    for i in range(si[k, I_NASPH]):
        a = sa[k, i]
        ga, gb = F(i + 2) * a * pa, F(i + 2) * a * pb
        glo, ghi = glo + _min(ga, gb), ghi + _max(ga, gb)
        pa, pb = pa * ulo, pb * uhi
        za, zb = a * pa, a * pb
        zlo, zhi = zlo + _min(za, zb), zhi + _max(za, zb)
    return zlo, zhi, glo, ghi, True


@nb.njit(cache=True)
def _asphere_slope(k, px, py, pz, dx, dy, dz, t0, t1, sf, si, sa):
    """Bounds (lo, hi) on d/dt of _asphere_f's z(t) - sag(r(t)) for t in [t0, t1], by interval arithmetic: where they
    share a sign the residual is strictly monotone there, so it crosses zero at most once. (-inf, inf) where the sag is
    not defined on all of it. An asphere's slope is dz - sag'(u) du/dt with u = x^2 + WY y^2 (convex in t, du/dt
    linear); a toroid's dz - gx dx - gy dy, bounded through _toroid_terms' formulas at the extremes of |x|, |y|."""
    x0, y0 = px + t0 * dx, py + t0 * dy
    x1, y1 = px + t1 * dx, py + t1 * dy
    if si[k, I_TOR] == 1:
        xm, ym = _max(abs(x0), abs(x1)), _max(abs(y0), abs(y1))
        xl = _min(abs(x0), abs(x1)) if x0 * x1 > F(0) else F(0)
        zlo, zhi, glo, ghi, ok = _profile_range(k, xl * xl, xm * xm, sf, si, sa)
        cy = sf[k, CY]
        den = F(1) - _max(cy * zlo, cy * zhi)
        if not ok or not den > F(0):
            return -_INF, _INF
        kap = abs(cy) / den
        q = F(1) - kap * kap * ym * ym
        if not q > F(1e-12):
            return -_INF, _INF
        g = (F(2) * xm * _max(abs(glo), abs(ghi)) * abs(dx) + kap * ym * abs(dy)) / math.sqrt(q)
        lo, hi = dz - g, dz + g
    else:
        w = sf[k, WY]
        u0, u1 = x0 * x0 + w * y0 * y0, x1 * x1 + w * y1 * y1
        v0, v1 = F(2) * (x0 * dx + w * y0 * dy), F(2) * (x1 * dx + w * y1 * dy)
        ulo = _min(u0, u1)
        if v0 * v1 < F(0):  # u is least between the ends
            ts = -(px * dx + w * py * dy) / (dx * dx + w * dy * dy)
            xs, ys = px + ts * dx, py + ts * dy
            ulo = _min(ulo, xs * xs + w * ys * ys)
        _zlo, _zhi, glo, ghi, ok = _profile_range(k, _max(ulo, F(0)), _max(u0, u1), sf, si, sa)
        if not ok:
            return -_INF, _INF
        vlo, vhi = _min(v0, v1), _max(v0, v1)
        if vlo == F(0) and vhi == F(0):
            plo, phi = F(0), F(0)
        else:
            p1, p2, p3, p4 = glo * vlo, glo * vhi, ghi * vlo, ghi * vhi
            plo, phi = _min(_min(p1, p2), _min(p3, p4)), _max(_max(p1, p2), _max(p3, p4))
        lo, hi = dz - phi, dz - plo
    if not lo <= hi:  # nan
        return -_INF, _INF
    return lo, hi


@nb.njit(cache=True)
def _asphere_bisect(k, px, py, pz, dx, dy, dz, lo, hi, flo, sf, si, sa):
    """The root of z(t) - sag(r(t)) in [lo, hi], whose ends' residuals differ in sign (flo at lo), by bisection."""
    for _ in range(ASPHERE_BISECTIONS):
        mid = F(0.5) * (lo + hi)
        fm, _ = _asphere_f(k, px, py, pz, dx, dy, dz, mid, sf, si, sa)
        if (fm <= F(0)) == (flo <= F(0)):
            lo, flo = mid, fm
        else:
            hi = mid
    return F(0.5) * (lo + hi)


@nb.njit(cache=True)
def _asphere_fine(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa):
    """The first sampled sign change of z(t) - sag(r(t)) on (ta, tb) in ASPHERE_SAMPLES steps, bisected; inf if none."""
    h = (tb - ta) / F(ASPHERE_SAMPLES)
    f0, v0 = _asphere_f(k, px, py, pz, dx, dy, dz, ta, sf, si, sa)
    for i in range(1, ASPHERE_SAMPLES + 1):
        t1 = ta + F(i) * h
        f1, v1 = _asphere_f(k, px, py, pz, dx, dy, dz, t1, sf, si, sa)
        if v0 and v1 and f0 * f1 <= F(0):
            return _asphere_bisect(k, px, py, pz, dx, dy, dz, t1 - h, t1, f0, sf, si, sa)
        f0, v0 = f1, v1
    return _INF


@nb.njit(cache=True)
def _asphere_bracket(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa):
    """The first root of z(t) - sag(r(t)) on the stretch (ta, tb) of the ray's path through the surface's bounding
    sphere (from _asphere_span); inf where there is none.

    The stretch is cut into ASPHERE_SAMPLES pieces, taken in order. On a piece where _asphere_slope proves the residual
    monotone, a sign change of its ends is its only root (bisected) and no sign change means none. Otherwise the piece
    may hold a pair of crossings (a ray that enters and leaves a bump of the sag) or more: unless the residual's
    bound on |slope| shows it cannot reach zero between its ends, the piece is sampled ASPHERE_SAMPLES times finer
    for its first sign change (_asphere_fine). Assumption: two crossings closer than (tb - ta) / ASPHERE_SAMPLES^2
    on a piece that is not provably monotone (a ray tangent to the surface within that) may be missed. The bound over
    the whole stretch is taken first: monotone there, the ends' signs decide, and pieces are bounded on their own only
    where the whole stretch's bound cannot clear them."""
    # Clip to the base conic's real domain before sampling. A large polynomial can make the bounding sphere
    # so large that every sample after the first is beyond the equator, hiding even a single crossing.
    kc = sf[k, K1] * sf[k, C] * sf[k, C]
    if kc > F(0):
        w = F(0) if si[k, I_TOR] == 1 else sf[k, WY]
        # Stay just inside the open domain, at the same floor used by _asphere_terms for the square root.
        ca, cb = _disc_span(px, w * py, dx, w * dy, math.sqrt(F(1 - 1e-12) / kc))
        ta, tb = _max(ta, ca), _min(tb, cb)
        if not tb > ta:
            return _INF
    glo, ghi = _asphere_slope(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa)
    if glo == F(0) and ghi == F(0):  # constant residual: a ray lying along a cylinder never crosses it
        return _INF
    whole = glo > F(0) or ghi < F(0)
    f0, v0 = _asphere_f(k, px, py, pz, dx, dy, dz, ta, sf, si, sa)
    if whole:
        fb, vb = _asphere_f(k, px, py, pz, dx, dy, dz, tb, sf, si, sa)
        if v0 and vb and f0 * fb > F(0):
            return _INF
    lg = _max(abs(glo), abs(ghi))
    h = (tb - ta) / F(ASPHERE_SAMPLES)
    for i in range(1, ASPHERE_SAMPLES + 1):
        t1 = ta + F(i) * h
        f1, v1 = _asphere_f(k, px, py, pz, dx, dy, dz, t1, sf, si, sa)
        if v0 and v1 and not whole:
            t0 = t1 - h
            if f0 * f1 <= F(0) or not abs(f0) + abs(f1) > lg * h:
                lo, hi = _asphere_slope(k, px, py, pz, dx, dy, dz, t0, t1, sf, si, sa)
                if not (lo > F(0) or hi < F(0)) and not abs(f0) + abs(f1) > _max(abs(lo), abs(hi)) * h:
                    # The piece may hold a pair of crossings (or more): its first sign change, sampled finer.
                    t = _asphere_fine(k, px, py, pz, dx, dy, dz, t0, t1, sf, si, sa)
                    if math.isfinite(t):
                        return t
        if v0 and v1 and f0 * f1 <= F(0):
            return _asphere_bisect(k, px, py, pz, dx, dy, dz, t1 - h, t1, f0, sf, si, sa)
        f0, v0 = f1, v1
    return _INF


@nb.njit(cache=True)
def _asphere_on(k, px, py, pz, dx, dy, dz, t, sf, si, sa):
    """Whether the ray at t lies on the surface to Newton's tolerance, where its sag is defined."""
    f, ok = _asphere_f(k, px, py, pz, dx, dy, dz, t, sf, si, sa)
    return ok and math.isfinite(t) and abs(f) <= NEWTON_TOL * (F(1) + abs(pz + t * dz - f))


@nb.njit(cache=True)
def _aperture_chord(k, px, py, dx, dy, t0, t1, sf, si, scale):
    """The part (t0, t1) of a stretch of the ray within the cylinder about the local z axis that holds the opening
    (its aperture or stop radius; a tilted back's ellipse reaches APRAD / AP_COS), or an empty one (t1 <= t0)."""
    ra = _max(sf[k, APRAD], sf[k, STOPRAD]) * F(1 + 1e-9) * scale
    if si[k, I_SHAPE] < 0 and sf[k, AP_COS] > F(0):
        ra = ra / sf[k, AP_COS]
    a = dx * dx + dy * dy
    b = px * dx + py * dy
    cc = px * px + py * py - ra * ra
    if a > F(0):
        disc = b * b - a * cc
        if not disc > F(0):
            return t0, t0
        sq = math.sqrt(disc)
        return _max(t0, (-b - sq) / a), _min(t1, (-b + sq) / a)
    if cc > F(0):
        return t0, t0
    return t0, t1


@nb.njit(cache=True)
def _asphere_first(k, px, py, pz, dx, dy, dz, ta, tb, t, sf, si, sa):
    """Newton's root t ahead of the ray, unless the ray crosses the surface earlier within the opening's cylinder
    (_aperture_chord) on the span (ta, tb): then that first crossing. A crossing outside that cylinder is never a hit
    (and _surface looks past one, _asphere_after). Newton's root is taken at once where _asphere_slope proves the
    residual monotone on the chord up to t (it is then the only crossing there): an ordinary ray through a lens.
    Otherwise _asphere_bracket looks for a crossing before it (one within 1e-6 of the stretch before t is t itself)."""
    te = _min(t, tb)
    ca, cb = _aperture_chord(k, px, py, dx, dy, ta, te, sf, si, F(1))
    if not cb > ca:
        return t
    lo, hi = _asphere_slope(k, px, py, pz, dx, dy, dz, ca, cb, sf, si, sa)
    if lo > F(0) or hi < F(0):
        if cb >= t:
            return t
        fa, va = _asphere_f(k, px, py, pz, dx, dy, dz, ca, sf, si, sa)
        fb, vb = _asphere_f(k, px, py, pz, dx, dy, dz, cb, sf, si, sa)
        if va and vb and fa * fb > F(0):  # monotone and of one sign: no crossing on the chord
            return t
    e = _asphere_bracket(k, px, py, pz, dx, dy, dz, ca, cb, sf, si, sa)
    if e < t - F(1e-6) * (te - ta) and _asphere_on(k, px, py, pz, dx, dy, dz, e, sf, si, sa):
        return e
    return t


@nb.njit(cache=True)
def _asphere_after(k, px, py, pz, dx, dy, dz, t, eps, sf, si, sa):
    """The next crossing after the root t (which lies outside the opening) on the ray's span through the bounding
    sphere, or inf: a ray that meets the sag's continuation outside the opening first and the surface itself later.
    Only the ray's chord through the cylinder of the aperture radius about the local z axis is searched (the opening
    lies within it); _asphere_bracket settles one where the residual is provably monotone there from its ends."""
    ca, cb = _aperture_chord(k, px, py, dx, dy, t, _INF, sf, si, F(1))
    if not cb > ca:  # the ray leaves the opening's cylinder for good before t
        return _INF
    ta, tb = _asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa)
    if not tb > ta:
        return _INF
    # Advance past the rejected root on the scale of the remaining aperture chord, not the bounding sphere.
    t0, tb = _max(ta, ca), _min(tb, cb)
    t0 = _max(t0, t + F(1e-6) * (tb - t0))
    if not tb > t0:
        return _INF
    e = _asphere_bracket(k, px, py, pz, dx, dy, dz, t0, tb, sf, si, sa)
    if e > t and _asphere_on(k, px, py, pz, dx, dy, dz, e, sf, si, sa):
        return e
    return _INF


@nb.njit(cache=True)
def _asphere_root(k, px, py, pz, dx, dy, dz, r1, r2, eps, sf, si, sa):
    """Newton's method on z(t) - sag(r(t)) from the base conic's hit or the vertex plane,
    and a bracketed search where that does not converge. Newton's root ahead of the ray is checked to be the first
    crossing on the span (_asphere_first): a sag that is not monotone can be crossed more than once, and Newton may
    settle on a later crossing. Rays that cannot meet the surface (_asphere_span) are not solved."""
    ta, tb = _asphere_span(k, px, py, pz, dx, dy, dz, eps, sf, si, sa)
    if not tb > ta:
        return _INF
    c, k1, w = sf[k, C], sf[k, K1], sf[k, WY]
    t = _INF
    for j in range(2):
        r = r1 if j == 0 else r2
        ok = math.isfinite(r) and r > eps
        hz = pz + (r if ok else F(0)) * dz
        if ok and c * k1 * hz <= F(1 + 1e-6):
            t = _min(t, r)
    if not math.isfinite(t):
        t = -pz / dz if abs(dz) > F(1e-12) else _INF
    if not math.isfinite(t):
        t = F(0)
    for _ in range(12):
        hx, hy, hz = px + t * dx, py + t * dy, pz + t * dz
        z, slope = _asphere_terms(k, hx * hx + w * hy * hy, sf, si, sa)
        f = hz - z
        df = dz - slope * F(2) * (hx * dx + w * hy * dy)
        t = t - f / (df if abs(df) > F(1e-12) else F(1))
    for attempt in range(2):
        if attempt == 1:
            # Newton can also converge at the departure point or behind it. Search the forward span from eps:
            # the departing ray can meet the same face again.
            t = _asphere_bracket(k, px, py, pz, dx, dy, dz, ta, tb, sf, si, sa)
        hx, hy, hz = px + t * dx, py + t * dy, pz + t * dz
        z, _ = _asphere_terms(k, hx * hx + w * hy * hy, sf, si, sa)
        converged = abs(hz - z) <= NEWTON_TOL * (F(1) + abs(z)) and F(1) - k1 * c * c * (hx * hx + w * hy * hy) > F(0)
        if converged and math.isfinite(t) and t > eps:
            if attempt == 0:
                t = _asphere_first(k, px, py, pz, dx, dy, dz, ta, tb, t, sf, si, sa)
            return t
    return _INF


@nb.njit(cache=True)
def _surface(k, px, py, pz, dx, dy, dz, eps, sf, si, sa, sp):
    """Distance to the surface inside its aperture, and to where the ray passes just outside."""
    lx, ly, lz = _local_point(k, px, py, pz, sf)
    ux, uy, uz = _local(k, dx, dy, dz, sf)
    c, k1, w = sf[k, C], sf[k, K1], sf[k, WY]
    # The quadric c (x^2 + w y^2 + k1 z^2) - 2 z = 0: a surface of revolution (w = 1) or a cylinder (w = 0).
    A = c * (ux * ux + w * uy * uy + k1 * uz * uz)
    B = F(2) * c * (lx * ux + w * ly * uy + k1 * lz * uz) - F(2) * uz
    Cc = c * (lx * lx + w * ly * ly + k1 * lz * lz) - F(2) * lz
    disc = B * B - F(4) * A * Cc
    sq = math.sqrt(_max(disc, F(0)))
    q = F(-0.5) * (B + (sq if B >= F(0) else -sq))
    r1 = q / A if abs(A) > F(0) else _INF
    r2 = Cc / q if abs(q) > F(0) else _INF
    a2 = _max(sf[k, APRAD], sf[k, STOPRAD]) ** 2
    tor = si[k, I_TOR] == 1
    # A conic has at most two roots, in either order. For an asphere or toroid, visit crossings in order
    # until one lies inside the opening: several can fall in the hole of an annulus.
    later = tor or si[k, I_NASPH] > 0
    if tor:
        r1 = _toroid_root(k, lx, ly, lz, ux, uy, uz, eps, sf, si, sa)
    elif later:
        r1 = _asphere_root(k, lx, ly, lz, ux, uy, uz, r1, r2, eps, sf, si, sa)
    if later:
        disc = F(0)
    t_hit, t_clip = _INF, _INF
    t, first = r1, True
    while True:
        finite = math.isfinite(t) and disc >= F(0) and t > eps
        ts = t if finite else F(0)
        hx, hy, hz = lx + ts * ux, ly + ts * uy, lz + ts * uz
        if sf[k, STOP_X] != F(0):
            wx, wy = sf[k, STOP_X], sf[k, STOP_Y]
            inside = abs(hx) <= wx and abs(hy) <= wy
            near = abs(hx) <= F(2) * wx and abs(hy) <= F(2) * wy
        elif si[k, I_SHAPE] < 0:
            projected = hx * sf[k, AP_COS]
            rr = projected * projected + hy * hy
            inside, near = rr <= a2, rr <= F(4) * a2
        else:
            inside, near = _inside(k, hx, hy, F(1), sf, si, sp), _inside(k, hx, hy, F(2), sf, si, sp)
        # A toroid's root is on its sheet already. An asphere's solves its explicit sag, which is single valued where
        # the base conic is defined (a polynomial term may take it past the conic's sheet, c k1 z > 1) and nowhere
        # else. A conic's quadric has two sheets: the one hit is where c k1 z <= 1.
        if tor:
            valid = finite
        elif later:
            valid = finite and F(1) - k1 * c * c * (hx * hx + w * hy * hy) > F(0)
        else:
            valid = finite and c * k1 * hz <= F(1 + 1e-6)
        if valid and inside:
            t_hit = _min(t_hit, t)
        if valid and not inside and near:
            t_clip = _min(t_clip, t)
        if later and valid and not inside:
            t = _asphere_after(k, lx, ly, lz, ux, uy, uz, t, eps, sf, si, sa)
        elif not later and first:
            t, first = r2, False
        else:
            break
    return t_hit, t_clip


@nb.njit(cache=True, inline="always")
def _disc_span(pu, pv, du, dv, radius):
    """Interval of t inside an infinite cylinder of this radius about the w axis."""
    A = du * du + dv * dv
    B = F(2) * (pu * du + pv * dv)
    Cc = pu * pu + pv * pv - radius * radius
    moving = A > F(1e-18)
    disc = B * B - F(4) * A * Cc
    sq = math.sqrt(_max(disc, F(0)))
    A_ = A if moving else F(1)
    if moving and disc > F(0):
        return (-B - sq) / (F(2) * A_), (-B + sq) / (F(2) * A_)
    if (not moving) and Cc <= F(0):
        return -_INF, _INF
    return _INF, -_INF


@nb.njit(cache=True, inline="always")
def _span(p, d, half):
    """Interval of t for which |p + t d| <= half."""
    if abs(d) > F(1e-12):
        inv = F(1) / d
        t1, t2 = (-half - p) * inv, (half - p) * inv
        return _min(t1, t2), _max(t1, t2)
    if abs(p) <= half:
        return -_INF, _INF
    return _INF, -_INF


@nb.njit(cache=True)
def _edge(k, px, py, pz, dx, dy, dz, eps, sf, si):
    """Distance to a lens edge: the cylinder of the lens radius between its rims, or for a rectangular lens
    (rectangle shape: half sizes AP0, AP1) the four flat sides of its outline between them."""
    lx, ly, lz = _local_point(k, px, py, pz, sf)
    ux, uy, uz = _local(k, dx, dy, dz, sf)
    best = _INF
    if si[k, I_SHAPE] == 0:
        for j in range(4):
            on_x = j < 2  # the sides x = +-AP0, then y = +-AP1
            p, u = (lx, ux) if on_x else (ly, uy)
            q, v = (ly, uy) if on_x else (lx, ux)
            half, other = (sf[k, AP0], sf[k, AP1]) if on_x else (sf[k, AP1], sf[k, AP0])
            side = half if j % 2 == 0 else -half
            ok = abs(u) > F(1e-12)
            t = (side - p) / (u if ok else F(1))
            ok = ok and t > eps
            ts = t if ok else F(0)
            z = lz + ts * uz
            if ok and abs(q + ts * v) <= other and sf[k, EDGE0] <= z <= sf[k, EDGE1]:
                best = _min(best, t)
        return best
    lo, hi = _disc_span(lx, ly, ux, uy, sf[k, APRAD])
    for j in range(2):
        t = lo if j == 0 else hi
        ok = math.isfinite(t) and t > eps
        z = lz + (t if ok else F(0)) * uz
        if not ok:
            continue
        low, high = sf[k, EDGE0], sf[k, EDGE1]
        if sf[k, EDGE_X] != F(0) or sf[k, EDGE_Y] != F(0):
            delta = (lx + t * ux) * sf[k, EDGE_X] + (ly + t * uy) * sf[k, EDGE_Y]
            if low == F(0):
                high += delta
            else:
                low += delta
        if low <= z <= high:
            best = _min(best, t)
    return best


@nb.njit(cache=True)
def _body_local(j, vx, vy, vz, bf):
    """A world vector in the frame of body j."""
    a = B_AX
    return (bf[j, a] * vx + bf[j, a + 1] * vy + bf[j, a + 2] * vz,
            bf[j, a + 3] * vx + bf[j, a + 4] * vy + bf[j, a + 5] * vz,
            bf[j, a + 6] * vx + bf[j, a + 7] * vy + bf[j, a + 8] * vz)


@nb.njit(cache=True)
def _convex_span(px, py, pz, dx, dy, dz, row, first, count):
    """The interval inside every half space n · (p + t d) <= offset, with p relative to the body centre."""
    enter, leave = -_INF, _INF
    for i in range(first, first + 4 * count, 4):
        nx, ny, nz, offset = row[i], row[i + 1], row[i + 2], row[i + 3]
        slope = nx * dx + ny * dy + nz * dz
        slack = offset - (nx * px + ny * py + nz * pz)
        if slope > F(0):
            leave = _min(leave, slack / slope)
        elif slope < F(0):
            enter = _max(enter, slack / slope)
        elif slack < F(0):
            return _INF, -_INF
        if leave < enter:
            return _INF, -_INF
    return enter, leave


@nb.njit(cache=True)
def _block(j, px, py, pz, dx, dy, dz, eps, bf):
    """Distance at which a hardware body stops the ray, inf where it does not."""
    rx, ry, rz = px - bf[j, B_C], py - bf[j, B_C + 1], pz - bf[j, B_C + 2]
    if bf.shape[1] > NB and bf[j, NB] > F(0):
        enter, leave = _convex_span(rx, ry, rz, dx, dy, dz, bf[j], NB + 1, int(bf[j, NB]))
        start = _max(enter, F(0))
        return _max(start, eps) if leave > start and leave > eps else _INF
    x, y, z = _body_local(j, rx, ry, rz, bf)
    ux, uy, uz = _body_local(j, dx, dy, dz, bf)
    lo_z, hi_z = _span(z, uz, bf[j, B_H + 2])
    if bf[j, B_ROUND] != F(0):
        lo_r, hi_r = _disc_span(x, y, ux, uy, bf[j, B_H])
        enter, leave = _max(lo_r, lo_z), _min(hi_r, hi_z)
    else:
        lo_x, hi_x = _span(x, ux, bf[j, B_H])
        lo_y, hi_y = _span(y, uy, bf[j, B_H + 1])
        enter, leave = _max(_max(lo_x, lo_y), lo_z), _min(_min(hi_x, hi_y), hi_z)
    start = _max(enter, F(0))
    if not (leave > start and leave > eps):
        return _INF
    bore = bf[j, B_BORE]
    if bore <= F(0):
        return _max(start, eps)
    free_lo, free_hi = _disc_span(y, z - bf[j, B_BOREZ], uy, uz, bore)
    end = bf[j, B_BOREEND]
    if not math.isnan(end):
        t_end = (end - x) / (ux if abs(ux) > F(1e-12) else F(1))
        if ux > F(1e-12):
            free_hi = _min(free_hi, t_end)
        if ux < F(-1e-12):
            free_lo = _max(free_lo, t_end)
        if abs(ux) <= F(1e-12) and x >= end:
            free_lo, free_hi = _INF, -_INF
    tol = F(10) * eps
    if start >= free_lo - tol and start <= free_hi:
        stop = free_hi if free_hi < leave - tol else _INF
    else:
        stop = start
    return _max(stop, eps)


@nb.njit(cache=True)
def _try(k, bt, bk, px, py, pz, dx, dy, dz, eps, cull, sf, si, sa, sp, bf, clip, hits=None):
    """Test object k (a surface below S, else body k - S) and return the nearer of it and (bt, bk). Ties go to the
    lower index, so surfaces win over bodies (strict comparisons in index order)."""
    S = sf.shape[0]
    if k < S:
        if cull and not _touches(sf[k, O], sf[k, O + 1], sf[k, O + 2], sf[k, BR2], px, py, pz, dx, dy, dz, bt + eps):
            return bt, bk
        if si[k, I_KIND] == _EDGE:
            th = _edge(k, px, py, pz, dx, dy, dz, eps, sf, si)
        else:
            th, tc = _surface(k, px, py, pz, dx, dy, dz, eps, sf, si, sa, sp)
            clip[k] = tc
    else:
        j = k - S
        if cull and not _touches(bf[j, B_C], bf[j, B_C + 1], bf[j, B_C + 2], bf[j, B_BR2], px, py, pz, dx, dy, dz, bt + eps):
            return bt, bk
        th = _block(j, px, py, pz, dx, dy, dz, eps, bf)
        front = int(bf[j, B_FRONT]) - 1
        if front >= 0 and th < _INF:
            _, _, dz_local = _local(front, dx, dy, dz, sf)
            if dz_local < F(0):
                tf, _ = _surface(front, px, py, pz, dx, dy, dz, eps, sf, si, sa, sp)
                # The shared face reflects or stops the ray. Roundoff in the box-centre transform
                # can give the box side of the same boundary a slightly smaller intersection distance.
                if abs(tf - th) <= eps:
                    th = _INF
    if hits is not None and hits.size:
        hits[k] = th
    if th < bt or (th == bt and th < _INF and k < bk):
        return th, k
    return bt, bk


@nb.njit(cache=True, inline="always")
def _nearest_ray(px, py, pz, dx, dy, dz, n_surfaces, n_bodies, eps, cull, sf, si, sa, sp, bf, clip, hits=None):
    """The nearest object one ray meets in its scene: (distance, index), (inf, -1) for none; the index is a surface
    below S (the padded surface count, sf.shape[0]) or S + the body index. clip[k] (length S) is set to the distance
    at which the ray passes just outside surface k's aperture (inf where it does not)."""
    S = sf.shape[0]
    for k in range(S):
        clip[k] = _INF
    bt, bk = _INF, -1
    for k in range(n_surfaces):
        bt, bk = _try(k, bt, bk, px, py, pz, dx, dy, dz, eps, cull, sf, si, sa, sp, bf, clip, hits)
    for j in range(n_bodies):
        bt, bk = _try(S + j, bt, bk, px, py, pz, dx, dy, dz, eps, cull, sf, si, sa, sp, bf, clip, hits)
    return bt, bk


@nb.njit(cache=True, inline="always")
def _slab(lo, hi, p, d, inv, tn, tf):
    """(tn, tf) narrowed to where p + t d lies in [lo, hi] (inv = 1 / d); empty (tn > tf) where it never does."""
    if d == F(0):
        if p < lo or p > hi:
            return F(1), F(0)
        return tn, tf
    t1, t2 = (lo - p) * inv, (hi - p) * inv
    if t1 > t2:
        t1, t2 = t2, t1
    return _max(tn, t1), _min(tf, t2)


@nb.njit(cache=True, inline="always")
def _nearest_indexed(px, py, pz, dx, dy, dz, n_surfaces, n_bodies, eps, sf, si, sa, sp, bf, xf, xi, xo, n_nodes,
                     clip, hits=None, hint=-1, clipping=True):
    """_nearest_ray (with culling) through the scene's spatial index: the same (distance, index) and clip, bit for bit.

    A node is skipped only where the ray's segment up to the nearest hit so far misses its box. Every box holds the
    bounding spheres of its objects (and a body's own box), grown a little (pack_index), so a skipped object is one
    whose sphere test in _try would fail at that distance anyway, or one the ray meets only beyond it: it can neither
    be the nearest hit nor be passed just outside before it. Every object not skipped goes through _try as in the
    plain loop, and _try keeps the nearer of two hits, the lower index on a tie, so the order objects come in does
    not change the result."""
    S = sf.shape[0]
    if clipping:
        for k in range(S):
            clip[k] = _INF
    bt, bk = _INF, -1
    # Adjacent launches often meet the same optic. Test that object first to
    # bound the tree walk, always using this ray's own intersection and aperture.
    if hint >= 0:
        bt, bk = _try(hint, bt, bk, px, py, pz, dx, dy, dz, eps, True, sf, si, sa, sp, bf, clip, hits)
    ix = F(1) / dx if dx != F(0) else F(0)
    iy = F(1) / dy if dy != F(0) else F(0)
    iz = F(1) / dz if dz != F(0) else F(0)
    i = 0
    while i < n_nodes:
        tn, tf = _slab(xf[i, X_LO], xf[i, X_HI], px, dx, ix, F(0), bt + eps)
        tn, tf = _slab(xf[i, X_LO + 1], xf[i, X_HI + 1], py, dy, iy, tn, tf)
        tn, tf = _slab(xf[i, X_LO + 2], xf[i, X_HI + 2], pz, dz, iz, tn, tf)
        if not tn <= tf:
            i = xi[i, X_SKIP]
            continue
        first = xi[i, X_FIRST]
        for m in range(first, first + xi[i, X_COUNT]):
            o = xo[m]
            if o >= n_surfaces + n_bodies:
                continue
            obj = o if o < n_surfaces else S + o - n_surfaces
            if obj != hint:
                bt, bk = _try(obj, bt, bk, px, py, pz, dx, dy, dz, eps, True, sf, si, sa, sp, bf, clip, hits)
        i += 1
    return bt, bk


# ------------------------------------------------------------------------------------------- interaction


@nb.njit(cache=True)
def _normal_world(k, x, y, z, sf, si, sa):
    """Unit surface normal at a world point, in world coordinates."""
    lx, ly, lz = _local_point(k, x, y, z, sf)
    c, k1 = sf[k, C], sf[k, K1]
    wy = sf[k, WY] * ly  # local y as the surface weighs it: 0 on a cylinder
    if si[k, I_TOR] == 1:
        _, gx, gy, _ok = _toroid_terms(k, lx, ly, sf, si, sa)
        nx, ny, nz = -gx, -gy, F(1)
    elif si[k, I_NASPH] > 0:
        _, slope = _asphere_terms(k, lx * lx + wy * ly, sf, si, sa)
        nx, ny, nz = F(-2) * slope * lx, F(-2) * slope * wy, F(1)
    else:
        nx, ny, nz = -c * lx, -c * wy, F(1) - c * k1 * lz
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    return _world(k, nx / norm, ny / norm, nz / norm, sf)


@nb.njit(cache=True, inline="always")
def _sign(x):
    """np.sign of a float: 1, -1, or x itself where it is zero or nan."""
    if x > F(0):
        return F(1)
    if x < F(0):
        return F(-1)
    return x


@nb.njit(cache=True, inline="always")
def _reflectance(cosi, cost, mu, coat):
    """The power fraction a refracting surface reflects: a coating's residual reflectance where it has one (coat >= 0,
    from the index table), else the Fresnel reflectance of unpolarized light, the mean of the s and p reflectances,
    at incidence cosine cosi, refraction cosine cost and index ratio mu = n1 / n2. Grazing incidence reflects all."""
    if coat >= F(0):
        return coat
    ds, dp = mu * cosi + cost, cosi + mu * cost
    if ds <= F(0) or dp <= F(0):
        return F(1)
    rs, rp = (mu * cosi - cost) / ds, (cosi - mu * cost) / dp
    return F(0.5) * (rs * rs + rp * rp)


@nb.njit(cache=True)
def _spectral(k, j, lam, sin2, sf, si, ss):
    """A coating's power fraction j (0: reflectance, 1: transmittance) for light of vacuum wavelength lam (mm) meeting
    it at sin^2(theta) = sin2 (times the index of the medium squared): its curve (pack_spectra) at lam / s, with
    s = sqrt(1 - sin2 / n_eff^2) / sqrt(1 - sin^2(design angle) / n_eff^2). In a layer of index n the light runs at
    cos(theta_n) = sqrt(1 - sin2 / n^2), so each layer's phase thickness 2 pi n d cos(theta_n) / lambda, which sets
    where the curve's edges lie, is that of the design angle at the wavelength lam / s: the curve moves to shorter
    wavelengths as the light meets it more steeply. Linear between the samples, their end values beyond them. j 2 and
    3: the p light's reflectance and transmittance of a coating that treats s and p apart (I_SP)."""
    c = SPEC + 2 * j if j < 2 else SPEC_P + 2 * (j - 2)
    s = math.sqrt(_max(F(1) - sin2 * sf[k, c], F(0))) / sf[k, c + 1]
    w = lam / _max(s, F(1e-12))
    n = si[k, I_NSPEC + j] if j < 2 else si[k, I_NSPEC_P + j - 2]
    r = 2 * j
    lo = si[k, I_SPEC_OFFSET]
    hi = lo + n - 1
    if w <= ss[r, lo]:
        return ss[r + 1, lo]
    if w >= ss[r, hi]:
        return ss[r + 1, hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ss[r, mid] <= w:
            lo = mid
        else:
            hi = mid
    a, b = ss[r, lo], ss[r, hi]
    va, vb = ss[r + 1, lo], ss[r + 1, hi]
    if b > a:
        return va + (vb - va) * ((w - a) / (b - a))
    return vb


@nb.njit(cache=True)
def _phase(k, x, y, sf, si, sa):
    """A phase surface's phase (rad) and its gradient (rad / mm) at the local point (x, y): the polynomial
    sum of sa[k, ...] x^i y^j over i + j <= N (N + 1 = I_NPHASE; for i = 0..N, j = 0..N - i), plus a vortex
    PH_VORTEX atan2(y, x) and an axicon PH_AXICON sqrt(x^2 + y^2) (the gradient of either is that of a smooth phase
    away from the centre; at the centre they add nothing)."""
    n = si[k, I_NPHASE]
    phi, gx, gy = F(0), F(0), F(0)
    idx = 0
    xi, xi1 = F(1), F(0)  # x^i and x^(i - 1)
    for i in range(n):
        yj, yj1 = F(1), F(0)
        for j in range(n - i):
            a = sa[k, idx]
            idx += 1
            phi += a * xi * yj
            gx += a * F(i) * xi1 * yj
            gy += a * F(j) * xi * yj1
            yj1 = yj
            yj = yj * y
        xi1 = xi
        xi = xi * x
    charge = sf[k, PH_VORTEX]
    r2 = x * x + y * y
    if charge != F(0) and r2 > F(0):
        phi += charge * math.atan2(y, x)
        gx -= charge * y / r2
        gy += charge * x / r2
    slope = sf[k, PH_AXICON]
    if slope != F(0) and r2 > F(0):
        r = math.sqrt(r2)
        phi += slope * r
        gx += slope * x / r
        gy += slope * y / r
    return phi, gx, gy


# ------------------------------------------------------------------------------------------- polarization
#
# Where a scene is polarized (Scene.polarized), each ray carries its field E: a complex unit vector
# in world coordinates, across the ray, held as six floats (x re, x im, y re, y im, z re, z im: a (n, 3) complex128
# array viewed as (n, 6) float64). The ray's power stays the one record of how much light it carries; E says only how
# it is polarized, and is scaled back to unit length only by a positive real factor, so it keeps every phase a surface
# gives it. A ray whose E is all zero is not tracked (a scene without polarization in a batch with one that has it):
# it is traced as without.
#
# At a face, E is split along s (d x m, normalised: across the plane of incidence) and p = d x s, so that (s, p, d) is
# right-handed. The transmitted field is t_s E_s s + t_p E_p (o x s), the reflected one r_s E_s s + r_p E_p H(p), H the
# mirror image in the face (H(v) = v - 2 (v . m) m). In that basis r_s = r_p at normal incidence, where the reflected
# field is r E: an ideal mirror is r_s = r_p = -1 (E' = -H(E)), the -1 per reflection of wave._reflection_phase, and a
# plain splitter's reflection is i sqrt(R) (E' = i H(E)), its i. Fields follow exp(i (k z - w t)); the evanescent wave
# of total internal reflection decays (cos t = i g).


@nb.njit(cache=True, inline="always")
def _e_dot(e0, e1, e2, e3, e4, e5, ux, uy, uz):
    """u . E for a real vector u: its real and imaginary parts."""
    return e0 * ux + e2 * uy + e4 * uz, e1 * ux + e3 * uy + e5 * uz


@nb.njit(cache=True)
def _e_out(ar, ai, sx, sy, sz, br, bi, qx, qy, qz):
    """The field a s + b q (s, q real, unit and square to each other; a, b complex) scaled to unit length by a
    positive real factor; s where it is zero (light that carries no power: any direction across the ray will do)."""
    w = ar * ar + ai * ai + br * br + bi * bi
    if w > F(0):
        f = F(1) / math.sqrt(w)
    else:
        ar, ai, br, bi, f = F(1), F(0), F(0), F(0), F(1)
    return (f * (ar * sx + br * qx), f * (ai * sx + bi * qx), f * (ar * sy + br * qy), f * (ai * sy + bi * qy),
            f * (ar * sz + br * qz), f * (ai * sz + bi * qz))


@nb.njit(cache=True)
def _s_axis(dx, dy, dz, mx, my, mz):
    """The s direction of a ray d meeting a face of normal m: d x m, normalised. At normal incidence (where s and p act
    alike, to within (sin i)^2 < 1e-12) a direction across the ray."""
    sx, sy, sz = dy * mz - dz * my, dz * mx - dx * mz, dx * my - dy * mx
    nn = sx * sx + sy * sy + sz * sz
    if nn < F(1e-12):
        if abs(dx) < F(0.9):
            sx, sy, sz = F(0), dz, -dy  # d x (1, 0, 0)
        else:
            sx, sy, sz = -dz, F(0), dx  # d x (0, 1, 0)
        nn = sx * sx + sy * sy + sz * sz
    f = F(1) / math.sqrt(nn)
    return sx * f, sy * f, sz * f


@nb.njit(cache=True)
def _fresnel(cosi, cost, mu):
    """The Fresnel amplitudes r_s, r_p, t_s, t_p of a bare face below the critical angle, at incidence cosine cosi,
    refraction cosine cost and index ratio mu = n1 / n2, in the basis above (r_p = (mu cos t - cos i) / (cos i + mu cos t),
    so r_s = r_p at normal incidence). r_s^2 and r_p^2 are those of _reflectance. Grazing incidence reflects all."""
    ds, dp = mu * cosi + cost, cosi + mu * cost
    if ds <= F(0) or dp <= F(0):
        return F(-1), F(-1), F(0), F(0)
    return ((mu * cosi - cost) / ds, (mu * cost - cosi) / dp, F(2) * mu * cosi / ds, F(2) * mu * cosi / dp)


@nb.njit(cache=True)
def _tir(cosi, mu, sin2):
    """r_s and r_p of total internal reflection (sin2 = (mu sin i)^2 > 1), real and imaginary parts: both of modulus 1.
    With cos t = i g, g = sqrt(sin2 - 1): r_s = (mu cos i - i g) / (mu cos i + i g), r_p = (i mu g - cos i) /
    (cos i + i mu g), _fresnel's formulas continued past the critical angle (where r_s = 1, r_p = -1)."""
    g = math.sqrt(_max(sin2 - F(1), F(0)))
    a, b = mu * cosi, g
    den = a * a + b * b
    rsr, rsi = (a * a - b * b) / den, F(-2) * a * b / den
    a, b = cosi, mu * g
    den = a * a + b * b
    return rsr, rsi, (b * b - a * a) / den, F(2) * a * b / den


@nb.njit(cache=True)
def _pol_refract(mx, my, mz, dx, dy, dz, ox, oy, oz, cosi, cost, mu, coat, ghost, power, e0, e1, e2, e3, e4, e5):
    """A refracting face met below the critical angle, by a ray of direction d, refracted to the unit direction o; m
    the face's normal against d. Returns the power going on and the power reflected (a ghost's, made or not), the
    field going on (6) and, with `ghost`, the reflected field (6; zero without). A coated face (coat >= 0, its
    residual reflectance) passes sqrt(1 - R) of both s and p, without phase, and reflects sqrt(R) of both with the
    sign of a bare face at normal incidence."""
    z = F(0)
    sx, sy, sz = _s_axis(dx, dy, dz, mx, my, mz)
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    if coat >= F(0):
        r = math.sqrt(coat)
        rs = -r if mu <= F(1) else r
        rp, ts, tp, refl = rs, F(1), F(1), coat
    else:
        rs, rp, ts, tp = _fresnel(cosi, cost, mu)
        refl = _min(rs * rs * (esr * esr + esi * esi) + rp * rp * (epr * epr + epi * epi), F(1))
    qx, qy, qz = oy * sz - oz * sy, oz * sx - ox * sz, ox * sy - oy * sx
    f0, f1, f2, f3, f4, f5 = _e_out(ts * esr, ts * esi, sx, sy, sz, tp * epr, tp * epi, qx, qy, qz)
    g0, g1, g2, g3, g4, g5 = z, z, z, z, z, z
    if ghost:
        h = F(2) * (px * mx + py * my + pz * mz)
        g0, g1, g2, g3, g4, g5 = _e_out(rs * esr, rs * esi, sx, sy, sz, rp * epr, rp * epi,
                                        px - h * mx, py - h * my, pz - h * mz)
    return power * (F(1) - refl), power * refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5


@nb.njit(cache=True)
def _pol_tir(mx, my, mz, dx, dy, dz, cosi, mu, sin2, e0, e1, e2, e3, e4, e5):
    """The field after total internal reflection (m the face's normal against the ray d): r_s E_s s + r_p E_p H(p)."""
    sx, sy, sz = _s_axis(dx, dy, dz, mx, my, mz)
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    rsr, rsi, rpr, rpi = _tir(cosi, mu, sin2)
    h = F(2) * (px * mx + py * my + pz * mz)
    return _e_out(rsr * esr - rsi * esi, rsr * esi + rsi * esr, sx, sy, sz,
                  rpr * epr - rpi * epi, rpr * epi + rpi * epr, px - h * mx, py - h * my, pz - h * mz)


@nb.njit(cache=True)
def _pol_reflect(nx, ny, nz, ar, ai, e0, e1, e2, e3, e4, e5):
    """a H(E): the field mirrored in a plane of unit normal n and multiplied by a (complex, of modulus 1): -1 at an
    ideal mirror, i at a plain splitter."""
    h0, h1 = _e_dot(e0, e1, e2, e3, e4, e5, nx, ny, nz)
    h0, h1 = F(2) * h0, F(2) * h1
    xr, xi, yr, yi, zr, zi = e0 - h0 * nx, e1 - h1 * nx, e2 - h0 * ny, e3 - h1 * ny, e4 - h0 * nz, e5 - h1 * nz
    return (ar * xr - ai * xi, ar * xi + ai * xr, ar * yr - ai * yi, ar * yi + ai * yr, ar * zr - ai * zi,
            ar * zi + ai * zr)


@nb.njit(cache=True)
def _pol_turn(dx, dy, dz, ox, oy, oz, e0, e1, e2, e3, e4, e5):
    """The field turned with its ray from direction d to o (both unit), about d x o: an ideal lens, a phase surface's
    order. Unchanged where the ray goes on undeviated."""
    sx, sy, sz = dy * oz - dz * oy, dz * ox - dx * oz, dx * oy - dy * ox
    nn = sx * sx + sy * sy + sz * sz
    if nn < F(1e-30):
        return e0, e1, e2, e3, e4, e5
    f = F(1) / math.sqrt(nn)
    sx, sy, sz = sx * f, sy * f, sz * f
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    return _e_out(esr, esi, sx, sy, sz, epr, epi, oy * sz - oz * sy, oz * sx - ox * sz, ox * sy - oy * sx)


# ------------------------------------------------------------------------------------------- diffraction
#
# A phase surface (a grating, a phase plate) traces up to NORD_MAX orders at a hit (I_NORD of them, at PH_M + j). The
# ray goes on in the first order of the list that propagates (_diffract, from _interact_ray); every later one that
# propagates is a child ray of its own, made by the entry point `orders` (_order), with its own direction, power,
# optical path and path key (_order_path). An order that does not propagate is evanescent: its bit (1 << j) is set in
# _interact_ray's `lost`, and `orders` gives the power it would have carried.
#
# Why a child per order needs its own entry point: _interact_ray returns one child slot per ray (what a split, a ghost
# before this, a second order) and every array the bounce loop allocates is sized to that. Up to
# NORD_MAX - 1 children of one hit are written by `orders` into arrays of (rays at the surface, NORD_MAX), only for the
# rays that met a phase surface and have a child or an evanescent order.
#
# Efficiency: a number or a spectrum per order (the index table, eff_column), or, on a blazed grating (I_BLAZE), scalar
# blaze theory per ray (_blaze): the facet of depth h (tan(blaze angle) x the local period) delays the light across one
# period by delta waves, delta = n h (cos i + cos m) / lambda on a reflection grating, h (sqrt(n_g^2 - n^2 sin^2 i) -
# n cos m) / lambda on a transmission one of tooth index n_g (NT_FACET), with i and m the angles of the incident ray
# and of the order from the normal, and the order's share of the light is sinc^2(m - delta) (the far field of one
# facet). Where the shares of the traced orders that propagate sum above 1 they are scaled to sum to 1; the rest of the
# light (the orders not traced, the evanescent ones, the peak's loss) is absorbed. The peak is BL_S for light polarized
# along the grooves and BL_P across them (_sp: an incoherent weighting of the two, not a vector solution).
#
# An acousto-optic cell (I_BLAZE BRAGG: an AOM or AOD) traces its diffracted order m (+1 or -1) and order 0. The
# sound wave is a thick grating of period Lambda = v / f across the cell (the phase's gradient) and of length L along
# the light (BR_L); the grating law sets the directions as on any grating, and the mismatch of the light's wave vector
# along the cell, dk = (2 pi / lambda) (sqrt(n_c^2 - n^2 t_m^2) - sqrt(n_c^2 - n^2 t_0^2)) (t the order's direction
# cosine in the surface, n the medium's index there, n_c the crystal's, BR_N), sets the diffracted share
# eta = BR_ETA sinc^2(dk L / 2) (coupled waves to first order in the coupling: Klein and Cook's Bragg regime); order 0
# carries 1 - eta. eta is BR_ETA at the Bragg angle (t_m = -t_0) and 0 where dk L = 2 pi. No polarization dependence.


@nb.njit(cache=True, inline="always")
def _eff_col(j):
    """The index-table column of order j's efficiency (eff_column)."""
    return NT_EFF1 + j if j < 2 else NT_EFFX + j - 2


@nb.njit(cache=True, inline="always")
def _order_path(p, j, multiplier, modulus):
    """The path key of order j at a phase surface, p the ray's key with the surface added: p itself for the first,
    then multiplier - 3, - 4, ... in place of a surface (a split's child takes - 1, a ghost - 2)."""
    if j == 0:
        return p
    return (p * multiplier + multiplier - 2 - j) % modulus


@nb.njit(cache=True)
def _blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab):
    """A blazed grating's share of the light in order m (before its peak and the scaling to a sum of 1): sinc^2(m -
    delta) with delta the facet's delay over one period, in waves (see the section above). uz: the incident ray's
    direction cosine along the normal, t2 the order's squared direction cosine in the surface, (gx, gy) the
    phase gradient (2 pi / period across the grooves), wl the vacuum wavelength in mm."""
    g = math.sqrt(gx * gx + gy * gy)
    if g == F(0):
        return F(1) if m == F(0) else F(0)
    h = sf[k, BL_TAN] * _TWO_PI / g  # the facet's depth, mm
    tz = math.sqrt(_max(F(1) - t2, F(0)))  # 0 for an evanescent order: what it would carry at grazing exit
    ci = abs(uz)
    if si[k, I_KIND] == _PHASE_R:
        delta = n_med * h * (ci + tz) / wl
    else:
        ng = ntab[k, wi, NT_FACET]
        delta = h * (math.sqrt(_max(ng * ng - n_med * n_med * (F(1) - ci * ci), F(0))) - n_med * tz) / wl
    x = _PI * (m - delta)
    if abs(x) < F(1e-9):
        return F(1)
    v = math.sin(x) / x
    return v * v


@nb.njit(cache=True)
def _blaze_scale(k, ux, uy, uz, s, gx, gy, n_med, wl, wi, sf, si, ntab):
    """1 / (the sum of _blaze over the traced orders that propagate) where that sum is above 1, else 1."""
    total = F(0)
    for j in range(si[k, I_NORD]):
        m = sf[k, PH_M + j]
        tx, ty = ux + m * s * gx, uy + m * s * gy
        t2 = tx * tx + ty * ty
        if t2 < F(1):
            total += _blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab)
    return F(1) / total if total > F(1) else F(1)


@nb.njit(cache=True)
def _sp(k, dx, dy, dz, pol, e0, e1, e2, e3, e4, e5, sf):
    """A blazed grating's peak efficiency for this ray and the field its orders leave with (6, before they are turned):
    with `pol`, BL_S |E_s|^2 + BL_P |E_p|^2 (s along the grooves, the grating's local y made square to the ray, p =
    d x s) and sqrt(BL_S) E_s s + sqrt(BL_P) E_p p scaled to unit length; without, the mean of the two peaks and E."""
    hs, hp = sf[k, BL_S], sf[k, BL_P]
    if not pol:
        return F(0.5) * (hs + hp), e0, e1, e2, e3, e4, e5
    ax, ay, az = _world(k, F(0), F(1), F(0), sf)
    c = ax * dx + ay * dy + az * dz
    ax, ay, az = ax - c * dx, ay - c * dy, az - c * dz
    nn = ax * ax + ay * ay + az * az
    if nn < F(1e-24):
        ax, ay, az = _s_axis(dx, dy, dz, dx, dy, dz)
    else:
        f = F(1) / math.sqrt(nn)
        ax, ay, az = ax * f, ay * f, az * f
    bx, by, bz = dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, ax, ay, az)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, bx, by, bz)
    share = hs * (esr * esr + esi * esi) + hp * (epr * epr + epi * epi)
    a, b = math.sqrt(hs), math.sqrt(hp)
    return (share,) + _e_out(a * esr, a * esi, ax, ay, az, b * epr, b * epi, bx, by, bz)


@nb.njit(cache=True)
def _bragg(k, ux, uy, s, gx, gy, n_med, wl, sf, si):
    """An acousto-optic cell's diffracted share for this ray (see the section above): BR_ETA sinc^2(dk L / 2) for
    its order m other than 0, 0 where that order does not propagate. (ux, uy): the incident ray's direction cosines in
    the surface, s the direction cosine per order and unit phase gradient (as in _diffract)."""
    m = F(0)
    for j in range(si[k, I_NORD]):
        if sf[k, PH_M + j] != F(0):
            m = sf[k, PH_M + j]
    tx, ty = ux + m * s * gx, uy + m * s * gy
    t2 = tx * tx + ty * ty
    if t2 >= F(1):
        return F(0)
    nc2, nn = sf[k, BR_N] * sf[k, BR_N], n_med * n_med
    a = math.sqrt(_max(nc2 - nn * t2, F(0)))
    b = math.sqrt(_max(nc2 - nn * (ux * ux + uy * uy), F(0)))
    x = _PI * (a - b) * sf[k, BR_L] / wl  # dk L / 2
    if abs(x) < F(1e-9):
        return sf[k, BR_ETA]
    v = math.sin(x) / x
    return sf[k, BR_ETA] * v * v


@nb.njit(cache=True)
def _efficiency(k, j, m, uz, t2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab):
    """The share of the light order j (of order m) carries: its efficiency from the index table, on an acousto-optic
    cell scale (_bragg) for its diffracted order and 1 - scale for order 0, or on a blazed grating _blaze x scale
    (_blaze_scale) x share (the peak, _sp)."""
    if si[k, I_BLAZE] == 0:
        return ntab[k, wi, _eff_col(j)]
    if si[k, I_BLAZE] == BRAGG:
        return scale if m != F(0) else F(1) - scale
    return _blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab) * scale * share


@nb.njit(cache=True)
def _diffract(k, hx, hy, hz, dx, dy, dz, n_med, power, o, p, wi, multiplier, modulus, pol, e0, e1, e2, e3, e4, e5,
              sf, si, sa, ntab):
    """A phase surface (a grating, a phase plate) met at (hx, hy, hz): _interact_ray's values for it.

    The phase phi(x, y) of _phase adds m grad(phi) to the ray's transverse wave vector in the surface (the grating
    equation, exact: n sin(out) = n sin(in) + m lambda / d for a grating of period d), the normal part following from
    |k| = 2 pi n / lambda, on the far side (phase) or back on the near side (phase_mirror); and m phi lambda / (2 pi)
    to its optical path, so the field carries the phase. lambda is the ray's own wavelength for a phase in radians,
    the design wavelength PH_WL0 for a phase given as an optical path (wavelength independent). Each order passes
    its efficiency (_efficiency). The ray goes on in the first traced order that propagates, with that order's path key
    (_order_path); DIFFRACTED where a later one propagates too (`orders` makes those children), EVANESCENT where none
    does. The last value says which orders were evanescent (bit 1 << j for order j)."""
    z = F(0)
    lx, ly, _ = _local_point(k, hx, hy, hz, sf)
    ux, uy, uz = _local(k, dx, dy, dz, sf)
    phi, gx, gy = _phase(k, lx, ly, sf, si, sa)
    lam = sf[k, PH_WL0]
    if lam == F(0):
        lam = ntab[k, wi, NT_WL]
    s = lam / (_TWO_PI * n_med)  # direction cosine per order and unit phase gradient
    side = _sign(uz) * (F(-1) if si[k, I_KIND] == _PHASE_R else F(1))
    lost = 0
    first = -1
    more = False
    fm, ftx, fty, ft2 = z, z, z, z
    for j in range(si[k, I_NORD]):
        m = sf[k, PH_M + j]
        tx, ty = ux + m * s * gx, uy + m * s * gy
        t2 = tx * tx + ty * ty
        if t2 >= F(1):
            lost += 1 << j
        elif first < 0:
            first, fm, ftx, fty, ft2 = j, m, tx, ty, t2
        else:
            more = True
    if first < 0:
        return (EVANESCENT, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                z, z, z, z, 0, z, z, z, z, z, False, False, lost)
    scale, share = F(1), F(1)
    wl = ntab[k, wi, NT_WL]
    if si[k, I_BLAZE] == 1:
        scale = _blaze_scale(k, ux, uy, uz, s, gx, gy, n_med, wl, wi, sf, si, ntab)
        share = _sp(k, dx, dy, dz, pol, e0, e1, e2, e3, e4, e5, sf)[0]
    elif si[k, I_BLAZE] == BRAGG:
        scale = _bragg(k, ux, uy, s, gx, gy, n_med, wl, sf, si)
    wx, wy, wz = _world(k, ftx, fty, side * math.sqrt(F(1) - ft2), sf)
    out_power = power * _efficiency(k, first, fm, uz, ft2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab)
    out_opl = o + fm * phi * lam / _TWO_PI
    return (DIFFRACTED if more else CONTINUES, hx, hy, hz, wx, wy, wz, n_med, out_power, out_opl,
            _order_path(p, first, multiplier, modulus), z, z, z, z, 0, z, z, z, z, z, False, False, lost)


@nb.njit(cache=True)
def _pol_order(k, dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5, sf, si):
    """The field of a phase surface's order of direction w: weighted along and across the grooves on a blazed grating
    (_sp), then turned with the ray from its direction (for a reflecting surface, from the mirror image of it, after an
    ideal reflection)."""
    z = F(0)
    if si[k, I_BLAZE] == 1:
        _, e0, e1, e2, e3, e4, e5 = _sp(k, dx, dy, dz, True, e0, e1, e2, e3, e4, e5, sf)
    if si[k, I_KIND] == _PHASE_R:
        nx, ny, nz = sf[k, R0 + 2], sf[k, R0 + 5], sf[k, R0 + 8]
        c = F(2) * (dx * nx + dy * ny + dz * nz)
        dx, dy, dz = dx - c * nx, dy - c * ny, dz - c * nz
        e0, e1, e2, e3, e4, e5 = _pol_reflect(nx, ny, nz, F(-1), z, e0, e1, e2, e3, e4, e5)
    return _pol_turn(dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5)


@nb.njit(cache=True)
def _order(k, j, hx, hy, hz, dx, dy, dz, n_med, power, o, p, wi, multiplier, modulus, pol, e0, e1, e2, e3, e4, e5,
           sf, si, sa, ntab):
    """Order j of a phase surface met at (hx, hy, hz) by a ray of direction d (o and p: its optical path and path key
    there, the surface added), as `orders` writes it: a flag (0: the order the ray goes on in, 1: a child, 2:
    evanescent), its direction (3), power (for an evanescent order, what it would have carried: on a blazed grating its
    facet's share at grazing exit, unscaled), optical path, path key and, with `pol`, its field (6; E itself without).
    The same arithmetic as _diffract."""
    z = F(0)
    lx, ly, _ = _local_point(k, hx, hy, hz, sf)
    ux, uy, uz = _local(k, dx, dy, dz, sf)
    phi, gx, gy = _phase(k, lx, ly, sf, si, sa)
    lam = sf[k, PH_WL0]
    if lam == F(0):
        lam = ntab[k, wi, NT_WL]
    s = lam / (_TWO_PI * n_med)
    side = _sign(uz) * (F(-1) if si[k, I_KIND] == _PHASE_R else F(1))
    first = -1
    for i in range(si[k, I_NORD]):
        mi = sf[k, PH_M + i]
        ax, ay = ux + mi * s * gx, uy + mi * s * gy
        if ax * ax + ay * ay < F(1):
            first = i
            break
    m = sf[k, PH_M + j]
    tx, ty = ux + m * s * gx, uy + m * s * gy
    t2 = tx * tx + ty * ty
    evanescent = t2 >= F(1)
    if j == first:
        return 0, dx, dy, dz, z, o, p, e0, e1, e2, e3, e4, e5
    wl = ntab[k, wi, NT_WL]
    scale, share = F(1), F(1)
    if si[k, I_BLAZE] == 1:
        share = _sp(k, dx, dy, dz, pol, e0, e1, e2, e3, e4, e5, sf)[0]
        if not evanescent:
            scale = _blaze_scale(k, ux, uy, uz, s, gx, gy, n_med, wl, wi, sf, si, ntab)
    elif si[k, I_BLAZE] == BRAGG:
        scale = _bragg(k, ux, uy, s, gx, gy, n_med, wl, sf, si)
    if evanescent:
        eff = ntab[k, wi, _eff_col(j)]
        if si[k, I_BLAZE] == 1:
            eff = _blaze(k, m, uz, t2, gx, gy, n_med, wl, wi, sf, si, ntab) * share
        elif si[k, I_BLAZE] == BRAGG:
            eff = _efficiency(k, j, m, uz, t2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab)
        return 2, dx, dy, dz, power * eff, o, p, e0, e1, e2, e3, e4, e5
    wx, wy, wz = _world(k, tx, ty, side * math.sqrt(F(1) - t2), sf)
    c_power = power * _efficiency(k, j, m, uz, t2, gx, gy, n_med, wl, wi, scale, share, sf, si, ntab)
    f0, f1, f2, f3, f4, f5 = e0, e1, e2, e3, e4, e5
    if pol:
        f0, f1, f2, f3, f4, f5 = _pol_order(k, dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5, sf, si)
    return (1, wx, wy, wz, c_power, o + m * phi * lam / _TWO_PI, _order_path(p, j, multiplier, modulus),
            f0, f1, f2, f3, f4, f5)


@nb.njit(cache=True)
def _pol_axes(k, dx, dy, dz, sf):
    """A polarizer's transmission axis or a waveplate's fast axis a (at POL_C, POL_S in the element's local x, y),
    made square to the ray d and normalised, and b = d x a across it. Where the axis lies along the ray (light grazing
    the plane), any direction across it."""
    ax, ay, az = _world(k, sf[k, POL_C], sf[k, POL_S], F(0), sf)
    c = ax * dx + ay * dy + az * dz
    ax, ay, az = ax - c * dx, ay - c * dy, az - c * dz
    nn = ax * ax + ay * ay + az * az
    if nn < F(1e-24):
        ax, ay, az = _s_axis(dx, dy, dz, dx, dy, dz)
    else:
        f = F(1) / math.sqrt(nn)
        ax, ay, az = ax * f, ay * f, az * f
    return ax, ay, az, dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax


@nb.njit(cache=True)
def _pol_element(k, kind, dx, dy, dz, lam, e0, e1, e2, e3, e4, e5, sf):
    """A polarizer, a waveplate or a Faraday rotator met by a ray of direction d and vacuum wavelength lam (mm): the
    share of the power it passes (before its transmittance) and the field going on (6).

    Polarizer: E' = (a . E) a + sqrt(Tmin / Tmax) (b . E) b, a its transmission axis; it passes |E'|^2. Waveplate:
    E' = (a . E) a + exp(i G) (b . E) b, a its fast axis, G = 2 pi (order + retardance) design / lam: the slow axis'
    field is delayed (a longer optical path, phase exp(+i k L)). Faraday rotator: E turned about the ray by
    rotation_deg times the sign of d along the element's axis, which is the same turn in the lab (about the axis, from
    local x toward local y) whichever way the light goes: not reciprocal."""
    if kind == _FARADAY:
        nz = dx * sf[k, R0 + 2] + dy * sf[k, R0 + 5] + dz * sf[k, R0 + 8]
        c, s = sf[k, POL_C], sf[k, POL_S] * (F(1) if nz >= F(0) else F(-1))
        # cos E + sin (d x E): E is square to d
        return (F(1), c * e0 + s * (dy * e4 - dz * e2), c * e1 + s * (dy * e5 - dz * e3),
                c * e2 + s * (dz * e0 - dx * e4), c * e3 + s * (dz * e1 - dx * e5),
                c * e4 + s * (dx * e2 - dy * e0), c * e5 + s * (dx * e3 - dy * e1))
    ax, ay, az, bx, by, bz = _pol_axes(k, dx, dy, dz, sf)
    ear, eai = _e_dot(e0, e1, e2, e3, e4, e5, ax, ay, az)
    ebr, ebi = _e_dot(e0, e1, e2, e3, e4, e5, bx, by, bz)
    if kind == _POLARIZER:
        leak = sf[k, POL_X]
        share = ear * ear + eai * eai + leak * (ebr * ebr + ebi * ebi)
        m = math.sqrt(leak)
        return (share,) + _e_out(ear, eai, ax, ay, az, m * ebr, m * ebi, bx, by, bz)
    g = _TWO_PI * sf[k, POL_X] / lam
    c, s = math.cos(g), math.sin(g)
    return (F(1),) + _e_out(ear, eai, ax, ay, az, c * ebr - s * ebi, c * ebi + s * ebr, bx, by, bz)


@nb.njit(cache=True)
def _pol_pbs(k, dx, dy, dz, nx, ny, nz, e0, e1, e2, e3, e4, e5, sf):
    """A polarizing beamsplitter's plane (unit normal n) met by a ray d: the shares of the power it passes and reflects,
    Ts |E_s|^2 + Tp |E_p|^2 and Rs |E_s|^2 + Rp |E_p|^2 (s and p of its plane of incidence), the field passed,
    sqrt(Ts) E_s s + sqrt(Tp) E_p p (6), and the field reflected, i (sqrt(Rs) E_s s + sqrt(Rp) E_p H(p)) (6): a plain
    splitter's phase i on both (the basis of _pol_refract)."""
    sx, sy, sz = _s_axis(dx, dy, dz, nx, ny, nz)
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    ts, tp, rs, rp = sf[k, PBS_TS], sf[k, PBS_TP], sf[k, PBS_RS], sf[k, PBS_RP]
    es2, ep2 = esr * esr + esi * esi, epr * epr + epi * epi
    a, b = math.sqrt(ts), math.sqrt(tp)
    t0, t1, t2, t3, t4, t5 = _e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px, py, pz)
    h = F(2) * (px * nx + py * ny + pz * nz)
    a, b = math.sqrt(rs), math.sqrt(rp)
    r0, r1, r2, r3, r4, r5 = _e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px - h * nx, py - h * ny,
                                    pz - h * nz)
    return ts * es2 + tp * ep2, rs * es2 + rp * ep2, t0, t1, t2, t3, t4, t5, -r1, r0, -r3, r2, -r5, r4


@nb.njit(cache=True)
def _pol_coating(k, kind, dx, dy, dz, nx, ny, nz, rs, ts, rp, tp, e0, e1, e2, e3, e4, e5, sf):
    """A mirror's, split's or filter's coating that treats s and p light apart (I_SP), met by a ray d on its plane of
    unit normal n, with power fractions rs, ts (s light) and rp, tp (p light) at this ray's wavelength and angle:
    the shares of the power it passes and reflects, Ts |E_s|^2 + Tp |E_p|^2 and Rs |E_s|^2 + Rp |E_p|^2, the field
    passed, sqrt(Ts) E_s s + sqrt(Tp) E_p p (6), and the field reflected, a (sqrt(Rs) E_s s + sqrt(Rp) exp(i delta)
    E_p H(p)) (6), a the reflection's phase of _interact_ray (-1 at a mirror, POL_C + i POL_S at a split: where s and
    p are alike these are _pol_reflect's fields) and delta the phase of p against s (SP_C, SP_S). s and p are those of
    the plane of incidence (_s_axis); at normal incidence, where there is none, the two take _s_axis's direction."""
    sx, sy, sz = _s_axis(dx, dy, dz, nx, ny, nz)
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    es2, ep2 = esr * esr + esi * esi, epr * epr + epi * epi
    a, b = math.sqrt(ts), math.sqrt(tp)
    t0, t1, t2, t3, t4, t5 = _e_out(a * esr, a * esi, sx, sy, sz, b * epr, b * epi, px, py, pz)
    if kind == _MIRROR:
        cr, ci = F(-1), F(0)
    else:
        cr, ci = sf[k, POL_C], sf[k, POL_S]
    a, b = math.sqrt(rs), math.sqrt(rp)
    ar, ai = a * cr, a * ci  # the s amplitude's factor, then the p one's: that times exp(i delta)
    br, bi = b * (cr * sf[k, SP_C] - ci * sf[k, SP_S]), b * (cr * sf[k, SP_S] + ci * sf[k, SP_C])
    h = F(2) * (px * nx + py * ny + pz * nz)
    r0, r1, r2, r3, r4, r5 = _e_out(ar * esr - ai * esi, ar * esi + ai * esr, sx, sy, sz,
                                    br * epr - bi * epi, br * epi + bi * epr, px - h * nx, py - h * ny, pz - h * nz)
    return ts * es2 + tp * ep2, rs * es2 + rp * ep2, t0, t1, t2, t3, t4, t5, r0, r1, r2, r3, r4, r5


@nb.njit(cache=True)
def _film_factor(j, i, t, ss):
    """Power interpolates linearly. Interpolate phase as a complex direction to avoid angle wraps."""
    ar, ai = ss[j, i], ss[j + 1, i]
    br, bi = ss[j, i + 1], ss[j + 1, i + 1]
    u = F(1) - t
    power = u * (ar * ar + ai * ai) + t * (br * br + bi * bi)
    x, y = u * ar + t * br, u * ai + t * bi
    norm = x * x + y * y
    if norm == F(0):
        return power, math.sqrt(power), F(0)
    f = math.sqrt(power / norm)
    return power, f * x, f * y


@nb.njit(cache=True)
def _film(offset, intervals, base, cos, mu, tir, dx, dy, dz, nx, ny, nz, tx, ty, tz, e0, e1, e2, e3, e4, e5, ss):
    """Two-sided plate stack in flux-normalized tangential convention. H(p) on reflection
    keeps the tangential sign; the transmitted p follows the refracted direction."""
    a = math.acos(_min(F(1), abs(cos))) * F(2) / F(math.pi) * intervals
    j = min(int(a), intervals - 1)
    # Splitter normal points out of the coated face. Positive cos approaches it from glass.
    i = offset + int(base) + j + (intervals + 1 if cos > F(0) else 0)
    t = a - j
    # Above critical incidence no transmitted mode propagates. If this cell straddles
    # critical, use its glass-side overcritical endpoint rather than discard interpolated T.
    if tir and mu * math.sin(F(math.pi) * j / (F(2) * intervals)) < F(1):
        t = F(1)
    rs, ar, ai = _film_factor(0, i, t, ss)
    rp, br, bi = _film_factor(2, i, t, ss)
    ts, cr, ci = _film_factor(4, i, t, ss)
    tp, dr, di = _film_factor(6, i, t, ss)
    sx, sy, sz = _s_axis(dx, dy, dz, nx, ny, nz)
    px, py, pz = dy * sz - dz * sy, dz * sx - dx * sz, dx * sy - dy * sx
    esr, esi = _e_dot(e0, e1, e2, e3, e4, e5, sx, sy, sz)
    epr, epi = _e_dot(e0, e1, e2, e3, e4, e5, px, py, pz)
    es2, ep2 = esr * esr + esi * esi, epr * epr + epi * epi
    h = F(2) * (px * nx + py * ny + pz * nz)
    reflected = _e_out(ar * esr - ai * esi, ar * esi + ai * esr, sx, sy, sz,
                       br * epr - bi * epi, br * epi + bi * epr, px - h * nx, py - h * ny, pz - h * nz)
    qx, qy, qz = ty * sz - tz * sy, tz * sx - tx * sz, tx * sy - ty * sx
    passed = _e_out(cr * esr - ci * esi, cr * esi + ci * esr, sx, sy, sz,
                    dr * epr - di * epi, dr * epi + di * epr, qx, qy, qz)
    return ts * es2 + tp * ep2, rs * es2 + rp * ep2, passed, reflected


@nb.njit(cache=True)
def _profile(k, hx, hy, hz, sf, si, sa):
    """The power transmission of filter k's profile (I_PROF) at the hit point h, r from its axis in its own plane:
    gaussian exp(-2 r^2 / w^2), super_gaussian exp(-2 (r / w)^order), inverse_gaussian min(1, floor exp(2 r^2 / w^2))
    (w at PR_W, order or floor at PR_B), or a table's linear interpolation in r (its end values beyond its ends)."""
    lx, ly, _ = _local_point(k, hx, hy, hz, sf)
    r2 = lx * lx + ly * ly
    form = si[k, I_PROF]
    w = sf[k, PR_W]
    if form == 1:
        return math.exp(F(-2) * r2 / (w * w))
    if form == 2:
        return math.exp(F(-2) * math.pow(r2 / (w * w), F(0.5) * sf[k, PR_B]))
    if form == 3:
        return _min(F(1), sf[k, PR_B] * math.exp(_min(F(2) * r2 / (w * w), F(700))))
    n = si[k, I_NPROF]
    r = math.sqrt(r2)
    if r <= sa[k, 0]:
        return sa[k, n]
    for j in range(1, n):
        if r <= sa[k, j]:
            r0, r1 = sa[k, j - 1], sa[k, j]
            t0 = sa[k, n + j - 1]
            return t0 + (r - r0) / (r1 - r0) * (sa[k, n + j] - t0)
    return sa[k, 2 * n - 1]


@nb.njit(cache=True, inline="always")
def _interact_ray(k, t, px, py, pz, dx, dy, dz, n_med, power, opl, wi, path, ghost, pol, e0, e1, e2, e3, e4, e5,
                  multiplier, modulus, sf, si, sa, ntab, ss):
    """What object k (from _nearest_ray, at distance t) does to one ray. With `ghost`, the light a refracting surface
    reflects goes on as a child (status GHOST: a ghost ray); without, it is lost. With `pol`, the ray's field E
    (e0..e5, see the polarization section) goes through the surface and sets the powers where they depend on it;
    without, E is not looked at and every value is what it was before polarization existed. Returns, in this order:
    the status (CONTINUES, ESCAPED, ...); the new position (3), direction (3), index of the medium, power, optical path
    and path key; the reflected child of a split or a ghost: direction (3), power and path key (a phase surface's
    further orders are made by `orders`); what a detector or monitor records (local x, y and local direction, 5); flags for a ray met in
    the wrong medium and for total internal reflection; the evanescent orders at a phase surface (_diffract); the new
    field (6, E itself without `pol`) and the child's (6). Unused values are zero."""
    S = sf.shape[0]
    z = F(0)
    ein = (e0, e1, e2, e3, e4, e5)
    z6 = (z, z, z, z, z, z)
    if k < 0 or k >= S:
        return (ESCAPED if k < 0 else BLOCKED, px, py, pz, dx, dy, dz, n_med, power, opl, path,
                z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
    hx, hy, hz = px + t * dx, py + t * dy, pz + t * dz
    o = opl + n_med * t
    p = (path * multiplier + k + 1) % modulus
    kind = si[k, I_KIND]
    if sf[k, STOP_X] != F(0):
        lx, ly, _ = _local_point(k, hx, hy, hz, sf)
        if abs(lx) > sf[k, AP0] or abs(ly) > sf[k, AP1]:
            return (RING, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                    z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
    elif sf[k, STOPRAD] != F(0):
        lx, ly, _ = _local_point(k, hx, hy, hz, sf)
        lx *= sf[k, AP_COS]
        if math.sqrt(lx * lx + ly * ly) > sf[k, APRAD]:
            return (RING, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                    z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
    if kind == _EDGE:
        return (EDGE_STOP, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
    nx, ny, nz = _normal_world(k, hx, hy, hz, sf, si, sa)
    cos = dx * nx + dy * ny + dz * nz
    if kind == _DETECTOR or kind == _MONITOR:
        ux, uy, uz = _local(k, dx, dy, dz, sf)
        if kind == _DETECTOR and uz < F(0):
            return (FROM_BEHIND, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                    z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
        lx, ly, _ = _local_point(k, hx, hy, hz, sf)
        return (DETECTED if kind == _DETECTOR else MONITORED, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                z, z, z, z, 0, lx, ly, ux, uy, uz, False, False, 0) + ein + z6
    if kind == _IDEAL:
        lx, ly, _ = _local_point(k, hx, hy, hz, sf)
        ux, uy, uz = _local(k, dx, dy, dz, sf)
        f = sf[k, FOCAL]
        tx, ty = ux / abs(uz) - lx / f, uy / abs(uz) - ly / f
        tz = _sign(uz)
        norm = math.sqrt(tx * tx + ty * ty + tz * tz)
        wx, wy, wz = _world(k, tx / norm, ty / norm, tz / norm, sf)
        o = o - math.copysign(F(1), f) * (math.sqrt(f * f + (lx * lx + ly * ly)) - abs(f))
        eout = ein
        if pol:
            eout = _pol_turn(dx, dy, dz, wx, wy, wz, e0, e1, e2, e3, e4, e5)
        return (CONTINUES, hx, hy, hz, wx, wy, wz, n_med, power, o, p,
                z, z, z, z, 0, z, z, z, z, z, False, False, 0) + eout + z6
    if kind == _ABSORBER:
        return (ABSORBED, hx, hy, hz, dx, dy, dz, n_med, power, o, p,
                z, z, z, z, 0, z, z, z, z, z, False, False, 0) + ein + z6
    # Mirrors, splits and filters take their reflectance and transmittance at the ray's wavelength from the table, or
    # where it is a coating's curve that moves with the angle of incidence, from that curve at the ray's angle.
    if kind == _MIRROR or kind == _SPLIT or kind == _FILTER:
        refl, trans = ntab[k, wi, NT_REFL], ntab[k, wi, NT_TRANS]
        if si[k, I_NSPEC] > 0 or si[k, I_NSPEC + 1] > 0:
            sin2 = n_med * n_med * _max(F(1) - cos * cos, F(0))
            if si[k, I_NSPEC] > 0:
                refl = _spectral(k, 0, ntab[k, wi, NT_WL], sin2, sf, si, ss)
            if si[k, I_NSPEC + 1] > 0:
                trans = _spectral(k, 1, ntab[k, wi, NT_WL], sin2, sf, si, ss)
        shade = F(1)
        if kind == _FILTER and si[k, I_PROF] > 0:  # a graded filter: its profile at the hit times its transmittance
            shade = _profile(k, hx, hy, hz, sf, si, sa)
            trans = trans * shade
        # Plate coatings specify the total R and T, so Snell changes direction here without
        # applying another bare-interface loss. The reflected child stays in the incident medium.
        tx, ty, tz, nt = dx, dy, dz, n_med
        wrong = False
        plate = ntab[k, wi, 0] != ntab[k, wi, 1]
        if plate:
            n1, nt = ntab[k, wi, 0], ntab[k, wi, 1]
            if cos < F(0):
                n1, nt = nt, n1
            wrong = abs(n_med - n1) > F(1e-4)
            mu = n1 / nt
            cosi = abs(cos)
            sin2 = mu * mu * _max(F(0), F(1) - cosi * cosi)
            sign = F(-1) if cos > F(0) else F(1)
            film = si[k, I_SP] >= 2
            tir = sin2 > F(1) or (film and sin2 == F(1))
            if not tir:
                g = sign * (mu * cosi - math.sqrt(F(1) - sin2))
                tx, ty, tz = mu * dx + g * nx, mu * dy + g * ny, mu * dz + g * nz
                norm = math.sqrt(tx * tx + ty * ty + tz * tz)
                tx, ty, tz = tx / norm, ty / norm, tz / norm
            if film:
                trans, refl, passed, reflected = _film(
                    si[k, I_SPEC_OFFSET], si[k, I_SP], ntab[k, wi, NT_FILM], cos, mu, tir, dx, dy, dz, nx, ny, nz,
                    tx, ty, tz, e0, e1, e2, e3, e4, e5, ss)
                rx, ry, rz = dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz
                if tir:
                    return (CONTINUES, hx, hy, hz, rx, ry, rz, n_med, power * refl, o, p,
                            z, z, z, z, 0, z, z, z, z, z, wrong, True, 0) + reflected + z6
                return (SPLIT, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p, rx, ry, rz, power * refl,
                        (p * multiplier + multiplier - 1) % modulus, z, z, z, z, z, wrong, False, 0) + passed + reflected
            if tir:
                eout = ein
                if pol:
                    eout = _pol_tir(sign * nx, sign * ny, sign * nz, dx, dy, dz, cosi, mu, sin2,
                                    e0, e1, e2, e3, e4, e5)
                return (CONTINUES, hx, hy, hz, dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz,
                        n_med, power, o, p, z, z, z, z, 0, z, z, z, z, z, wrong, True, 0) + eout + z6
        if si[k, I_SP] > 0:  # s and p apart: these are the s light's, and the p light's come alike
            refl_p, trans_p = ntab[k, wi, NT_REFL_P], ntab[k, wi, NT_TRANS_P]
            if si[k, I_NSPEC_P] > 0 or si[k, I_NSPEC_P + 1] > 0:
                sin2 = n_med * n_med * _max(F(1) - cos * cos, F(0))
                if si[k, I_NSPEC_P] > 0:
                    refl_p = _spectral(k, 2, ntab[k, wi, NT_WL], sin2, sf, si, ss)
                if si[k, I_NSPEC_P + 1] > 0:
                    trans_p = _spectral(k, 3, ntab[k, wi, NT_WL], sin2, sf, si, ss)
            if kind == _FILTER and si[k, I_PROF] > 0:
                trans_p = trans_p * shade
            if pol:
                trans, refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5 = _pol_coating(
                    k, kind, dx, dy, dz, nx, ny, nz, refl, trans, refl_p, trans_p, e0, e1, e2, e3, e4, e5, sf)
                rdx, rdy, rdz = dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz
                if kind == _MIRROR:
                    return (CONTINUES, hx, hy, hz, rdx, rdy, rdz, n_med, power * refl, o, p,
                            z, z, z, z, 0, z, z, z, z, z, wrong, False, 0) + (g0, g1, g2, g3, g4, g5) + z6
                if plate:
                    f0, f1, f2, f3, f4, f5 = _pol_turn(dx, dy, dz, tx, ty, tz, f0, f1, f2, f3, f4, f5)
                if kind == _SPLIT:
                    return (SPLIT, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p, rdx, rdy, rdz, power * refl,
                            (p * multiplier + multiplier - 1) % modulus, z, z, z, z, z, wrong, False, 0) + \
                        (f0, f1, f2, f3, f4, f5) + (g0, g1, g2, g3, g4, g5)
                return (CONTINUES, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p,
                        z, z, z, z, 0, z, z, z, z, z, wrong, False, 0) + (f0, f1, f2, f3, f4, f5) + z6
            # a ray of no field (unpolarized light): the mean of s and p
            refl, trans = F(0.5) * (refl + refl_p), F(0.5) * (trans + trans_p)
        if kind == _MIRROR:
            eout = ein
            if pol:
                eout = _pol_reflect(nx, ny, nz, F(-1), z, e0, e1, e2, e3, e4, e5)
            return (CONTINUES, hx, hy, hz, dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz, n_med,
                    power * refl, o, p, z, z, z, z, 0, z, z, z, z, z, wrong, False, 0) + eout + z6
        if plate and pol:
            ein = _pol_turn(dx, dy, dz, tx, ty, tz, e0, e1, e2, e3, e4, e5)
        if kind == _SPLIT:
            echild = z6
            if pol:  # r = sqrt(R) exp(i phase): i for a lossless splitter (POL_C, POL_S: the phase's cos and sin)
                echild = _pol_reflect(nx, ny, nz, sf[k, POL_C], sf[k, POL_S], e0, e1, e2, e3, e4, e5)
            return (SPLIT, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p,
                    dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz, power * refl,
                    (p * multiplier + multiplier - 1) % modulus, z, z, z, z, z, wrong, False, 0) + ein + echild
        # a filter passes its transmittance on; the rest is absorbed
        return (CONTINUES, hx, hy, hz, tx, ty, tz, nt, power * trans, o, p,
                z, z, z, z, 0, z, z, z, z, z, wrong, False, 0) + ein + z6
    # Polarization elements: only in a polarized scene (scene.Scene.polarized), whose rays all carry a field. Without
    # one (a ray of no field), they act as on unpolarized light: a polarizer passes Tmax (1 + Tmin / Tmax) / 2, a
    # waveplate everything, a polarizing beamsplitter the unpolarized shares of the index table.
    if kind == _POLARIZER or kind == _WAVEPLATE or kind == _FARADAY:
        trans = ntab[k, wi, NT_TRANS]
        eout = ein
        if pol:
            share, f0, f1, f2, f3, f4, f5 = _pol_element(k, kind, dx, dy, dz, ntab[k, wi, NT_WL],
                                                         e0, e1, e2, e3, e4, e5, sf)
            trans = trans * share
            eout = (f0, f1, f2, f3, f4, f5)
        elif kind == _POLARIZER:
            trans = trans * F(0.5) * (F(1) + sf[k, POL_X])
        return (CONTINUES, hx, hy, hz, dx, dy, dz, n_med, power * trans, o, p,
                z, z, z, z, 0, z, z, z, z, z, False, False, 0) + eout + z6
    if kind == _PBS:
        trans, refl = ntab[k, wi, NT_TRANS], ntab[k, wi, NT_REFL]
        eout, echild = ein, z6
        if pol:
            trans, refl, f0, f1, f2, f3, f4, f5, g0, g1, g2, g3, g4, g5 = _pol_pbs(
                k, dx, dy, dz, nx, ny, nz, e0, e1, e2, e3, e4, e5, sf)
            eout, echild = (f0, f1, f2, f3, f4, f5), (g0, g1, g2, g3, g4, g5)
        return (SPLIT, hx, hy, hz, dx, dy, dz, n_med, power * trans, o, p,
                dx - F(2) * cos * nx, dy - F(2) * cos * ny, dz - F(2) * cos * nz, power * refl,
                (p * multiplier + multiplier - 1) % modulus, z, z, z, z, z, False, False, 0) + eout + echild
    if kind == _PHASE or kind == _PHASE_R:
        out = _diffract(k, hx, hy, hz, dx, dy, dz, n_med, power, o, p, wi, multiplier, modulus, pol,
                        e0, e1, e2, e3, e4, e5, sf, si, sa, ntab)
        eout = ein
        if pol:
            eout = _pol_order(k, dx, dy, dz, out[4], out[5], out[6], e0, e1, e2, e3, e4, e5, sf, si)
        return out + eout + z6
    # refract
    n_before, n_after = ntab[k, wi, 0], ntab[k, wi, 1]
    forward = cos > F(0)
    n1 = n_before if forward else n_after
    n2 = n_after if forward else n_before
    wrong = abs(n_med - n1) > F(1e-4)
    sgn = F(-1) if forward else F(1)  # the normal facing the incoming ray
    mx, my, mz = sgn * nx, sgn * ny, sgn * nz
    cosi = abs(cos)
    mu = n1 / n2
    sin2 = mu * mu * (F(1) - cosi * cosi)
    n_new = n_med
    tir = sin2 > F(1)
    out_power = power
    eout = ein
    if tir:
        ox, oy, oz = dx + F(2) * cosi * mx, dy + F(2) * cosi * my, dz + F(2) * cosi * mz
        if pol:
            eout = _pol_tir(mx, my, mz, dx, dy, dz, cosi, mu, sin2, e0, e1, e2, e3, e4, e5)
    else:
        cost = math.sqrt(_max(F(1) - sin2, F(0)))  # cosine of the angle of refraction
        g = mu * cosi - cost
        ox, oy, oz = mu * dx + g * mx, mu * dy + g * my, mu * dz + g * mz
        n_new = n2
        echild = z6
        if pol:
            norm = math.sqrt(ox * ox + oy * oy + oz * oz)
            (out_power, child_power, f0, f1, f2, f3, f4, f5,
             g0, g1, g2, g3, g4, g5) = _pol_refract(mx, my, mz, dx, dy, dz, ox / norm, oy / norm, oz / norm, cosi,
                                                    cost, mu, ntab[k, wi, 2], ghost, power, e0, e1, e2, e3, e4, e5)
            eout, echild = (f0, f1, f2, f3, f4, f5), (g0, g1, g2, g3, g4, g5)
        else:
            refl = _reflectance(cosi, cost, mu, ntab[k, wi, 2])
            out_power = power * (F(1) - refl)
            child_power = power * refl
        if ghost and child_power > F(0):
            norm = math.sqrt(ox * ox + oy * oy + oz * oz)
            return (GHOST, hx, hy, hz, ox / norm, oy / norm, oz / norm, n_new, out_power, o, p,
                    dx + F(2) * cosi * mx, dy + F(2) * cosi * my, dz + F(2) * cosi * mz, child_power,
                    (p * multiplier + multiplier - 2) % modulus, z, z, z, z, z, wrong, tir, 0) + eout + echild
    norm = math.sqrt(ox * ox + oy * oy + oz * oz)
    return (CONTINUES, hx, hy, hz, ox / norm, oy / norm, oz / norm, n_new, out_power, o, p,
            z, z, z, z, 0, z, z, z, z, z, wrong, tir, 0) + eout + z6


# The per-ray physics, in an order where each function comes after those it calls: the frozen cuda.py compiled these from this
# same source for the GPU.
PHYSICS = ("_max", "_min", "_local", "_local_point", "_world", "_touches", "_inside", "_asphere_terms", "_toroid_terms",
           "_asphere_f", "_sag_reach", "_aperture_chord",
           "_asphere_span", "_profile_range", "_asphere_slope", "_asphere_bisect", "_asphere_fine", "_asphere_bracket",
           "_asphere_on", "_asphere_first", "_asphere_after", "_toroid_root", "_asphere_root", "_surface",
           "_disc_span", "_span", "_edge", "_body_local", "_convex_span", "_block",
           "_try", "_nearest_ray", "_slab", "_nearest_indexed", "_normal_world", "_sign", "_reflectance", "_spectral", "_phase",
           "_e_dot", "_e_out", "_s_axis", "_fresnel", "_tir", "_pol_refract", "_pol_tir", "_pol_reflect", "_pol_turn",
           "_eff_col", "_order_path", "_blaze", "_blaze_scale", "_bragg", "_sp", "_efficiency", "_diffract", "_pol_order",
           "_order", "_pol_axes", "_pol_element", "_pol_pbs", "_pol_coating", "_film_factor", "_film", "_profile", "_interact_ray")


# ------------------------------------------------------------------------------------------- CPU entry points

# Held around every call of a parallel=True kernel, these and wave.field._field_sum and wave.power._pair_kernel:
# Numba's workqueue threading layer aborts the process when two Python threads launch parallel code at once (the MCP
# server runs each tool call in a worker thread, the viewer serves requests in threads). Kernels never call one
# another through Python, so the lock is never nested; re-entrant all the same. Results do not depend on it.
PARALLEL = threading.RLock()


@nb.njit(parallel=True, cache=True)
def nearest(pos, dirs, geo, n_surfaces, n_bodies, eps, cull, SF, SI, SA, SP, BF, XF, XI, XO, n_nodes, scratch,
            best_t, best_k, clipped, hit_scratch, coincident, gorder):
    """The nearest object each ray meets in its own scene (geo): best_t (inf for none), best_k (-1 for none, a
    surface index, or S + the body index, S being the padded surface count) and, per surface, whether the ray
    passes just outside its aperture before that hit. A scene with a spatial index (n_nodes > 0, pack_index) is
    searched through it when culling is on, else every object is tested in turn: the same result either way."""
    n, S = pos.shape[0], SF.shape[1]
    # Fixed runs preserve reproducibility across worker counts. Each run starts
    # with an ordinary search. Small batches retain one work item per ray.
    width = 32 if n >= 1024 else 1
    for run in nb.prange((n + width - 1) // width):
        hint, previous = -1, -1
        start = np.int64(run) * width
        for i in range(start, min(start + width, n)):
            g = geo[i]
            clipping = gorder.size > 0 and gorder[i] == 0
            clip = scratch[nb.get_thread_id()]
            hits = hit_scratch[nb.get_thread_id()]
            for k in range(hits.size):
                hits[k] = _INF
            if cull and n_nodes[g] > 0:
                bt, bk = _nearest_indexed(pos[i, 0], pos[i, 1], pos[i, 2], dirs[i, 0], dirs[i, 1], dirs[i, 2],
                                          n_surfaces[g], n_bodies[g], eps, SF[g], SI[g], SA[g], SP[g], BF[g], XF[g],
                                          XI[g], XO[g], n_nodes[g], clip, hits, hint if previous == g else -1, clipping)
                hint, previous = bk, g
            else:
                bt, bk = _nearest_ray(pos[i, 0], pos[i, 1], pos[i, 2], dirs[i, 0], dirs[i, 1], dirs[i, 2], n_surfaces[g],
                                      n_bodies[g], eps, cull, SF[g], SI[g], SA[g], SP[g], BF[g], clip, hits)
            # A monitor consumes a bounce. Another hit within the self-intersection tolerance would be skipped
            # on the next bounce. Only a tie at the final nearest hit matters, regardless of traversal order.
            if hits.size:
                coincident[i] = -1
                if bk >= 0:
                    monitor = bk < S and SI[g, bk, I_KIND] == _MONITOR
                    for k in range(hits.size):
                        if k != bk and hits[k] <= bt + eps and (monitor or (k < S and SI[g, k, I_KIND] == _MONITOR)):
                            coincident[i] = k
                            break
            if clipping:
                for k in range(S):
                    clipped[i, k] = clip[k] < bt
            best_t[i], best_k[i] = bt, bk


@nb.njit(parallel=True, cache=True)
def interact(pos, dirs, geo, best_t, best_k, n_med, power, opl, wi, path, ghost, multiplier, modulus, SF, SI, SA, NTAB,
             SS, new_pos, new_dir, new_n, new_power, new_opl, new_path, status,
             child_dir, child_power, child_path, rec, wrong, tir, lost):
    """What the object each ray met does to it (_interact_ray for every ray): the ray's new state, a status code
    (CONTINUES, ESCAPED, ...), the reflected child of a split or a ghost (where `ghost` lets the ray make one; a phase
    surface's further orders come from `orders`), the local position and direction a detector or monitor records (rec), flags for
    a ray met in the wrong medium and for total internal reflection, and the evanescent orders at a phase surface."""
    n = pos.shape[0]
    z = F(0)
    for i in nb.prange(n):
        g = geo[i]
        (st, new_pos[i, 0], new_pos[i, 1], new_pos[i, 2], new_dir[i, 0], new_dir[i, 1], new_dir[i, 2], new_n[i],
         new_power[i], new_opl[i], new_path[i], cx, cy, cz, cp, cpath, r0, r1, r2, r3, r4, wrong[i],
         tir[i], lost[i], _, _, _, _, _, _, _, _, _, _, _, _) = _interact_ray(
            best_k[i], best_t[i], pos[i, 0], pos[i, 1], pos[i, 2], dirs[i, 0], dirs[i, 1], dirs[i, 2], n_med[i],
            power[i], opl[i], wi[i], path[i], ghost[i], False, z, z, z, z, z, z, multiplier, modulus, SF[g], SI[g],
            SA[g], NTAB[g], SS[g])
        status[i] = st
        if st == SPLIT or st == GHOST or st == DIFFRACTED:  # the child and the record are written only where there is one
            child_dir[i, 0], child_dir[i, 1], child_dir[i, 2], child_power[i], child_path[i] = cx, cy, cz, cp, cpath
        elif st == DETECTED or st == MONITORED:
            rec[i, 0], rec[i, 1], rec[i, 2], rec[i, 3], rec[i, 4] = r0, r1, r2, r3, r4


@nb.njit(parallel=True, cache=True)
def interact_pol(pos, dirs, geo, best_t, best_k, n_med, power, opl, wi, path, ghost, multiplier, modulus, SF, SI, SA,
                 NTAB, SS, efield, new_pos, new_dir, new_n, new_power, new_opl, new_path, status,
                 child_dir, child_power, child_path, rec, wrong, tir, lost, new_field, child_field):
    """interact with each ray's field (efield, (n, 6): the polarization section) carried through _interact_ray: the
    field going on (new_field) and the child's (child_field, written where there is a child). A ray whose field is
    zero is not tracked and is traced as by interact."""
    n = pos.shape[0]
    for i in nb.prange(n):
        g = geo[i]
        e0, e1, e2, e3, e4, e5 = efield[i, 0], efield[i, 1], efield[i, 2], efield[i, 3], efield[i, 4], efield[i, 5]
        tracked = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 > F(0)
        (st, new_pos[i, 0], new_pos[i, 1], new_pos[i, 2], new_dir[i, 0], new_dir[i, 1], new_dir[i, 2], new_n[i],
         new_power[i], new_opl[i], new_path[i], cx, cy, cz, cp, cpath, r0, r1, r2, r3, r4, wrong[i],
         tir[i], lost[i], new_field[i, 0], new_field[i, 1], new_field[i, 2], new_field[i, 3], new_field[i, 4],
         new_field[i, 5], f0, f1, f2, f3, f4, f5) = _interact_ray(
            best_k[i], best_t[i], pos[i, 0], pos[i, 1], pos[i, 2], dirs[i, 0], dirs[i, 1], dirs[i, 2], n_med[i],
            power[i], opl[i], wi[i], path[i], ghost[i], tracked, e0, e1, e2, e3, e4, e5, multiplier, modulus, SF[g],
            SI[g], SA[g], NTAB[g], SS[g])
        status[i] = st
        if st == SPLIT or st == GHOST or st == DIFFRACTED:
            child_dir[i, 0], child_dir[i, 1], child_dir[i, 2], child_power[i], child_path[i] = cx, cy, cz, cp, cpath
            child_field[i, 0], child_field[i, 1], child_field[i, 2] = f0, f1, f2
            child_field[i, 3], child_field[i, 4], child_field[i, 5] = f3, f4, f5
        elif st == DETECTED or st == MONITORED:
            rec[i, 0], rec[i, 1], rec[i, 2], rec[i, 3], rec[i, 4] = r0, r1, r2, r3, r4


@nb.njit(parallel=True, cache=True)
def orders(rows, pos, dirs, geo, best_t, best_k, n_med, power, opl, wi, path, multiplier, modulus, SF, SI, SA, NTAB,
           efield, pol, out_flag, out_dir, out_power, out_opl, out_path, out_field):
    """The orders of a phase surface that the ray met by each of `rows` (rays that `interact` left DIFFRACTED or with
    an evanescent order) does not go on in (_order): per row and order slot j < NORD_MAX a flag (0: none, the order
    the ray goes on in, or past the surface's I_NORD; 1: a child; 2: evanescent), and the child's direction, power,
    optical path, path key and, with `pol` (efield (n, 6) then, else unused), field. A row whose field is zero is
    traced as without."""
    z = F(0)
    for r in nb.prange(rows.shape[0]):
        i = rows[r]
        g, k, t = geo[i], best_k[i], best_t[i]
        dx, dy, dz = dirs[i, 0], dirs[i, 1], dirs[i, 2]
        hx, hy, hz = pos[i, 0] + t * dx, pos[i, 1] + t * dy, pos[i, 2] + t * dz
        o = opl[i] + n_med[i] * t
        p = (path[i] * multiplier + k + 1) % modulus
        e0, e1, e2, e3, e4, e5 = z, z, z, z, z, z
        if pol:
            e0, e1, e2, e3, e4, e5 = efield[i, 0], efield[i, 1], efield[i, 2], efield[i, 3], efield[i, 4], efield[i, 5]
        tracked = pol and e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 > F(0)
        for j in range(NORD_MAX):
            out_flag[r, j] = 0
            if j >= SI[g, k, I_NORD]:
                continue
            (out_flag[r, j], out_dir[r, j, 0], out_dir[r, j, 1], out_dir[r, j, 2], out_power[r, j], out_opl[r, j],
             out_path[r, j], out_field[r, j, 0], out_field[r, j, 1], out_field[r, j, 2], out_field[r, j, 3],
             out_field[r, j, 4], out_field[r, j, 5]) = _order(
                k, j, hx, hy, hz, dx, dy, dz, n_med[i], power[i], o, p, wi[i], multiplier, modulus, tracked,
                e0, e1, e2, e3, e4, e5, SF[g], SI[g], SA[g], NTAB[g])


@nb.njit(cache=True, inline="always")
def _carry_one(i, v, d_in, d_out, reflected, out):
    vx, vy, vz = v[i, 0], v[i, 1], v[i, 2]
    if reflected:
        mx, my, mz = d_out[i, 0] - d_in[i, 0], d_out[i, 1] - d_in[i, 1], d_out[i, 2] - d_in[i, 2]
        mm = mx * mx + my * my + mz * mz
        if mm > F(0):
            s = F(2) * (vx * mx + vy * my + vz * mz) / mm
            vx, vy, vz = vx - s * mx, vy - s * my, vz - s * mz
    else:
        s = vx * d_out[i, 0] + vy * d_out[i, 1] + vz * d_out[i, 2]
        vx, vy, vz = vx - s * d_out[i, 0], vy - s * d_out[i, 1], vz - s * d_out[i, 2]
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if norm > F(0):
        out[i, 0], out[i, 1], out[i, 2] = vx / norm, vy / norm, vz / norm
    else:
        out[i, 0], out[i, 1], out[i, 2] = v[i, 0], v[i, 1], v[i, 2]


@nb.njit(parallel=True, cache=True)
def carry(v, d_in, d_out, reflected, out):
    """Unit vectors v (n, 3), square to rays of direction d_in, carried to their new direction d_out (trace._carry):
    mirrored in the plane of reflection where the ray reflected (its normal is along d_out - d_in), else made square
    to d_out, and normalised. Not physics of the trace itself: what the field's phase needs of a reflection."""
    for i in nb.prange(v.shape[0]):
        _carry_one(i, v, d_in, d_out, reflected[i], out)


@nb.njit(parallel=True, cache=True)
def turn(n_refl, v, d_in, d_out, status, best_k, geo, tir, SI, out_refl, out):
    """What a bounce does to each ray's reflection count and carried launch axis (trace._turns): a mirror or a
    reflecting phase surface that let the ray go on, or total internal reflection, reflected it (count + 1, the axis
    mirrored in the plane that takes the old direction to the new); otherwise the axis is made square to the new
    direction (carry)."""
    S = SI.shape[1]
    for i in nb.prange(v.shape[0]):
        k = best_k[i]
        turned = tir[i] or (k >= 0 and k < S and (status[i] == CONTINUES or status[i] == DIFFRACTED)
                            and (SI[geo[i], k, I_KIND] == _MIRROR or SI[geo[i], k, I_KIND] == _PHASE_R))
        out_refl[i] = n_refl[i] + (1 if turned else 0)
        _carry_one(i, v, d_in, d_out, turned, out)


# ------------------------------------------------------------------------------------------- bookkeeping
# What trace._trace_batch does with a bounce's rays between `nearest` and `interact` and the next bounce: the counts and
# powers per surface and body, the segments, the children and the rays that go on. Host bookkeeping, not physics (not
# in PHYSICS): serial loops that allocate their outputs, each written to give what the NumPy it replaces gave, bit for
# bit: the same rows in the same order, every power summed per bounce from zero in row order (as np.bincount does) and
# then added to its total, the same float operations (trace.COMPILED_BOOKKEEPING False runs that NumPy).


@nb.njit(cache=True)
def focus_neighbours(t, ray_id, path, ent, ent_geo, ent_role, gorder):
    """Match the four offsets to the direct rays at this bounce. Ghosts never carry beamlets.

    As in a stable sort followed by a left search, use the first neighbour of each role
    for every occurrence of the same (scene, launch, path). Different scenes in a batch
    can use the same launch and path numbers.
    """
    main = np.empty(t.size, dtype=np.int64)
    count = 0
    slots = {}
    for i in range(t.size):
        if gorder[i] == 0 and ent_role[ent[i]] == 0 and math.isfinite(t[i]):
            main[count] = i
            slots[ent_geo[ent[i]], ray_id[i], path[i]] = count
            count += 1
    nbr = np.full((count, 4), -1, dtype=np.int64)
    for i in range(t.size):
        role = ent_role[ent[i]]
        if role:
            key = (ent_geo[ent[i]], ray_id[i], path[i])
            if key not in slots:
                continue
            j = slots[key]
            if nbr[j, role - 1] < 0:
                nbr[j, role - 1] = i
    found = np.empty(count, dtype=np.bool_)
    for j in range(count):
        i = main[j]
        slot = slots[ent_geo[ent[i]], ray_id[i], path[i]] if len(slots) < count else j
        found[j] = True
        for k in range(4):
            nbr[j, k] = nbr[slot, k]
            if nbr[j, k] < 0:
                found[j] = False
    return main[:count], nbr, found


@nb.njit(cache=True)
def _add(total, part):
    for a in range(total.shape[0]):
        for b in range(total.shape[1]):
            total[a, b] += part[a, b]


@nb.njit(cache=True)
def clip_reduce(clipped, a, ent, gorder, power, geo, best_k, prisms, solid, n_clip, w_clip, first):
    """Rows a .. a + m of a bounce's rays x surfaces clipping matrix (clipped, from nearest) reduced to what a trace
    keeps of it, so that no event of it is held: per entry and surface the rays (n_clip) and power (w_clip) passing
    just outside its aperture, each added in row then surface order (as bincount over the events in that order), and
    each row's first such surface (first: -1 where none so far). Of the light itself only (gorder 0). With `prisms`, a
    ray that meets a face of a prism (solid[g, k], the prism surface k of scene g belongs to, else -1) passes just
    outside none of that prism's other faces: they are the same glass's other sides. Returns the events kept."""
    m, S = clipped.shape
    kept = 0
    for r in range(m):
        i = a + r
        if gorder[i] != 0:
            continue
        g, k = geo[i], best_k[i]
        met = solid[g, k] if prisms and k >= 0 and k < S else -1
        e = ent[i]
        for c in range(S):
            if not clipped[r, c] or (met >= 0 and solid[g, c] == met):
                continue
            n_clip[e, c] += 1
            w_clip[e, c] += power[i]
            if first[i] < 0:
                first[i] = c
            kept += 1
    return kept


@nb.njit(cache=True)
def tally(ent, best_k, power, status, gorder, ghosts, ent_role, wrong, tir,
          n_hits, n_wrong, n_stopped, n_behind, w_stopped, w_hit, w_behind,
          body_rays, body_power, escaped, tirs):
    """A bounce's counts, added to the totals (per entry and surface, body or entry): rays and power stopped by each
    body, escaping, stopped by an aperture's ring, meeting each surface (hits, from behind), met in the wrong medium,
    totally reflected (what passes just outside each aperture: clip_reduce). Of the light itself only: where `ghosts`,
    rays of gorder > 0 count nowhere. Returns the rows of the light itself that escaped in an entry of role 0, the
    rows a detector or monitor recorded (of the light itself, then of ghost rays) and how many rays of the light
    itself a body stopped."""
    n = ent.shape[0]
    E, S = n_hits.shape
    escape = np.empty(n, dtype=np.int64)
    seen = np.empty(n, dtype=np.int64)
    ghost_seen = np.empty(n, dtype=np.int64)
    n_escape, n_seen, n_ghost, n_stop = 0, 0, 0, 0
    stop = np.zeros(body_power.shape)
    p_ring, p_hit, p_behind = np.zeros((E, S)), np.zeros((E, S)), np.zeros((E, S))
    n_hit, n_ring, n_back = 0, 0, 0
    for i in range(n):
        e, k = ent[i], best_k[i]
        prim = not ghosts or gorder[i] == 0
        st = status[i]
        if st == DETECTED or st == MONITORED:
            if prim:
                seen[n_seen] = i
                n_seen += 1
            else:
                ghost_seen[n_ghost] = i
                n_ghost += 1
        if not prim:
            continue
        if k >= S:
            body_rays[e, k - S] += 1
            stop[e, k - S] += power[i]
            n_stop += 1
        elif k < 0:
            escaped[e] += 1
            if ent_role[e] == 0:
                escape[n_escape] = i
                n_escape += 1
        else:
            n_hit += 1
            if st == RING:
                n_stopped[e, k] += 1
                p_ring[e, k] += power[i]
                n_ring += 1
            else:
                n_hits[e, k] += 1
                p_hit[e, k] += power[i]
                if st == FROM_BEHIND:
                    n_behind[e, k] += 1
                    p_behind[e, k] += power[i]
                    n_back += 1
            if wrong[i]:  # only a ray that met a surface can be in the wrong medium or totally reflected
                n_wrong[e, k] += 1
            if tir[i]:
                tirs[e] += 1
    if n_stop:
        _add(body_power, stop)
    if n_hit:
        if n_ring:
            _add(w_stopped, p_ring)
        _add(w_hit, p_hit)
        if n_back:
            _add(w_behind, p_behind)
    return escape[:n_escape], seen[:n_seen], ghost_seen[:n_ghost], n_stop


@nb.njit(cache=True)
def segments(ent, ray_id, wl, gorder, pos, dirs, best_t, best_k, new_pos, status, opl, n_med, power, first_clip, clipping,
             S, efield, pol, recorded, chief, chief_keys, escape_length, bounce, report, compact):
    """The segments of a bounce, as trace's record gives them: of the rays stopped by a body, then those that
    escaped, then those that met a surface, each in row order, of the entries `recorded` (with `chief`, only rays whose
    entry * 2^32 + ray id is in the sorted chief_keys). Columns: entry, start, end, ray id, surface (-2 a body, -1
    none), wavelength, bounce, body (-1 none), ghost order, status at the end, optical path, index and power at the
    start, the first surface passed just outside of (first_clip per row, read where `clipping`; -1 none) and, with
    `pol`, the field (efield as (n, 6) floats). S: the padded surface count. With compact, ghosts follow
    the direct rays in the first nine columns only, in the same three groups and row order."""
    n = ent.shape[0]
    group = np.empty(n, dtype=np.int8)
    counts = np.zeros(6, dtype=np.int64)
    for i in range(n):
        group[i] = -1
        if not recorded[ent[i]] or (report and gorder[i] != 0):
            continue
        if chief:
            key = ent[i] * (1 << 32) + ray_id[i]
            at = np.searchsorted(chief_keys, key)
            if at >= chief_keys.shape[0] or chief_keys[at] != key:
                continue
        k = best_k[i]
        g = 0 if k >= S else (1 if k < 0 else 2)
        if compact and gorder[i] != 0:
            g += 3
        group[i] = g
        counts[g] += 1
    direct = counts[0] + counts[1] + counts[2]
    m = direct + counts[3] + counts[4] + counts[5]
    start = np.array([0, counts[0], counts[0] + counts[1], direct, direct + counts[3], direct + counts[3] + counts[4]])
    rows = np.empty(m, dtype=np.int64)
    for i in range(n):
        g = group[i]
        if g >= 0:
            rows[start[g]] = i
            start[g] += 1
    s_ent, s_ray, s_surf, s_bounce = (np.empty(m, dtype=np.int64), np.empty(m, dtype=np.int64),
                                      np.empty(m, dtype=np.int64), np.empty(m, dtype=np.int64))
    s_body, s_order = np.empty(m, dtype=np.int64), np.empty(m, dtype=np.int64)
    s_start, s_end = np.empty((m, 3)), np.empty((m, 3))
    s_wl, s_opl, s_n, s_power = np.empty(m), np.empty(direct), np.empty(direct), np.empty(direct)
    s_code, s_clip = np.empty(direct, dtype=np.int8), np.empty(direct, dtype=np.int32)
    s_field = np.empty((direct if pol else 0, 6))
    for r in range(m):
        i = rows[r]
        k = best_k[i]
        s_ent[r], s_ray[r], s_wl[r], s_bounce[r], s_order[r] = ent[i], ray_id[i], wl[i], bounce, gorder[i]
        for c in range(3):
            s_start[r, c] = pos[i, c]
        if k >= S:
            for c in range(3):
                s_end[r, c] = pos[i, c] + best_t[i] * dirs[i, c]
            s_surf[r], s_body[r], code = -2, k - S, BLOCKED
        elif k < 0:
            for c in range(3):
                s_end[r, c] = pos[i, c] + dirs[i, c] * escape_length
            s_surf[r], s_body[r], code = -1, -1, ESCAPED
        else:
            for c in range(3):
                s_end[r, c] = new_pos[i, c]
            s_surf[r], s_body[r], code = k, -1, status[i]
        if r >= direct:
            continue
        s_opl[r], s_n[r], s_power[r], s_code[r] = opl[i], n_med[i], power[i], code
        s_clip[r] = first_clip[i] if clipping else -1
        if pol:
            for c in range(6):
                s_field[r, c] = efield[i, c]
    return (s_ent, s_start, s_end, s_ray, s_surf, s_wl, s_bounce, s_body, s_order, s_code, s_opl, s_n, s_power, s_clip,
            s_field)


@nb.njit(cache=True)
def offspring(status, phased, best_k, last, S, ent, power, cmin, child_power, child_path, drows, oflag, opow, opath):
    """After interact (and orders): which rays go on (keep: CONTINUES, MONITORED, SPLIT, GHOST, and DIFFRACTED where
    `phased`), how many, the surface each ray met last (best_k where it met one of the S surfaces, else last), and the
    children before any is dropped: a split's or a ghost's (rows in order), then a phase surface's further orders (rows
    of `drows` in order, then order slot), each with its parent row, order slot, source (-1 interact's child, else
    r * NORD_MAX + j in the orders arrays), path key and whether its power exceeds cmin of its entry times its
    parent's (made)."""
    n = status.shape[0]
    keep = np.empty(n, dtype=np.bool_)
    new_last = np.empty(n, dtype=np.int64)
    n_keep, n_kids = 0, 0
    for i in range(n):
        st, k = status[i], best_k[i]
        keep[i] = st == CONTINUES or st == MONITORED or st == SPLIT or st == GHOST or (phased and st == DIFFRACTED)
        if keep[i]:
            n_keep += 1
        if st == SPLIT or st == GHOST:
            n_kids += 1
        new_last[i] = k if k >= 0 and k < S else last[i]
    for r in range(drows.shape[0]):
        for j in range(NORD_MAX):
            if oflag[r, j] == 1:
                n_kids += 1
    par, slot, src = np.empty(n_kids, dtype=np.int64), np.zeros(n_kids, dtype=np.int64), np.empty(n_kids, dtype=np.int64)
    c_path, made = np.empty(n_kids, dtype=np.int64), np.empty(n_kids, dtype=np.bool_)
    c = 0
    for i in range(n):
        if status[i] == SPLIT or status[i] == GHOST:
            par[c], src[c], c_path[c] = i, -1, child_path[i]
            made[c] = child_power[i] > cmin[ent[i]] * power[i]
            c += 1
    for r in range(drows.shape[0]):
        for j in range(NORD_MAX):
            if oflag[r, j] == 1:
                i = drows[r]
                par[c], slot[c], src[c], c_path[c] = i, j, r * NORD_MAX + j, opath[r, j]
                made[c] = opow[r, j] > cmin[ent[i]] * power[i]
                c += 1
    return keep, n_keep, new_last, par, slot, src, c_path, made


@nb.njit(cache=True)
def _child_order(kids, par, slot, src, best_k):
    """The children `kids` (indices into offspring's lists, in their order) sorted by the surface their parent met,
    then parent row, then order slot, stably: the order np.lexsort((slot, par, best_k[par])) gives. offspring lists
    interact's children (src < 0, slot 0) by row, then the orders' by row and slot: two runs already in (row, slot)
    order, merged (a tie keeps interact's child first, as a stable sort does), then counted out by surface."""
    nk = kids.shape[0]
    b = 0
    while b < nk and src[kids[b]] < 0:
        b += 1
    merged = np.empty(nk, dtype=np.int64)
    a, end_a, c = 0, b, 0
    while a < end_a or b < nk:
        if b >= nk or (a < end_a and (par[kids[a]] < par[kids[b]]
                                      or (par[kids[a]] == par[kids[b]] and slot[kids[a]] <= slot[kids[b]]))):
            merged[c] = kids[a]
            a += 1
        else:
            merged[c] = kids[b]
            b += 1
        c += 1
    top = 0
    for c in range(nk):
        top = max(top, best_k[par[merged[c]]] + 1)
    start = np.zeros(top + 1, dtype=np.int64)
    for c in range(nk):
        start[best_k[par[merged[c]]] + 1] += 1
    for k in range(top):
        start[k + 1] += start[k]
    out = np.empty(nk, dtype=np.int64)
    for c in range(nk):
        k = best_k[par[merged[c]]]
        out[start[k]] = merged[c]
        start[k] += 1
    return out


@nb.njit(cache=True)
def _take(a, rows, extra=0):
    """a[rows] (rows of a 1 or 2 dimensional array) with `extra` more rows left unset at the end."""
    out = np.empty((rows.shape[0] + extra,) + a.shape[1:], dtype=a.dtype)
    for r in range(rows.shape[0]):
        out[r] = a[rows[r]]
    return out


@nb.njit(cache=True)
def regroup(keep, n_keep, par, slot, src, made, best_k, status, via_base, pol, E,
            new_pos, new_dir, new_power, new_opl, new_n, new_path, new_last, new_field,
            wl, wi, n_med, ray_id, ent, via, gorder, pcopy,
            child_dir, child_power, child_path, child_field, odir, opow, oopl, opath, ofield):
    """The rays of the next bounce: those kept (in row order, their new state), then the children that were made
    (offspring's, `made`), in surface order, then their parents' order, then by order slot. A child takes its parent's
    position after the bounce, wavelength, medium, ray id, entry, last surface and copy, and its own direction, power,
    optical path, path key and field (from interact's child where src < 0, else from orders' slot src); a ghost child
    (status GHOST) one more ghost order and its reflection surface packed into via (trace.ghost_via; via_base is
    2^VIA_BITS). Fields (pol) as (n, 6) floats. Returns the new arrays, each entry's ray count, and the children's
    parent rows and statuses in their new order."""
    kids = _child_order(np.nonzero(made)[0], par, slot, src, best_k)
    n_kids = kids.shape[0]
    rows = np.empty(n_keep + n_kids, dtype=np.int64)  # the row each new ray comes from: kept, then the parents
    rows[:n_keep] = np.nonzero(keep)[0]
    o_par, o_status = np.empty(n_kids, dtype=np.int64), np.empty(n_kids, dtype=np.int8)
    for c in range(n_kids):
        i = par[kids[c]]
        rows[n_keep + c] = i
        o_par[c] = i
        o_status[c] = status[i] if src[kids[c]] < 0 else DIFFRACTED
    # What a child takes from its parent's row: as a kept ray does.
    o_pos, o_wl, o_wi, o_ray, o_ent, o_last = (_take(new_pos, rows), _take(wl, rows), _take(wi, rows),
                                               _take(ray_id, rows), _take(ent, rows), _take(new_last, rows))
    o_copy = _take(pcopy, rows) if pol else pcopy[:0]
    # What a kept ray has after the bounce, then each child's own.
    head = rows[:n_keep]
    o_dir, o_power, o_opl, o_path = (_take(new_dir, head, n_kids), _take(new_power, head, n_kids),
                                     _take(new_opl, head, n_kids), _take(new_path, head, n_kids))
    o_n, o_via, o_gorder = _take(new_n, head, n_kids), _take(via, head, n_kids), _take(gorder, head, n_kids)
    o_field = _take(new_field, head, n_kids) if pol else new_field[:0]
    for c in range(n_kids):
        q, r = kids[c], n_keep + c
        i, s = par[q], src[q]
        o_n[r] = n_med[i]
        if s < 0:
            for d in range(3):
                o_dir[r, d] = child_dir[i, d]
            o_power[r], o_opl[r], o_path[r] = child_power[i], new_opl[i], child_path[i]
            if pol:
                for d in range(6):
                    o_field[r, d] = child_field[i, d]
        else:
            a, j = s // NORD_MAX, s % NORD_MAX
            for d in range(3):
                o_dir[r, d] = odir[a, j, d]
            o_power[r], o_opl[r], o_path[r] = opow[a, j], oopl[a, j], opath[a, j]
            if pol:
                for d in range(6):
                    o_field[r, d] = ofield[a, j, d]
        order, v = gorder[i], via[i]
        if o_status[c] == GHOST:
            if order < 2:
                k = best_k[i]
                mark = (k + 1) if (k + 1) < via_base else 0
                v = v + mark * (1 if order == 0 else via_base)
            order += 1
        o_via[r], o_gorder[r] = v, order
    per_entry = np.zeros(E, dtype=np.int64)
    for r in range(o_ent.shape[0]):
        per_entry[o_ent[r]] += 1
    return (o_pos, o_dir, o_wl, o_wi, o_power, o_opl, o_n, o_ray, o_path, o_ent, o_via, o_gorder, o_last, o_field,
            o_copy, per_entry, o_par, o_status)


# The packing (packing.py), re-exported. Imported last: packing.py imports the column layout above from here, so
# either module may be imported first.
from .packing import (  # noqa: E402, F401
    _bound_r2,
    _fraction,
    _near_extent,
    _sag_bound,
    eff_column,
    index_table,
    pack_geometry,
    pack_index,
    pack_spectra,
    phase_coefficients,
    phase_degree,
    split_phase,
    stack,
)
