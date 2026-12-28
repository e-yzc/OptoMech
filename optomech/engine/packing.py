"""A scene as the flat arrays the compiled kernels (kernels.py) read: pure NumPy, nothing compiled here.

`pack_geometry` gives one scene's surface floats and ints, asphere and phase terms, polygon corners, hardware bodies
and the samples of spectra that move with the angle of incidence (`pack_spectra`); `index_table` gives, per surface
and wavelength, the indices on both sides, a coating's reflectance, the fractions a mirror, split or filter reflects
and transmits, and a phase surface's order efficiencies; `stack` puts several scenes' arrays into one batch with a
leading scene axis. The column layout these fill (O, R0, ..., NF; I_KIND, ..., NI; B_C, ..., NB; NT_REFL, ...) is
defined in kernels.py, next to the physics that reads it: Numba freezes those constants into the compiled code and
caches it against kernels.py alone, so they must stay in that file. kernels.py
re-exports every name here.

A copy made by scene.derive (the perturbed copies of a tolerance analysis) names the Nominal it was made from, in its
traced surfaces (scene.DerivedSurfaces). Packing then starts from the nominal, with results equal bit for bit to
packing the copy from scratch:
- `pack_geometry` takes the nominal's surface arrays and writes only the pose columns (origin and frame) of each row,
  from the copy's own surfaces by the same expressions. Every other column is a function of the surface's other
  fields, and each row is checked first (`_derived_from`): every field but the pose must be the very object it was
  when the nominal was packed (an identity check: the fields are immutable values), else the copy is packed from
  scratch. Bodies are packed as always (`_pack_bodies`).
- `index_table` reads no pose: a copy's table is the nominal's at the same wavelengths, made once.
- `pack_index` refits a tree made for an earlier copy of the same counts (`_refit`): the same nodes and object lists,
  each node's box the box around its objects' boxes, computed as pack_index computes them. The kernels' search
  (kernels._nearest_indexed) is exact for any tree whose boxes hold their objects' boxes: it skips a node only where
  the ray up to its nearest hit so far misses the node's box, which then holds nothing that could be hit or passed
  just outside before that distance, and every object it does not skip goes through _try, which keeps the nearer
  hit, the lower index on a tie, whatever the order. A refitted tree holds that by construction (min and max are
  exact), so it finds the same hits and clips as the copy's own tree; where its split would be the same, its arrays
  are the same too.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from ..mechanics import ConvexShape, frame
from ..parts.materials import refractive_index


def split_phase(deg: float) -> tuple[float, float]:
    """cos and sin of a plain splitter's reflection phase (scene.Surface.split_phase_deg), exact at quarter turns
    (90 deg gives (0, 1): the i of a lossless splitter, bit for bit)."""
    if deg % 90 == 0:
        q = int(deg // 90) % 4
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[q]
    a = math.radians(deg)
    return math.cos(a), math.sin(a)


def _near_extent(s) -> float:
    """Distance from the axis within which a ray can hit the surface or count as passing near it (clipped)."""
    ap = s.aperture
    if s.stop_size is not None:
        return 2 * math.hypot(*s.stop_size)
    if ap is None:
        return 2 * max(s.aperture_radius, s.stop_radius) / s.aperture_cos
    if ap.shape == "polygon":
        return 2 * max(math.hypot(*p) for p in ap.points)
    if ap.shape == "rectangle":
        return 2 * math.hypot(*ap.size)
    if ap.shape == "ellipse":
        return 2 * max(ap.size)
    return 2 * ap.size[-1]


def _sag_bound(s, r: float) -> float:
    """An upper bound on |z| of the hittable part of the surface within distance r of its axis. It holds for a
    cylinder too: there the sag is that of the profile at |x| <= r. A toroid adds its sweep's circle at |y| <= r, as
    kernels._sag_reach does."""
    c, k1 = s.curvature, 1 + s.conic
    if c == 0:
        z = 0.0
    elif 1 - k1 * c * c * r * r > 0:
        z = abs(c) * r * r / (1 + math.sqrt(1 - k1 * c * c * r * r))
    else:  # only the half of a closed conic up to its equator is hit (k1 > 0 here)
        z = (1 + 1e-6) / (abs(c) * k1)
    z += sum(abs(a) * r ** (2 * i + 4) for i, a in enumerate(s.asphere))
    if s.curvature_y is not None and r > 0:
        cy = abs(s.curvature_y)
        kap = min(cy / (1 - cy * z) if cy * z < 1 else math.inf, 1 / r)
        z += kap * r * r / (1 + math.sqrt(max(1 - kap * kap * r * r, 0.0)))
    return z * (1 + 1e-6) + 1e-6


def _bound_r2(radius: float) -> float:
    return (radius * (1 + 1e-9) + 1e-6) ** 2


def phase_degree(s) -> int:
    """The degree of a phase surface's polynomial phase (0 without one)."""
    return max([i + j for i, j, _ in s.phase_terms] + [0])


def phase_coefficients(s) -> list[float]:
    """A phase surface's polynomial phase as _phase reads it: the coefficient of x^i y^j (rad / mm^(i + j)) for
    i = 0..N and, within each, j = 0..N - i (N its degree); empty for any other surface."""
    if not getattr(s, "phase_terms", ()):
        return []
    n = phase_degree(s)
    out = [0.0] * ((n + 1) * (n + 2) // 2)
    for i, j, c in s.phase_terms:
        out[i * (n + 1) - i * (i - 1) // 2 + j] += c
    return out


def profile_samples(s) -> list[float]:
    """A graded filter's table profile as _profile reads it from the asphere array: its radii, then its
    transmission; empty for any other surface."""
    p = getattr(s, "profile", None)
    if p is None or p.form != "table":
        return []
    return [*p.r_mm, *p.t]


def pack_geometry(surfaces, bodies):
    """One scene as arrays for the kernels: surface floats and ints, asphere terms, polygon corners, body floats, and
    the samples of spectra that move with the angle of incidence (pack_spectra). The surfaces of a copy made by
    scene.derive are packed from its nominal's (see the module)."""
    nominal = _derived_from(surfaces)
    if nominal is not None:
        sf0, si, sa, sp, ss = nominal.cache["pack"]
        sf = sf0.copy()
        S = len(surfaces)
        if S:  # the pose columns, as _pack_surfaces writes them row by row
            sf[:, O:O + 3] = np.array([s.origin for s in surfaces], dtype=float)
            sf[:, R0:R0 + 9] = np.array([s.frame for s in surfaces], dtype=float).transpose(0, 2, 1).reshape(S, 9)
        posed = sf.view(_Posed)
        posed.nominal = nominal
        return posed, si.copy(), sa.copy(), sp.copy(), _pack_bodies(bodies, surfaces), ss.copy()
    sf, si, sa, sp, ss = _pack_surfaces(surfaces)
    return sf, si, sa, sp, _pack_bodies(bodies, surfaces), ss


class _Posed(np.ndarray):
    """The surface floats of a copy packed from its nominal (pack_geometry), naming the Nominal: pack_index refits
    the tree of an earlier copy for it."""
    nominal = None


# Every field of a surface but its pose (origin, frame), as pack_geometry checks a copy's rows: filled on first use.
_REST: list = []


def _rest(d: dict) -> tuple:
    if not _REST:
        from dataclasses import fields

        from ..scene import Surface

        _REST.append(operator.itemgetter(*[f.name for f in fields(Surface) if f.name not in ("origin", "frame")]))
    return _REST[0](d)


def _derived_from(surfaces):
    """The Nominal (scene.derive) a surface list may be packed from, or None. The nominal's surfaces are packed on
    first use, and each field of each of them but the pose is kept; a copy's list qualifies where it has as many
    surfaces and each has those very objects (checked once a list, `verdict`)."""
    nominal = getattr(surfaces, "nominal", None)
    if nominal is None:
        return None
    if surfaces.verdict is None:
        if "pack" not in nominal.cache:
            plain = list(nominal.surfaces)
            nominal.cache["rest"] = [_rest(s.__dict__) for s in plain]
            nominal.cache["pack"] = _pack_surfaces(plain)
        rest = nominal.cache["rest"]
        surfaces.verdict = len(surfaces) == len(rest) and all(
            all(map(operator.is_, _rest(s.__dict__), r)) for s, r in zip(surfaces, rest))
    return nominal if surfaces.verdict else None


def _pack_surfaces(surfaces):
    """pack_geometry's surface arrays: (sf, si, sa, sp, ss)."""
    S = len(surfaces)
    phases = [phase_coefficients(s) for s in surfaces]
    tables = [profile_samples(s) for s in surfaces]
    na = max([len(s.asphere) for s in surfaces] + [len(p) for p in phases] + [len(t) for t in tables] + [1])
    npoly = max([len(s.aperture.points) for s in surfaces if s.aperture is not None and s.aperture.shape == "polygon"]
                + [1])
    sf, si = np.zeros((S, NF)), np.zeros((S, NI), dtype=np.int64)
    sa, sp = np.zeros((S, na)), np.zeros((S, npoly, 2))
    for k, s in enumerate(surfaces):
        sf[k, O:O + 3] = s.origin
        sf[k, R0:R0 + 9] = np.array(s.frame, dtype=float).T.ravel()
        sf[k, C], sf[k, K1] = s.curvature, 1 + s.conic
        sf[k, WY] = 0.0 if s.cylinder else 1.0
        if s.curvature_y is not None:  # a toroid (kernels._toroid_terms): its profile swept on a circle
            si[k, I_TOR], sf[k, CY] = 1, s.curvature_y
        sf[k, APRAD], sf[k, STOPRAD] = s.aperture_radius, s.stop_radius
        if s.stop_size is not None:
            sf[k, STOP_X], sf[k, STOP_Y] = s.stop_size
        sf[k, AP_COS] = s.aperture_cos
        if s.edge_span is not None:
            sf[k, EDGE_X], sf[k, EDGE_Y] = s.edge_slope
            sf[k, EDGE0], sf[k, EDGE1] = s.edge_span
        # Kept for reference only: the kernels read reflectance and transmittance per wavelength from the index
        # table (index_table). A spectral one (scene.Spectrum) is nan here.
        sf[k, REFL] = s.reflectance if isinstance(s.reflectance, (int, float)) else np.nan
        sf[k, TRANS] = s.transmittance if isinstance(s.transmittance, (int, float)) else np.nan
        sf[k, FOCAL] = s.focal_length
        si[k, I_KIND] = KIND[s.kind]
        si[k, I_SHAPE] = SHAPE[None if s.aperture is None else s.aperture.shape]
        if s.aperture is not None:
            if s.aperture.size:
                sf[k, AP0], sf[k, AP1] = s.aperture.size[0], s.aperture.size[-1]
            if s.aperture.shape == "polygon":
                si[k, I_NPOLY] = len(s.aperture.points)
                sp[k, :len(s.aperture.points)] = s.aperture.points
        si[k, I_NASPH] = len(s.asphere)
        sa[k, :len(s.asphere)] = s.asphere
        if s.kind in ("phase", "phase_mirror"):
            sf[k, PH_M:PH_M + len(s.orders)] = s.orders
            si[k, I_NORD] = len(s.orders)
            if s.blaze_tan is not None:
                si[k, I_BLAZE] = 1
                sf[k, BL_TAN] = s.blaze_tan
                sf[k, BL_S], sf[k, BL_P] = s.blaze_peaks
            if s.bragg is not None:  # an acousto-optic cell (kernels._bragg)
                si[k, I_BLAZE] = BRAGG
                sf[k, BR_L], sf[k, BR_ETA], sf[k, BR_N] = s.bragg
            sf[k, PH_WL0] = 0.0 if s.design_wavelength_nm is None else s.design_wavelength_nm * 1e-6
            sf[k, PH_VORTEX] = s.phase_vortex
            sf[k, PH_AXICON] = s.phase_axicon
            si[k, I_NPHASE] = phase_degree(s) + 1 if s.phase_terms else 0
            sa[k, :len(phases[k])] = phases[k]
        if s.profile is not None:  # a graded filter (kernels._profile): a table's samples where a phase's would be
            si[k, I_PROF] = PROFILE[s.profile.form]
            sf[k, PR_W], sf[k, PR_B] = s.profile.radius, s.profile.second
            si[k, I_NPROF] = len(s.profile.r_mm)
            sa[k, :len(tables[k])] = tables[k]
        if s.kind in ("polarizer", "waveplate"):
            a = math.radians(s.pol_axis_deg)
            sf[k, POL_C], sf[k, POL_S] = math.cos(a), math.sin(a)
            if s.kind == "polarizer":
                sf[k, POL_X] = 1.0 / s.extinction_ratio
            else:
                sf[k, POL_X] = (s.waveplate_order + s.retardance_waves) * s.design_wavelength_nm * 1e-6
        if s.kind == "faraday":
            a = math.radians(s.rotation_deg)
            sf[k, POL_C], sf[k, POL_S] = math.cos(a), math.sin(a)
        if s.kind == "split":  # its reflection's phase against its transmission: exactly i at 90 deg
            sf[k, POL_C], sf[k, POL_S] = split_phase(s.split_phase_deg)
        if s.sp_coated:  # s and p apart: the reflected p amplitude's phase against the s one's (1, 0 at 0 deg)
            si[k, I_SP] = 1
            sf[k, SP_C], sf[k, SP_S] = split_phase(s.sp_phase_deg)
        if s.film is not None:
            si[k, I_SP] = s.film.intervals  # >= 2 distinguishes a complex table from ordinary s/p spectra
        if s.kind == "pbs":
            from ..scene import pbs_shares

            sf[k, PBS_TS:PBS_RP + 1] = pbs_shares(s.extinction_ratio, s.reflected_extinction_ratio)
        if s.kind == "edge":
            z0, z1 = s.edge_span
            extent = max(abs(z0), abs(z1)) + s.aperture_radius * math.hypot(*s.edge_slope)
            sf[k, BR2] = _bound_r2(math.hypot(s.aperture_radius, extent))
        else:
            r = _near_extent(s)
            sf[k, BR2] = _bound_r2(math.hypot(r, _sag_bound(s, r)))
    cols, ss = pack_spectra(surfaces, si)
    sf[:, SPEC:SPEC + 4], sf[:, SPEC_P:SPEC_P + 4] = cols[:, :4], cols[:, 4:]
    return sf, si, sa, sp, ss


def _pack_bodies(bodies, surfaces) -> np.ndarray:
    """pack_geometry's body floats."""
    max_planes = max((len(b.planes) for b in bodies if isinstance(b, ConvexShape)), default=0)
    bf = np.zeros((len(bodies), NB + (1 + 4 * max_planes if max_planes else 0)))
    for j, b in enumerate(bodies):
        bf[j, B_C:B_C + 3] = b.center
        axes = frame(b)
        bf[j, B_AX:B_AX + 9] = np.ravel(axes)
        bf[j, B_H:B_H + 3] = b.size[0] / 2, b.size[1] / 2, b.size[2] / 2
        bf[j, B_ROUND] = float(b.round)
        bf[j, B_BORE] = b.bore_radius
        bf[j, B_BOREZ] = sum((b.anchor[i] - b.center[i]) * axes[2][i] for i in range(3))
        bf[j, B_BOREEND] = np.nan if b.bore_end is None else b.bore_end
        bf[j, B_BR2] = _bound_r2(math.sqrt(sum((h / 2) ** 2 for h in b.size)))
        if isinstance(b, ConvexShape):
            count = len(b.planes)
            bf[j, NB] = count
            bf[j, NB + 1:NB + 1 + 4 * count] = np.ravel(b.planes)
        front = getattr(b, "front_surface", None)
        if front is not None:
            matches = [k for k, s in enumerate(surfaces) if s.name == front]
            if len(matches) != 1:
                from ..scene import SceneError

                raise SceneError(f"blocker '{b.owner}': front surface '{front}' must exist and be unique")
            bf[j, B_FRONT] = matches[0] + 1
    return bf


# The spatial index (pack_index): a scene of fewer objects (surfaces and bodies) gets none, and its rays test every
# object in turn; a leaf holds at most INDEX_LEAF objects. Both measured.
INDEX_MIN_OBJECTS = 8
INDEX_LEAF = 1


def _grown(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A box grown as _bound_r2 grows a radius, so that rounding in the kernels cannot make a ray miss it while it
    meets what it holds."""
    return lo - (1e-9 * np.abs(lo) + 1e-6), hi + (1e-9 * np.abs(hi) + 1e-6)


def pack_index(sf: np.ndarray, bf: np.ndarray, min_objects: int | None = None, leaf: int | None = None):
    """A scene's spatial index for _nearest_indexed: node floats (nodes, NX), node ints (nodes, NXI) and the object
    list, objects numbered as there (surface k, then body j as n_surfaces + j). Empty below `min_objects` objects
    (INDEX_MIN_OBJECTS): the kernels then test every object.

    Each object's box: a surface's is that of its bounding sphere (which holds everything it can hit or clip); a body's
    is where the box of its bounding sphere and the box around the body itself (round: its cylinder) overlap. Both
    are grown a little (_grown). Nodes split their objects in two at the median of their centres along the axis
    where the centres spread most, down to `leaf` (INDEX_LEAF) objects, and are written depth first."""
    min_objects = INDEX_MIN_OBJECTS if min_objects is None else min_objects
    leaf = INDEX_LEAF if leaf is None else leaf
    nominal = getattr(sf, "nominal", None)
    sf, bf = np.asarray(sf), np.asarray(bf)
    n_s, n_b = sf.shape[0], bf.shape[0]
    n = n_s + n_b
    if n < max(min_objects, 1):
        return np.zeros((0, NX)), np.zeros((0, NXI), dtype=np.int64), np.zeros(0, dtype=np.int64)
    lo, hi = _object_boxes(sf, bf)
    if nominal is None or not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        return _tree(lo, hi, leaf)
    key = ("tree", n_s, n_b, leaf)
    tree = nominal.cache.get(key)
    if tree is None:  # the first copy of these counts: its own tree, kept for the next ones to refit
        out = _tree(lo, hi, leaf)
        nominal.cache[key] = (out[1], out[2], *_levels(out[1]))
        return out
    nodes_i, order, leaves, firsts, levels = tree
    return _refit(lo, hi, order, leaves, firsts, levels), nodes_i.copy(), order.copy()


def _object_boxes(sf: np.ndarray, bf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each object's box for pack_index (see there), grown (_grown): lo and hi, (objects, 3)."""
    n_s, n_b = sf.shape[0], bf.shape[0]
    n = n_s + n_b
    lo, hi = np.empty((n, 3)), np.empty((n, 3))
    r = np.sqrt(sf[:, BR2])[:, None]
    lo[:n_s], hi[:n_s] = sf[:, O:O + 3] - r, sf[:, O:O + 3] + r
    if n_b:
        c = bf[:, B_C:B_C + 3]
        rb = np.sqrt(bf[:, B_BR2])[:, None]
        half = bf[:, B_H:B_H + 3].copy()
        rnd = bf[:, B_ROUND] != 0
        half[rnd, 1] = half[rnd, 0]
        axes = np.abs(bf[:, B_AX:B_AX + 9].reshape(n_b, 3, 3))  # axis a, world component i
        ext = np.einsum("ba,bai->bi", half, axes)
        lo[n_s:], hi[n_s:] = np.maximum(c - rb, c - ext), np.minimum(c + rb, c + ext)
    return _grown(lo, hi)


def _tree(lo: np.ndarray, hi: np.ndarray, leaf: int):
    """pack_index's tree over these object boxes: node floats, node ints, object list."""
    n = lo.shape[0]
    # Plain Python from here: a scene has tens of objects, and a search packs a scene for every trial.
    box = np.concatenate([lo, hi], 1).tolist()
    mid = ((lo + hi) / 2).tolist()
    nodes_f: list[list[float]] = []
    nodes_i: list[list[int]] = []
    order: list[int] = []

    def build(objs: list[int]) -> list[float]:
        me = len(nodes_f)
        nodes_f.append([])
        nodes_i.append([len(order), 0, 0])
        if len(objs) <= leaf:
            nodes_i[me][X_COUNT] = len(objs)
            order.extend(objs)
            cols = list(zip(*(box[o] for o in objs)))
            out = [min(c) for c in cols[:3]] + [max(c) for c in cols[3:]]
        else:
            spread = [max(c) - min(c) for c in zip(*(mid[o] for o in objs))]
            axis = spread.index(max(spread))
            objs = sorted(objs, key=lambda o: (mid[o][axis], o))
            a, b = build(objs[:len(objs) // 2]), build(objs[len(objs) // 2:])
            out = [min(a[i], b[i]) for i in range(3)] + [max(a[i], b[i]) for i in range(3, 6)]
        nodes_f[me] = out
        nodes_i[me][X_SKIP] = len(nodes_f)
        return out

    build(list(range(n)))
    return np.array(nodes_f), np.array(nodes_i, dtype=np.int64), np.array(order, dtype=np.int64)


def _levels(nodes_i: np.ndarray):
    """A tree's shape for _refit: its leaves and where each one's objects start in the object list (in that order),
    and its inner nodes level by level, deepest first, each level as (nodes, first children, second children). A
    node's first child follows it; its second starts where the first's subtree ends (X_SKIP)."""
    N = nodes_i.shape[0]
    depth = np.zeros(N, dtype=np.int64)
    inner: list[tuple[int, int, int]] = []
    for me in range(N):
        if nodes_i[me, X_COUNT] == 0:
            a = me + 1
            b = int(nodes_i[a, X_SKIP])
            depth[a] = depth[b] = depth[me] + 1
            inner.append((me, a, b))
    leaves = np.flatnonzero(nodes_i[:, X_COUNT] > 0)
    firsts = nodes_i[leaves, X_FIRST]
    by_depth: dict[int, list[tuple[int, int, int]]] = {}
    for t in inner:
        by_depth.setdefault(int(depth[t[0]]), []).append(t)
    levels = [tuple(np.array(c, dtype=np.int64) for c in zip(*by_depth[d])) for d in sorted(by_depth, reverse=True)]
    return leaves, firsts, levels


def _refit(lo: np.ndarray, hi: np.ndarray, order: np.ndarray, leaves: np.ndarray, firsts: np.ndarray,
           levels) -> np.ndarray:
    """The node floats of a tree (_levels) over new object boxes: a leaf's box around its objects' boxes, an inner
    node's around its two children's, by exact min and max, as _tree computes them."""
    out = np.empty((len(leaves) + sum(len(lv[0]) for lv in levels), NX))
    out[leaves, X_LO:X_LO + 3] = np.minimum.reduceat(lo[order], firsts, axis=0)
    out[leaves, X_HI:X_HI + 3] = np.maximum.reduceat(hi[order], firsts, axis=0)
    for me, a, b in levels:
        out[me, X_LO:X_LO + 3] = np.minimum(out[a, X_LO:X_LO + 3], out[b, X_LO:X_LO + 3])
        out[me, X_HI:X_HI + 3] = np.maximum(out[a, X_HI:X_HI + 3], out[b, X_HI:X_HI + 3])
    return out


def eff_column(j: int) -> int:
    """The index-table column of a phase surface's traced order j (_eff_col)."""
    return NT_EFF1 + j if j < 2 else NT_EFFX + j - 2


def _fraction(value, wl: np.ndarray, surface) -> np.ndarray:
    """A reflectance or transmittance at these wavelengths: a plain number as it is, a spectrum (scene.Spectrum)
    evaluated, refused (SceneError naming the element) at a wavelength outside its table."""
    if isinstance(value, (int, float)):
        return np.full(len(wl), float(value))
    try:
        return value.at(wl)
    except ValueError as e:
        from ..scene import SceneError

        raise SceneError(f"element '{surface.element}': {e}") from None


def index_table(surfaces, wavelengths_nm: np.ndarray) -> np.ndarray:
    """Per surface and wavelength: (surface, wavelength, NTAB_COLS). For a refracting surface the indices on both
    sides and the reflectance of an anti-reflection coating, BARE outside its band or without one; for a mirror,
    split or filter its reflectance and transmittance (a split without a transmittance passes 1 - reflectance), of s
    and of p light apart where its coating treats them apart (Surface.sp_coated); for a phase surface the efficiencies of its orders. Every surface: the wavelength in mm (NT_WL). A copy made by
    scene.derive takes its nominal's table at these wavelengths, made once (it reads no pose)."""
    nominal = _derived_from(surfaces)
    if nominal is not None:
        wl = np.asarray(wavelengths_nm, dtype=float)
        key = ("ntab", wl.shape, wl.tobytes())
        if key not in nominal.cache:
            table = index_table(list(surfaces), wl)
            table.flags.writeable = False
            nominal.cache[key] = table
        return nominal.cache[key]
    W = len(wavelengths_nm)
    ntab = np.ones((len(surfaces), max(W, 1), NTAB_COLS))
    ntab[:, :, 2] = BARE
    wl = np.asarray(wavelengths_nm, dtype=float)
    wl_um = wl / 1000
    ntab[:, :W, NT_WL] = wl * 1e-6
    for k, s in enumerate(surfaces):
        if s.kind in ("phase", "phase_mirror") and W:
            for j, eff in enumerate(s.efficiencies):
                if eff is not None:  # None: a blazed grating's order, whose efficiency its facet sets
                    ntab[k, :W, eff_column(j)] = _fraction(eff, wl, s)
            if s.blaze_material is not None:
                ntab[k, :W, NT_FACET] = refractive_index(s.blaze_material, wl_um)
        if s.kind in ("mirror", "split", "filter", "polarizer", "waveplate", "faraday", "pbs") and W:
            refl = _fraction(s.reflectance, wl, s)
            ntab[k, :W, NT_REFL] = refl
            ntab[k, :W, NT_TRANS] = 1.0 - refl if s.transmittance is None else _fraction(s.transmittance, wl, s)
            if s.sp_coated:  # those are the s light's; the p light's
                refl = _fraction(s.reflectance_p, wl, s)
                ntab[k, :W, NT_REFL_P] = refl
                ntab[k, :W, NT_TRANS_P] = 1.0 - refl if s.transmittance_p is None else \
                    _fraction(s.transmittance_p, wl, s)
        # The coated face of a physical plate splits or absorbs and refracts at the same hit.
        if s.film is not None and W:
            # The scene builder has checked that each launched wavelength is in the table.
            offsets = {nm: i * 2 * (s.film.intervals + 1) for i, nm in enumerate(s.film.wavelengths)}
            ntab[k, :W, NT_FILM] = [offsets.get(nm, 0) for nm in wl]
        if W and (s.kind == "refract" or (s.kind in ("split", "filter") and
                                         (s.material_before != "air" or s.material_after != "air"))):
            ntab[k, :W, 0] = refractive_index(s.material_before, wl_um)
            ntab[k, :W, 1] = refractive_index(s.material_after, wl_um)
            if s.coating_reflectance is not None:
                band = s.coating_band_nm
                inside = np.ones(W, dtype=bool) if band is None else (wl >= band[0]) & (wl <= band[1])
                ntab[k, :W, 2] = np.where(inside, s.coating_reflectance, BARE)
    return ntab


def pack_spectra(surfaces, si: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The spectra of mirrors, splits and filters that move with the angle of incidence (scene.Spectrum with an
    n_eff), for _spectral: their samples (8, M): per fraction j (0 reflectance, 1 transmittance; 2 and 3 those of
    p light where the coating treats s and p apart, Surface.sp_coated, 0 and 1 then being of s light) the wavelengths
    in mm (row 2 j, increasing) and the values (row 2 j + 1), linear between them and held beyond (Spectrum.samples).
    Each coated surface starts at I_SPEC_OFFSET and takes only the width of its longest curve.
    Sets I_NSPEC + j (I_NSPEC_P + j - 2) in si and returns the float columns from SPEC on (S, 4), then those from
    SPEC_P on (S, 4), as (S, 8). A split without a transmittance passes one minus its reflectance, at the same shifted
    wavelength. Every other fraction stays in the index table."""
    from ..scene import Spectrum

    rows: list[tuple[int, int, Spectrum, bool]] = []
    for k, s in enumerate(surfaces):
        if s.kind not in ("mirror", "split", "filter"):
            continue
        sides = [(s.reflectance, s.transmittance)]
        if s.sp_coated:
            sides.append((s.reflectance_p, s.transmittance_p))
        for side, (refl, trans) in enumerate(sides):
            if s.kind == "filter":
                refl = None  # an absorbing filter reflects nothing
            if trans is None and s.kind == "split":
                trans, complement = refl, True
            else:
                complement = False
            for j, x in enumerate((refl, trans)):
                if isinstance(x, Spectrum) and x.n_eff is not None:
                    rows.append((k, 2 * side + j, x, complement and j == 1))
    cols = np.zeros((len(surfaces), 8))
    samples = [(k, j, x, *x.samples()) for k, j, x, _ in rows]
    films = [(k, s.film) for k, s in enumerate(surfaces) if s.film is not None]
    widths = np.zeros(len(surfaces), dtype=np.int64)
    for k, _, _, nodes, _ in samples:
        widths[k] = max(widths[k], len(nodes))
    for k, film in films:
        widths[k] = len(film.coefficients) // 8
    si[:, I_SPEC_OFFSET] = np.cumsum(widths) - widths
    ss = np.zeros((8, max(1, int(widths.sum()))))
    for (k, j, x, nodes, values), (_, _, _, complement) in zip(samples, rows):
        assert x.n_eff is not None  # rows above keep only spectra with an n_eff
        n2 = x.n_eff ** 2
        cols[k, 2 * j] = 1.0 / n2
        cols[k, 2 * j + 1] = math.sqrt(1.0 - math.sin(math.radians(x.aoi_deg)) ** 2 / n2)
        start = si[k, I_SPEC_OFFSET]
        ss[2 * j, start:start + len(nodes)] = nodes * 1e-6
        ss[2 * j + 1, start:start + len(nodes)] = 1.0 - values if complement else values
        si[k, I_NSPEC + j if j < 2 else I_NSPEC_P + j - 2] = len(nodes)
    for k, film in films:
        data = np.asarray(film.coefficients).reshape(-1, 8)
        start = si[k, I_SPEC_OFFSET]
        ss[:, start:start + len(data)] = data.T
    return cols, ss


def stack(arrays: list[np.ndarray], fill: float = 0.0) -> np.ndarray:
    """Arrays of one kind from several scenes as one, with a leading scene axis, each padded to the largest."""
    shape = [max(a.shape[d] for a in arrays) for d in range(arrays[0].ndim)]
    out = np.full((len(arrays), *shape), fill, dtype=arrays[0].dtype)
    for g, a in enumerate(arrays):
        index: tuple[int | slice, ...] = (g, *[slice(0, n) for n in a.shape])
        out[index] = a
    return out


# The column layout, from kernels.py. Imported last: kernels.py imports this module at its own end to re-export it,
# so either module may be imported first (each finds the other's names defined by the time it asks for them).
from .kernels import (  # noqa: E402
    AP0,
    AP1,
    AP_COS,
    APRAD,
    B_AX,
    B_BORE,
    B_BOREEND,
    B_BOREZ,
    B_BR2,
    B_C,
    B_FRONT,
    B_H,
    B_ROUND,
    BARE,
    BL_P,
    BL_S,
    BL_TAN,
    BR2,
    BR_ETA,
    BR_L,
    BR_N,
    BRAGG,
    CY,
    EDGE0,
    EDGE1,
    EDGE_X,
    EDGE_Y,
    FOCAL,
    I_BLAZE,
    I_KIND,
    I_NASPH,
    I_NORD,
    I_NPHASE,
    I_NPOLY,
    I_NPROF,
    I_NSPEC,
    I_NSPEC_P,
    I_PROF,
    I_SHAPE,
    I_SP,
    I_SPEC_OFFSET,
    I_TOR,
    K1,
    KIND,
    NB,
    NF,
    NI,
    NT_EFF1,
    NT_EFFX,
    NT_FACET,
    NT_FILM,
    NT_REFL,
    NT_REFL_P,
    NT_TRANS,
    NT_TRANS_P,
    NT_WL,
    NTAB_COLS,
    NX,
    NXI,
    PBS_RP,
    PBS_TS,
    PH_AXICON,
    PH_M,
    PH_VORTEX,
    PH_WL0,
    POL_C,
    POL_S,
    POL_X,
    PR_B,
    PR_W,
    PROFILE,
    R0,
    REFL,
    SHAPE,
    SP_C,
    SP_S,
    SPEC,
    SPEC_P,
    STOP_X,
    STOP_Y,
    STOPRAD,
    TRANS,
    WY,
    X_COUNT,
    X_FIRST,
    X_HI,
    X_LO,
    X_SKIP,
    C,
    O,
)
