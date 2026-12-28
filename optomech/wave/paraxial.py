"""The paraxial fibre coupling: a Gaussian source's whole beam carried along its chief ray, overlapped with the fibre's
mode in closed form, times the Marechal factor of the rays' higher-order wavefront error. No traced field.

Proposed by the project's owner, 2026-12-10, to make a coupling cheap enough to judge many times in one
search: in place of the traced field (five traces of every ray, then the beamlet pair sums, and as many rays as
the field needs to be resolved), the beam size, wavefront curvature, offset and tilt the fibre sees.

How. Each Gaussian source's chief ray is traced with four neighbours offset in launch position and direction (one ray
each, `chief_scene`, all in one extra scene of the batch), which gives the chief ray's 4 x 4 transfer matrix to a
fibre face. The source's own beam (its 1/e^2 radius and wavefront curvature in its plane, launch.gaussian_beam) is one
Gaussian beamlet of that matrix: its complex curvature Q and centre at the face are exact to first order about the
chief ray, astigmatism of tilted optics included. The overlap of that one beamlet with the fibre's mode is
coupling.mode_overlaps on it: the size and curvature mismatch, the offset and the tilt at once.

What first order misses is the beam's higher-order aberration, which the rays of the trace itself carry: their
optical paths at the face, less the Taylor terms of degree 2 or less in their launch coordinates (the piston, tilt,
focus and astigmatism the beamlet already holds; aberration_waves), give an rms wavefront error sigma in waves,
power-weighted (a Gaussian source's rays carry its intensity). The
coupling is the beamlet's times |<exp(i 2 pi W)>|^2 over the rays (the overlap of the mode with itself less the
error W: exact for a beam matched to the mode but for W; Marechal's exp(-(2 pi sigma)^2) is its second order, and
reads far low where a coupling is still useful, 0.45 against 0.76 for spherical aberration of 0.45 wave rms). Above ROUGH_WAVES
the report says the number is rough: such a beam couples little, and the field gives its number.

Light of one source that reaches the face along several paths (a splitter's) adds as each path's coupling weighed by
its power: the paths do not interfere here (the field does that: `coupling: {model: field}`). Light whose path the
chief ray did not take (the chief ray stopped, or the beam cut so that its middle went another way) counts as not
coupled. A beam cut on its way (an aperture, a lens edge, a mount) couples, of the light that passes, about the share
T that passes: exactly so for a beam matched to the mode, whose cut part is the mode's own. T is the share of the
source's launch power whose rays arrive along the path (a uniform loss, a Fresnel reflection or a splitter's
reflectance, leaves it 1). The light that passes is taken to have the beam's shape otherwise: the diffraction of a cut
far from the mode's match is not resolved (the field does that).

Each hit at a fibre face gets: chief_source (its source's index, -1 for a source that is not Gaussian), chief_ok
(its path has a chief beam), chief_q and chief_p (the chief ray's position and direction cosines in the detector
plane), chief_Q (the beam's complex curvature there, 2 x 2), chief_passed (the share of its source's launch power
whose rays arrive along its path: below 1 where the beam was cut on its way), chief_rho (the ray's launch sample:
its position or direction in the source's launch plane, on the unit disk), chief_group (the key of the chief path
its light is taken with: its own path's, or where the chief ray did not take its path, its source's brightest chief
path here, so that the two sides of a seam are one beam)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .beamlets import Beamlets
from .coupling import HIGHER_MODES, RESIDUALS_PER_SOURCE, mode_overlaps, mode_radius, mode_share
from .launch import DIFFERENTIAL, PATH_MODULUS, FieldError, field_keys, gaussian_beam, sunflower
from .matrices import _C, _F, _transfer

# The traces of each Gaussian source's chief ray: the ray itself, then offset in launch x, y, direction x, direction y.
ROLES = 5
# The rms higher-order wavefront error (waves) above which the paraxial coupling is a rough one: the aberration's share
# assumes the beam otherwise matched to the mode, and is sampled by the rays (a strongly aberrated bench couples
# little: read the field, `coupling: {model: field}`, for its number).
ROUGH_WAVES = 0.25
# A group needs this many rays to fit the six terms the beamlet holds and leave an error.
MIN_FIT_RAYS = 8
# The degree of the polynomial in launch coordinates a path's optical paths are fitted with (aberration_waves): its
# terms above degree 2 are the aberration, and a higher degree keeps them from leaking into the paraxial ones.
FIT_DEGREE = 6


def gaussian_indices(scene) -> list[int]:
    """The indices of the scene's Gaussian sources, in order."""
    return [i for i, s in enumerate(scene.sources) if s.type == "gaussian"]


def _frame(frame: np.ndarray, d: np.ndarray) -> tuple:
    """An orthonormal frame whose third row is d and whose first is the original first row made square to it."""
    z = d / np.linalg.norm(d)
    x = frame[0] - (frame[0] @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return tuple(tuple(float(v) for v in row) for row in (x, y, z))


def chief_scene(scene, *, selective: bool = False):
    """The scene with each Gaussian source replaced by ROLES one-ray sources: its chief ray (from its position, along
    its axis) and the four neighbours offset by DIFFERENTIAL in launch-plane x, y and direction cosine x, y. Source j
    of it is role j % ROLES of the Gaussian source gaussian_indices(scene)[j // ROLES]; its ray id is j. The rays are
    not Gaussian (no field is traced) and keep the source's polarization, so a polarized scene's copies take the
    same path keys as the scene's own rays."""
    out = []
    # A non-Gaussian source can be the only explicit polarization in the parent scene.
    polarized = scene.polarized
    dx, du = DIFFERENTIAL
    for i in gaussian_indices(scene):
        src = scene.sources[i]
        frame = np.array(src.frame, dtype=np.float64)
        origin = np.array(src.position, dtype=np.float64)
        for role in range(ROLES):
            pos, d = origin.copy(), frame[2].copy()
            if role in (1, 2):
                pos = pos + dx * frame[role - 1]
            elif role in (3, 4):
                local = np.zeros(3)
                local[role - 3] = du
                local[2] = math.sqrt(1 - du * du)
                d = local @ frame
            # A drawing's pupil samples belong to the source, never to these one-ray probes.
            out.append(replace(src, name=f"{src.name}#chief{role}", type="collimated", rays=1, preview_pupil=None, diameter=0.0,
                               position=tuple(float(v) for v in pos), frame=_frame(frame, d), diffraction=False,
                               waist_diameter=0.0, waist_position=0.0,
                               polarization_given=src.polarization_given if selective else polarized))
    return replace(scene, sources=out, optimize=None)


def rays(scene) -> int:
    """The rays the chief traces launch: ROLES a Gaussian source, two copies of each in a polarized scene where the
    source names no Jones vector."""
    if not scene.paraxial_coupling:
        return 0
    copies = (lambda s: 2 if scene.polarized and s.polarization is None else 1)
    return sum(ROLES * copies(scene.sources[i]) for i in gaussian_indices(scene))


def _source_of(scene, ray: np.ndarray) -> np.ndarray:
    """Each ray id's source index (rays are numbered source by source, in order)."""
    ends = np.cumsum([s.rays for s in scene.sources])
    return np.searchsorted(ends, ray, side="right")


def attach(scene, res, chief_res) -> None:
    """Give each hit at every fibre face of `res` (the scene's trace) its path's chief beam, from `chief_res` (the
    trace of chief_scene(scene)): the chief_* keys of the module docstring."""
    gauss = gaussian_indices(scene)
    for el in scene.elements:
        if el.mode_field is None:
            continue
        hits = res.detector_hits.get(el.name)
        if hits is None:
            continue
        n = hits["x"].shape[0]
        source = _source_of(scene, hits["ray"]) if n else np.zeros(0, dtype=np.int64)
        is_gauss = np.isin(source, gauss)
        chief_source = np.where(is_gauss, source, -1).astype(np.int64)
        ok = np.zeros(n, dtype=np.bool_)
        q, p = np.zeros((n, 2), dtype=_F), np.zeros((n, 2), dtype=_F)
        Q = np.zeros((n, 2, 2), dtype=_C)
        passed = np.ones(n, dtype=_F)
        group = np.full(n, -1, dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum([s.rays for s in scene.sources])])
        rho = np.zeros((n, 2), dtype=_F)
        for i in np.unique(source[is_gauss]).tolist():
            mi = source == i
            rho[mi] = sunflower(scene.sources[i].rays)[hits["ray"][mi] - starts[i]]
        other = chief_res.detector_hits.get(el.name)
        if other is not None and other["x"].size and is_gauss.any():
            # The chief traces' hits by (Gaussian source, role, path, copy).
            role = other["ray"] % ROLES
            owner = np.asarray(gauss, dtype=np.int64)[other["ray"] // ROLES]
            okey = field_keys(other, owner)
            state = np.stack([other["x"], other["y"], other["dir"][:, 0], other["dir"][:, 1]], -1)
            found: dict[int, dict[int, np.ndarray]] = {}
            for r, k, s in zip(role.tolist(), okey.tolist(), state):
                found.setdefault(k, {})[r] = s
            mine = field_keys(hits, source)
            group[:] = mine
            beams: dict[int, tuple | None] = {}
            for k in np.unique(mine[is_gauss]).tolist():
                roles = found.get(k)
                if roles is not None and 0 in roles and len(roles) < ROLES:
                    # The chief ray took this path and a neighbour another (the chief ray lies on a seam, within the
                    # offset): that neighbour is taken from across the seam, as attach's _seam_maps does for the field.
                    roles = dict(roles)
                    for j, other_roles in found.items():
                        if j // PATH_MODULUS == k // PATH_MODULUS and j != k:
                            for r, st in other_roles.items():
                                roles.setdefault(r, st)
                if roles is None or len(roles) < ROLES or 0 not in roles:
                    beams[k] = None
                    continue
                s0 = roles[0]
                J = np.stack([(roles[1] - s0) / DIFFERENTIAL[0], (roles[2] - s0) / DIFFERENTIAL[0],
                              (roles[3] - s0) / DIFFERENTIAL[1], (roles[4] - s0) / DIFFERENTIAL[1]], -1)
                src = scene.sources[(k // PATH_MODULUS) // 2]
                lam, _, _, w_s, curvature = gaussian_beam(src)
                Q0 = (curvature + 2j / (2 * math.pi / lam * w_s * w_s)) * np.eye(2, dtype=_C)[None]
                Qd, _ = _transfer(Q0, J[None, :2, :2], J[None, :2, 2:], J[None, 2:, :2], J[None, 2:, 2:])
                good = np.isfinite(Qd).all() and bool((np.linalg.eigvalsh(Qd[0].imag) > 0).all())
                beams[k] = (s0[:2], s0[2:], Qd[0]) if good else None
            # Light of a path the chief ray did not take joins the brightest chief path of its source (and copy) here:
            # e.g. a phase plate's step. A passive monitor already shares its branch key with the bypass.
            power = {k: float(hits["power"][mine == k].sum()) for k in beams}
            for k, beam in list(beams.items()):
                if beam is None:
                    kin = [j for j, b in beams.items() if b is not None and j // PATH_MODULUS == k // PATH_MODULUS]
                    if kin:
                        group[mine == k] = max(kin, key=lambda j: power[j])
            launched = np.asarray(res.launch_power, dtype=_F)
            for k, beam in beams.items():
                if beam is None:
                    continue
                m = group == k
                ok[m] = True
                q[m], p[m], Q[m] = beam
                i = (k // PATH_MODULUS) // 2
                own = launched[starts[i]:starts[i + 1]] if launched.size >= starts[-1] else np.zeros(0)
                if own.size and float(own.sum()) > 0:
                    passed[m] = float(launched[np.unique(hits["ray"][m])].sum()) / float(own.sum())
        hits.update(chief_source=chief_source, chief_ok=ok, chief_q=q, chief_p=p, chief_Q=Q, chief_passed=passed,
                    chief_rho=rho, chief_group=group)


def _groups(hits: dict) -> list[tuple[int, np.ndarray]]:
    """Group the rows of chief paths in linear space, preserving their order within each path."""
    src, ok = hits["chief_source"], hits["chief_ok"]
    if not ok.any():
        return []
    key = hits["chief_group"]
    rows = np.flatnonzero(ok)
    rows = rows[np.argsort(key[rows], kind="stable")]
    return [(int(src[m[0]]), m) for m in np.split(rows, np.flatnonzero(np.diff(key[rows])) + 1)]


def beamlet(hits: dict, m: np.ndarray) -> Beamlets:
    """The chief beam of a path's light (rows m) as one beamlet carrying that light's power."""
    i = int(np.argmax(m) if m.dtype == np.bool_ else m[0])
    k = 2 * math.pi / (float(hits["wavelength_nm"][i]) * 1e-6)
    return Beamlets(hits["chief_q"][i:i + 1].copy(), hits["chief_p"][i:i + 1].copy(), np.zeros(1), hits["chief_Q"][i:i + 1],
                    np.ones(1, dtype=_C), k, np.array([float(hits["power"][m].sum())]))


def _monomials(rho: np.ndarray, degree: int) -> tuple[np.ndarray, int]:
    """The monomials x^a y^b of the launch coordinates, a + b <= degree, those of degree 2 or less first; and how many
    those are (6)."""
    xp = np.cumprod(np.concatenate([np.ones((rho.shape[0], 1)), np.repeat(rho[:, :1], degree, 1)], 1), 1)
    yp = np.cumprod(np.concatenate([np.ones((rho.shape[0], 1)), np.repeat(rho[:, 1:2], degree, 1)], 1), 1)
    a = np.array([a for d in range(degree + 1) for a in range(d + 1)])
    b = np.array([d - a for d in range(degree + 1) for a in range(d + 1)])
    return xp[:, a] * yp[:, b], 6


def aberration(hits: dict, m: np.ndarray) -> tuple[float | None, float]:
    """The wavefront error of a path's illuminated rays (rows m) beyond what its chief beam holds: (its power-weighted rms in
    waves, the share of the coupling it leaves). The share is |<exp(i 2 pi W)>|^2 over the rays, weighed by their
    power: the overlap of the beam with itself less the error W, which is the coupling exactly where the beam is the
    mode's but for W (the rays sample the beam's intensity in its launch plane). Marechal's exp(-(2 pi rms)^2) agrees
    with it to second order and reads far low beyond (0.45 against 0.76 at alpha = 0.2 below).

    Each ray's optical path to its closest approach to the chief ray's point on the face (a sphere about that point;
    for a beam that is not focused there, the plane through it) is fitted as a polynomial in the ray's launch
    coordinates (chief_rho), of degree FIT_DEGREE (less where few rays arrive). The terms of degree 2 or less are the
    Taylor terms of the path about the chief ray: piston, tilt and the paraxial focus and astigmatism, all of which the
    chief beam carries. The rest, the fitted higher terms and what the fit leaves, is the aberration. Fitting the
    quadratic terms on their own would take with them the focus shift that a higher term brings (a beam with
    spherical aberration focuses short of its paraxial focus), which costs coupling the chief beam does not see: for
    a pupil phase alpha t^2 (t = 2 r^2 / w^2) the coupling is 1 - 20 alpha^2, and the best-fit focus's residual says
    1 - 4 alpha^2. (None, 1) if the illuminated pupil cannot support a quadratic fit."""
    w = hits["power"][m]
    count = w.size
    if count < MIN_FIT_RAYS or not float(w.sum()) > 0:
        return None, 1.0
    i = int(np.argmax(m) if m.dtype == np.bool_ else m[0])
    lam = float(hits["wavelength_nm"][i]) * 1e-6
    q0 = hits["chief_q"][i]
    d = hits["dir"][m]
    centre = np.array([q0[0], q0[1], 0.0])
    pts = np.stack([hits["x"][m], hits["y"][m], np.zeros(count)], -1)
    path = hits["opl"][m] + (d * (centre - pts)).sum(-1)
    path = (path - float(path[np.argmax(w)])) / lam
    degrees = [(g, (g + 1) * (g + 2) // 2) for g in (FIT_DEGREE, 4, 3, 2)]
    degree = next(g for g, n in degrees if n + 2 <= count)
    basis, low = _monomials(hits["chief_rho"][m], degree)
    root = np.sqrt(w / w.sum())
    # Least squares by QR (the launch coordinates lie in the unit disk, so the basis is well enough conditioned):
    # several times quicker than lstsq's SVD, which the optimizer pays on every trial.
    qm, rm = np.linalg.qr(root[:, None] * basis)
    # An apodizer can leave many nonzero samples but almost no weight off a
    # line or a point. The constant column has unit norm. Keep complete degrees
    # only, reusing the leading QR block when a higher term is unresolved.
    weak = np.flatnonzero(np.abs(rm.diagonal()) <= np.finfo(_F).eps * count)
    if weak.size:
        if weak[0] < low:
            return None, 1.0
        terms = next(n for _, n in degrees if n <= weak[0])
        qm, rm = qm[:, :terms], rm[:terms, :terms]
    fit = np.linalg.solve(rm, qm.T @ (root * path))
    error = path - basis[:, :low] @ fit[:low]
    share = w / w.sum()
    mean = float((share * error).sum())
    rms = float(math.sqrt(max(float((share * (error - mean) ** 2).sum()), 0.0)))
    return rms, float(abs(complex((share * np.exp(2j * math.pi * error)).sum())) ** 2)


def path_couplings(hits: dict) -> list[dict]:
    """Each path's light at a fibre face with a chief beam: {'source', 'mask' (row indices), 'power', 'overlaps' (mode_overlaps of
    its beamlet), 'paraxial' (the beamlet's coupling), 'aberration_waves' and 'aberration_share' (aberration),
    'fit_rays' (illuminated rays for the fit, below MIN_FIT_RAYS 'aberration_waves' is None),
    'passed' (the share of the beam that passed the cuts on its way), 'coupling' (the beamlet's times the aberration's
    share times what passed)}."""
    out = []
    for src, m in _groups(hits):
        b = beamlet(hits, m)
        try:
            # one whole Gaussian of amplitude 1: |E|^2 = exp(-k x Im(Q) x) holds pi / (k sqrt(det Im Q))
            own = math.pi / (b.k * math.sqrt(float(np.linalg.det(b.Q[0].imag))))
            c = mode_overlaps(b, mode_radius(hits, b), power=own)
            eta = mode_share(c)
        except FieldError:
            c, eta = None, 0.0
        # Zero-power rays can survive a mask geometrically. They contribute no
        # constraints to the fit or its choice of polynomial degree.
        lit = m[hits["power"][m] > 0]
        sigma, kept = aberration(hits, lit)
        passed = float(hits["chief_passed"][m][0])
        out.append({"source": src, "mask": m, "power": b.power, "overlaps": c, "paraxial": eta,
                    "aberration_waves": sigma, "aberration_share": kept,
                    "fit_rays": lit.size, "passed": passed, "coupling": eta * kept * passed})
    return out


def arrived(hits: dict) -> float:
    """The power of the Gaussian sources' light at a face: what a coupling is a share of."""
    return float(hits["power"][hits["chief_source"] >= 0].sum())


def coupling_from_paths(paths: list[dict], total: float) -> float:
    """Power-weighted coupling over all incident Gaussian light, including light without a chief beam."""
    return sum(g["coupling"] * g["power"] for g in paths) / total if total > 0 else 0.0


def clipped_mismatch(paths: list[dict]) -> bool:
    """Flag appreciable clipping and mismatch on the same illuminated path.
    Multiplying the uncut overlap by the passed fraction assumes the cut beam was
    mode matched. The 1% cutoffs suppress negligible losses, they do not bound the error."""
    return any(g["power"] > 0 and g["passed"] < 0.99 and g["paraxial"] < 0.99 for g in paths)


def fit_quality(paths: list[dict]) -> dict:
    """Flags for the paraxial estimate across contributing paths, shared by reports and optimization."""
    flags: dict = {}
    if clipped_mismatch(paths):
        flags["clipped_mismatch"] = True
    for path in paths:
        if path["power"] <= 0:
            continue
        if path["aberration_waves"] is None:
            if path["fit_rays"] < MIN_FIT_RAYS:
                fewest = flags.get("insufficient_fit_rays", MIN_FIT_RAYS)
                flags["insufficient_fit_rays"] = min(path["fit_rays"], fewest)
            else:
                flags["rank_deficient_fit"] = True
        elif path["aberration_waves"] > ROUGH_WAVES:
            flags["rough"] = True
    return flags


def total_coupling(hits: dict) -> np.ndarray:
    """The paraxial coupling of all the Gaussian sources' light at a fibre face, weighed by power: each path's beamlet
    coupling times its Marechal factor; light without a chief beam counts as not coupled (coupling.total_coupling)."""
    total = arrived(hits)
    if not total > 0:
        return np.zeros(1, dtype=_F)
    return np.array([coupling_from_paths(path_couplings(hits), total)], dtype=_F)


def source_indices(hits: dict) -> list[int]:
    """The Gaussian sources whose light reaches the face (coupling.group_indices)."""
    src = hits["chief_source"]
    return sorted(int(i) for i in np.unique(src[src >= 0]).tolist())


def coupling_residuals(hits: dict, sources: list[int] | None = None, with_coupling: bool = False):
    """coupling.coupling_residuals from the chief beams: per source, its brightest path's light in each of the higher
    modes (in the phase of its fundamental), scaled by the share of the source's light on that path and by the root
    of its Marechal factor, then the root of what is left of 1 - coupling. Their squares sum to 1 - coupling."""
    every = path_couplings(hits)
    if sources is None:
        sources = source_indices(hits)
    if not sources:
        return (np.ones(1, dtype=_F), 0.0) if with_coupling else np.ones(1, dtype=_F)
    powers = {i: float(hits["power"][hits["chief_source"] == i].sum()) for i in sources}
    total = sum(powers.values())
    out, coupled = [], 0.0
    for i in sources:
        share = math.sqrt(powers[i] / total) if total > 0 else math.sqrt(1 / len(sources))
        block = np.zeros(RESIDUALS_PER_SOURCE, dtype=_F)
        block[-1] = 1.0
        mine = [g for g in every if g["source"] == i]
        if powers[i] > 0 and mine:
            eta = coupling_from_paths(mine, powers[i])
            main = max(mine, key=lambda g: g["power"])
            higher = np.zeros(len(HIGHER_MODES), dtype=_C)
            if main["overlaps"] is not None:
                c = main["overlaps"]
                ref = c[0].conj() / max(abs(c[0]), 1e-300)
                higher = c[1:] * ref * math.sqrt(main["power"] / powers[i] * main["aberration_share"]
                                                 * main["passed"])
            rest = max(1 - eta - float((np.abs(higher) ** 2).sum()), 0.0)
            block = np.concatenate([np.stack([higher.real, higher.imag], -1).ravel(), [math.sqrt(rest)]])
            coupled += eta * powers[i] / total
        out.append(share * block)
    return (np.concatenate(out), coupled) if with_coupling else np.concatenate(out)
