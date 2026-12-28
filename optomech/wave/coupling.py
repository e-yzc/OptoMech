"""What a detector measures of the field: the overlap with a single-mode fibre's Hermite-Gauss modes, the
coupling and its residuals for an optimizer, and the power and fringe visibility at an interferometer's port."""

from __future__ import annotations

import math

import numpy as np

from .beamlets import Beamlets, PathBudgetError, components, groups, path_count, paths
from .edge import edge_power, mode_power
from .launch import FieldError
from .matrices import _C, _F, _eye, _inverse, sqrt_det
from .power import port_products

# The fibre's Hermite-Gauss modes up to second order, as (m, n) for x^m y^n order, other than the fundamental.
# A fibre is single-mode: these are not guided, but how much of the light falls into each says how it is
# misaligned, to first order: the first-order modes take a lateral offset (real part) and a tilt (imaginary part),
# the second-order ones a focus error or a mismatch of size or ellipticity.
HIGHER_MODES = ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2))


class ProjectionError(FieldError):
    """An inconsistent projection must not be counted as a dark port."""


def _check_projection(projected: float, available: float) -> None:
    # Independent postcondition on the mode integrals, including the higher modes.
    if not math.isfinite(projected) or not math.isfinite(available) or projected > available * (1 + 1e-9):
        raise ProjectionError("The fibre mode projection exceeds the available field power. "
                              "Check for remapped pupil regions and verify the overlap independently.")


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def mode_overlaps(b: Beamlets, mode_radius: float, power: float | None = None) -> np.ndarray:
    """The overlaps of the normalised field with the fibre's normalised Hermite-Gauss modes, the fundamental first
    and then HIGHER_MODES: complex amplitudes whose squared magnitudes are the shares of the power in each mode.
    The modes are centred on the detector and along its axis, of 1/e^2 field radius mode_radius.
    Where b is polarized, the overlaps of each of components(b) (6, K): a fibre's LP01 mode takes any polarization,
    so the share of the power in a mode is the sum of their squared magnitudes over the components (mode_share).
    Raises FieldError where the field sums to nothing. power: the field's power where the caller has it in closed
    form (one whole Gaussian, wave.paraxial); else mode_power, including the cut-edge correction."""
    k, Q, q, p = b.k, b.Q, b.q.astype(_C), b.p.astype(_C)
    n, w = q.shape[0], mode_radius
    # Each beamlet times exp(-r^2 / w^2) is exp(-x M x / 2 + v x + const); its integral times 1, x_i and x_i x_j
    # is I0, I0 mu_i and I0 (mu_i mu_j + S_ij) with S = M^-1, mu = S v.
    M = (2 / w**2) * _eye(n) - 1j * k * Q
    S, regular = _inverse(M)  # singular only for a beamlet of no width (Q not physical): it is left out
    M = np.where(regular[:, None, None], M, _eye(n))
    v = 1j * k * (p - np.einsum("nij,nj->ni", Q, q))
    mu = np.einsum("nij,nj->ni", S, v)
    const = 1j * k * (b.opl + 0.5 * np.einsum("ni,nij,nj->n", q, Q, q) - (p * q).sum(-1))
    I0 = np.where(regular, b.c * 2 * math.pi / sqrt_det(M) * np.exp(0.5 * (v * mu).sum(-1) + const), 0)
    x, y = mu[:, 0], mu[:, 1]
    xx, xy, yy = x * x + S[:, 0, 0], x * y + S[:, 0, 1], y * y + S[:, 1, 1]
    r2 = math.sqrt(2)
    poly = np.stack([np.ones_like(x), 2 * x / w, 2 * y / w, (4 * xx / w**2 - 1) / r2, 4 * xy / w**2,
                     (4 * yy / w**2 - 1) / r2])
    norm = mode_power(b) if power is None else power
    if b.pol is not None:
        parts = components(b)
        weights = np.zeros((n, len(parts)), dtype=_C)
        for t, (rows, _) in enumerate(parts):  # each part's beamlets with their component of pol (components)
            weights[rows, t] = b.pol[rows, t % 2]
        amplitudes = (poly * I0) @ weights
    else:
        amplitudes = (poly * I0).sum(-1)
    overlaps = amplitudes * (math.sqrt(2 / math.pi) / w) / np.sqrt(norm)
    if power is None and b.share is not None and path_count(b) > 1:
        _check_projection(float((np.abs(overlaps) ** 2).sum()), 1.0)
    return overlaps


def mode_share(c: np.ndarray, mode: int = 0) -> float:
    """The share of the power in one mode from mode_overlaps' amplitudes c: |c|^2, summed over the components of a
    polarized field."""
    return float((np.abs(c[mode]) ** 2).sum())


def mode_radius(hits: dict, b: Beamlets | None = None) -> float:
    """The 1/e^2 field radius (mm) of the fibre mode at this detector for the light of b: a fibre's mode follows the
    wavelength (scene.ModeField), so it is read at a hit of b's wavelength. Without b, at the first hit."""
    radius = hits["mode_radius_mm"]
    if b is not None:
        m = np.isclose(hits["wavelength_nm"], 2 * math.pi / b.k * 1e6, rtol=1e-9, atol=0.0)
        if m.any():
            return float(radius[m][0])
    return float(radius[0])


def coupling(b: Beamlets, mode_radius: float) -> np.ndarray:
    """The fraction of this light's power at the detector that enters a single-mode fibre of mode field radius
    mode_radius whose face is the detector plane: |<E|M>|^2 / (<E|E> <M|M>) for the light that carries a beamlet,
    as a share of the source's power at the port (source_light); the light of this source that arrives without
    one (b.missing) counts as not coupled."""
    carried = _port(b, coherent=True)
    share = carried / (carried + b.missing) if b.missing > 0 and carried + b.missing > 0 else 1.0
    c = mode_overlaps(b, mode_radius)
    if c.ndim > 1:
        return np.asarray(mode_share(c) * share)
    return np.abs(c[0]) ** 2 * share


def _field_indices(hits: dict) -> list[int]:
    """The source index of each of groups(hits), in the same order (group_indices without the paraxial model's)."""
    if "beam_source" not in hits:
        return []
    return [i for i in np.unique(hits["beam_source"]).tolist() if i >= 0]


def source_light(hits: dict, every: list[Beamlets] | None = None, *,
                 coherent: bool = False) -> dict[int, tuple[float, float, Beamlets | None]]:
    """Each wave source's light at a detector, by source index: (port, carried, b). The one normalization that
    port_power, port_residuals, total_coupling, coupling_residuals, guided_power and the report's field Stokes share,
    so that sources are weighed by the power the field puts at the port. Coherent coupling and its residuals
    use coherent=True to ignore linewidth in the source weights as well as in the mode overlaps.

    port: the source's power at the port: what its beamlets carry, weighed, where it arrives along several paths (an
    interferometer's port), by their field power over the sum of their paths' own (_port: 0 at a dark fringe), plus
    its light that arrives without a beamlet (b.missing), which counts as it arrives. A source none of whose light
    keeps a beamlet (no group: beam_source -2 for all its hits) counts with the power its rays bring.
    carried: the part of port that its beamlets carry (_port(b)); 0 for a source without a group.
    b: its group of beamlets (groups), None for a source without one. every: groups(hits), where known."""
    gs = groups(hits) if every is None else every
    out: dict[int, tuple[float, float, Beamlets | None]] = {}
    for i, b in zip(_field_indices(hits), gs):
        carried = _port(b, coherent=coherent)
        out[i] = (carried + b.missing, carried, b)
    owner = hits.get("beam_owner")
    if owner is not None:
        for i in np.unique(owner[owner >= 0]).tolist():
            if i not in out:  # every ray of this source lost its beamlet: its light still arrives
                out[i] = (float(hits["power"][owner == i].sum()), 0.0, None)
    return out


def total_coupling(hits: dict, every: list[Beamlets] | None = None) -> np.ndarray:
    """The coupling into the detector's fibre mode of all the traced light of wave sources at it: the power the mode
    takes over the power of that light at the port, each source's share of the mode times what its beamlets carry
    there, over the sum of the sources' port powers (source_light), since light of different sources does not
    interfere. With linewidth ignored, coupling times the wave sources' port power is the power the mode takes,
    at a plain face (where port power is the rays' power) and at an interferometer's port alike. Light of a
    wave source that arrives without a beamlet counts in the power and not in what couples. 0 where no light of a
    wave source is at the port (none arrives, or every source's port is dark). every: groups(hits), where known.
    Where the hits carry chief beams (a scene whose coupling model is paraxial: wave.paraxial), that coupling."""
    if "chief_Q" in hits:
        from .paraxial import total_coupling as paraxial_coupling

        return paraxial_coupling(hits)
    light = source_light(hits, every, coherent=True)
    arrived = sum(port for port, _, _ in light.values())
    if not arrived > 0:
        return np.zeros(1, dtype=_F)
    total = 0.0
    for _, carried, b in light.values():
        if b is None or not b.power > 0 or not carried > 0:
            continue
        try:
            total += mode_share(mode_overlaps(b, mode_radius(hits, b))) * carried
        except (PathBudgetError, ProjectionError):
            raise
        except FieldError:
            pass  # no field to couple: this light adds nothing
    return np.array([total / arrived], dtype=_F)


def port_power(hits: dict, every: list[Beamlets] | None = None) -> np.ndarray:
    """The power at a detector as the field has it, where light of one source arrives along several paths (an
    interferometer's port): each wave source's light weighed by its field power over the sum of its paths' own field
    powers, so a dark port reads 0 and a bright one up to the sum of what the paths carry (source_light). Light of one
    path, of a source whose field is not traced and without a beamlet (also of a source none of whose light keeps
    one) counts as it arrives. every: groups(hits), where known."""
    owner = hits.get("beam_owner")
    if owner is None:
        return hits["power"].sum()[None]
    total = float(hits["power"][owner < 0].sum())
    total += sum(port for port, _, _ in source_light(hits, every).values())
    return np.array([total], dtype=_F)


def _port(b: Beamlets, *, coherent: bool = False) -> float:
    """The power of a group's beamlets at a port: what they carry, weighed by their field power over the sum of
    their paths' own field powers where they arrive along several paths."""
    if path_count(b) < 2:
        return b.power
    _, M = port_products(b, coherent=coherent)
    each = float(np.diagonal(M).real.sum())
    return b.power * max(float(M.real.sum()), 0.0) / each if each > 0 else 0.0


def port_residuals(hits: dict, every: list[Beamlets] | None = None) -> np.ndarray:
    """Four numbers whose squares sum to port_power, for an optimizer that wants a port dark (where the power itself
    is flat): the light that no phase can take away (of sources whose field is not traced, without a beamlet, and of
    every wave source but the one that brings the most), then of that source, in units of port power, its field's
    overlap with its brightest path's normalised field (real and imaginary parts: they change to first order with
    the phase between the paths and vanish at the dark fringe) and the square root of what is left (light the
    brightest path cannot cancel: unequal powers, sizes, a tilt). Each source's light as source_light has it, so a
    source none of whose light keeps a beamlet counts in the first number with the power it brings."""
    owner = hits.get("beam_owner")
    every = groups(hits) if every is None else every
    gs = [b for b in every if b.power > 0]
    if owner is None or not gs:
        return np.array([math.sqrt(max(float(hits["power"].sum()), 0.0)), 0.0, 0.0, 0.0], dtype=_F)
    main = max(gs, key=lambda g: g.power)
    other = float(hits["power"][owner < 0].sum()) + main.missing
    other += sum(port for port, _, b in source_light(hits, every).values() if b is not main)
    block = [math.sqrt(main.power), 0.0, 0.0]
    if path_count(main) > 1:
        _, M = port_products(main)
        each = float(np.diagonal(M).real.sum())
        if each > 0 and M[0, 0].real > 0:
            scale = math.sqrt(main.power / each)
            c1 = complex(M[:, 0].sum()) / math.sqrt(float(M[0, 0].real))
            rest = math.sqrt(max(float(M.real.sum()) - abs(c1) ** 2, 0.0))
            block = [scale * c1.real, scale * c1.imag, scale * rest]
    return np.array([math.sqrt(max(other, 0.0)), *block], dtype=_F)


def visibility(hits: dict, every: list[Beamlets] | None = None) -> np.ndarray:
    """The fringe visibility at a detector, 2 |<E1|E2>| / (P1 + P2), of the two paths that carry the most light (of
    the wave source that brings the most): (max - min) / (max + min) of the port's power as the phase between the paths
    is scanned. 1 for two equal fields of equal power, less for unequal powers, sizes, curvatures or a tilt between
    them; 0 where one path arrives. every: groups(hits), where known."""
    gs = groups(hits) if every is None else every
    if not gs:
        return np.zeros(1, dtype=_F)
    b = max(gs, key=lambda g: g.power)
    if path_count(b) < 2:
        return np.zeros(1, dtype=_F)
    _, M = port_products(b)
    p1, p2 = float(M[0, 0].real), float(M[1, 1].real)
    if not p1 + p2 > 0:
        return np.zeros(1, dtype=_F)
    return np.array([2 * abs(complex(M[0, 1])) / (p1 + p2)], dtype=_F)


# Real and imaginary parts of the light in each of HIGHER_MODES, and what is left.
RESIDUALS_PER_SOURCE = 2 * len(HIGHER_MODES) + 1


def group_indices(hits: dict) -> list[int]:
    """The source index of each of groups(hits), in the same order; where the hits carry chief beams
    (wave.paraxial), the Gaussian sources whose light arrives."""
    if "chief_Q" in hits:
        from .paraxial import source_indices

        return source_indices(hits)
    if "beam_source" not in hits:
        return []
    return [i for i in np.unique(hits["beam_source"]).tolist() if i >= 0]


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def coupling_residuals(hits: dict, sources: list[int] | None = None, with_coupling: bool = False,
                       every: list[Beamlets] | None = None):
    """Numbers whose squares sum to the power that misses the fibre mode, 1 - coupling, and that each change to
    first order with a misalignment: the light in each of HIGHER_MODES (real and imaginary parts, in the phase of
    the fundamental), then the square root of what is left in higher modes still. For an optimizer that wants
    the coupling at 1, where the coupling itself is flat.

    sources: the indices (beam_source) of the wave sources to give numbers for. Each gets its block of
    RESIDUALS_PER_SOURCE in that order, whether or not its light reaches the detector this time, so the vector keeps
    its length between traces; light that is missing, arrives without a beamlet (as total_coupling counts it: not
    coupled), or whose field sums to nothing, is all in the last number. Without it, the sources whose light is in
    these hits. For all of them, the squares sum to 1 - total_coupling exactly (but for rounding). Each block is
    weighed by the root of its source's share of the port power (source_light), as total_coupling weighs it.

    with_coupling: return (residuals, coupling), the coupling of these sources' light weighed by port power and taken from
    the fundamental's overlap itself, so that it keeps its digits where it is far below 1 and 1 - |r|^2 has none.
    every: groups(hits), where known. Where the hits carry chief beams (wave.paraxial), from those.
    """
    if "chief_Q" in hits:
        from .paraxial import coupling_residuals as paraxial_residuals

        return paraxial_residuals(hits, sources, with_coupling)
    light = source_light(hits, every, coherent=True)
    if sources is None:
        sources = sorted(light)
    if not sources:
        return (np.ones(1, dtype=_F), 0.0) if with_coupling else np.ones(1, dtype=_F)
    # Each source's light at the port, with a beamlet or without (b.missing, or a source none of whose light kept
    # one), as source_light has it: what its coupling is a share of, as total_coupling has it. A source of `sources`
    # whose light is not here has none.
    powers = {i: light[i][0] if i in light else 0.0 for i in sources}
    total = sum(powers.values())
    out, coupled = [], 0.0
    for i in sources:
        share = math.sqrt(powers[i] / total) if total > 0 else math.sqrt(1 / len(sources))
        block = np.zeros(RESIDUALS_PER_SOURCE, dtype=_F)
        block[-1] = 1.0
        b = light[i][2] if i in light else None
        if b is not None and b.power > 0 and powers[i] > 0 and light[i][1] > 0:
            carried = min(light[i][1] / powers[i], 1.0)  # the share of it that has beamlets; the rest misses
            try:
                c = mode_overlaps(b, mode_radius(hits, b))
                if c.ndim > 1:
                    # A polarized field: each higher mode's light along the fundamental's polarization (its
                    # components against the fundamental's, normalised); what is across it joins the rest.
                    f = c[0]
                    higher = (c[1:] * f.conj()).sum(-1) / max(float(np.sqrt((np.abs(f) ** 2).sum())), 1e-300)
                    higher = higher * math.sqrt(carried)
                    rest = max(1 - carried * mode_share(c) - float((np.abs(higher) ** 2).sum()), 0.0)
                else:
                    ref = c[0].conj() / max(abs(c[0]), 1e-300)
                    higher = c[1:] * ref * math.sqrt(carried)
                    rest = max(1 - carried * float((np.abs(c) ** 2).sum()), 0.0)
                block = np.concatenate([np.stack([higher.real, higher.imag], -1).ravel(), [math.sqrt(rest)]])
                coupled += mode_share(c) * carried * powers[i] / total
            except (PathBudgetError, ProjectionError):
                raise
            except FieldError:
                pass
        out.append(share * block)
    return (np.concatenate(out), coupled) if with_coupling else np.concatenate(out)


def guided_power(hits: dict, every: list[Beamlets] | None = None) -> np.ndarray:
    """Power the mode takes, summed over independent sources. For coherent light this is each source's
    coupling times its port power, including at a cut edge. With finite linewidth, weight each pair of mode
    amplitudes by the degree of coherence at the path delay and normalize by the sum of individual field
    powers plus the edge correction. Light without a beamlet does not couple."""
    from .beamlets import subset
    from .power import degree_of_coherence, path_delays

    gs = [b for b in (groups(hits) if every is None else every) if b.power > 0]
    total = 0.0
    for b in gs:
        w = mode_radius(hits, b)
        if b.coherence is None or path_count(b) < 2:
            carried = _port(b)
            try:
                total += mode_share(mode_overlaps(b, w)) * carried
            except (PathBudgetError, ProjectionError):
                raise
            except FieldError:
                pass  # no field to couple
            continue
        _, M = port_products(b)
        each = float(np.diagonal(M).real.sum())
        if not each > 0:
            continue
        parts = paths(b)
        o = np.stack([np.atleast_1d(mode_overlaps(subset(b, np.ones(b.q.shape[0], dtype=np.bool_),
                                                         np.where(m, b.c, 0)), w, power=1.0)[0])
                      for _, m in parts])  # (paths, components)
        mean, _ = path_delays(b, [m for _, m in parts])
        del parts  # release path masks before edge_power builds its own
        G = degree_of_coherence(mean[:, None] - mean[None, :], b.coherence)
        try:
            lost = edge_power(b)
        except PathBudgetError:
            raise
        except FieldError:  # the field cancels here (a dark port)
            lost = 0.0
        guided = max(float((G * (o @ o.conj().T)).real.sum()), 0.0) / (each + lost)
        port = max(float(M.real.sum()), 0.0) / each
        _check_projection(guided, port)
        total += b.power * min(guided, port)
    return np.array([total], dtype=_F)
