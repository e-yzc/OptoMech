"""What the beamlets' field lacks where the beam was cut on its way (edge_power, edge_share), the copies of a
beam that are held apart, and the power the field holds less the cross terms of pieces an edge cut apart
(held_power)."""

from __future__ import annotations

import math

import numpy as np

from .beamlets import Beamlets, path_count, paths, subset
from .launch import MIN_FIELD_POWER, FieldError
from .power import _power_or_zero, field_power, port_products


def edge_power(b: Beamlets, power: float | np.ndarray | None = None) -> float:
    """The power the beamlets' field lacks where the beam was cut on its way (an aperture, an edge): 0 for a beam that
    was not. A beamlet is a whole Gaussian, so the cut is blurred over a beamlet's width, which takes from the field the
    light the sharp edge diffracts wide (for a straight edge of intensity I, I w / sqrt(2 pi) per unit length, w the
    beamlets' 1/e^2 radius there): the field's power falls short of the light that passed by that much, in proportion
    to the beamlet width. What passed is each beamlet's share of the uncut field (Beamlets.share); what the blurred
    piece holds, each beamlet's share of the launch field of its own piece alone (Beamlets.kept, attach): both in the
    launch plane, where the beamlets are exact. The field's overlap with a smooth mode is right to second order in
    the width, so the field normalised to what passed (held_power plus this), not to its own power, couples as the
    sharp cut does to first order. The field at the detector also falls short where the beamlets are too wide for
    the optics (a spread error, flagged), as an uncut beam's does: that is not the cut's (taken from the field, share
    less field_power, a cut that stops 0.03% of an aberrated beam read as an edge share of 0.52 at 250 rays).
    Where the light arrives as several copies of the beam (an interferometer: _copies), each copy is held to its own
    share. Without `kept` (beamlets not made by attach) the field's own power (`power`, where it is known) stands for
    what the pieces hold, and the difference is taken only where it is positive."""
    if b.share is None:
        return 0.0
    parts = _copies(b)
    if b.kept is not None:
        lost = b.share - b.kept
        return sum(max(float(lost[m].sum()), 0.0) for m in parts)
    if len(parts) > 1:
        if b.piece is not None:
            _, M = port_products(b, coherent=True)
            return sum(max(float(b.share[m].sum()) - float(p), 0.0) for m, p in zip(parts, M.diagonal().real))
        return sum(max(float(b.share[m].sum()) - _power_or_zero(subset(b, m)), 0.0) for m in parts)
    return max(float(b.share.sum()) - float(field_power(b) if power is None else power), 0.0)


def _copies(b: Beamlets) -> list[np.ndarray]:
    """The paths of b (masks) taken as copies of the beam, the most power first: where attach gave the pieces
    (b.piece), the paths themselves, whose seams are joined already (paths). Both sides of a passive monitor edge
    share an optical path. The beamlets at a whole-wave step also make one field across the seam.
    The copies a splitter makes of the same rays, and pieces of one beam that an edge cut
    apart and the optics brought to overlap here (half of it folded onto the other: a Lloyd's mirror), stay apart:
    their interference is not light lost at an edge. Without pieces (beamlets not made by attach), a path joins the
    first copy that holds none of its rays."""
    parts = [m for _, m in paths(b)]
    if len(parts) < 2 or b.piece is not None or b.ray is None:
        return parts
    copies: list[list] = []  # [mask, rays]
    for m in parts:
        rays = b.ray[m]
        for c in copies:
            if not np.isin(rays, c[1]).any():
                c[0] = c[0] | m
                c[1] = np.concatenate([c[1], rays])
                break
        else:
            copies.append([m, rays])
    return [c[0] for c in copies]


def held_power(b: Beamlets) -> float:
    """The power of the light the beamlets' field holds: field_power, less the cross terms 2 Re <E_a|E_c> between
    pieces of one beam that an edge cut apart (paths whose rays are disjoint: a phase step over half the beam, half of
    it folded onto the other). Where the propagation preserves orthogonality the cross term integrates to 0 over
    the plane; the beamlets' is their blurred edges overlapping (2 Re <E1|E2> at launch, which is their edge_power),
    turned by the phase between the pieces: a phase step c over half a beam made it edge_power cos c, and a coupling
    of 0.690 at c = pi / 3 against cos^2(c / 2) = 0.75 (1000 rays). Every arm is split into those same
    pieces for the integral, including an arm with no edge. Copies of each piece still interfere.
    Where the overlap exceeds what blurred edges can explain, port_products retains the
    detector-plane cross terms, including those of independently remapped pieces. A beam that
    was not cut, or arrives as one piece, has field_power. Raises FieldError where the field sums to nothing."""
    if path_count(b) < 2:
        return float(field_power(b))
    _, M = port_products(b, coherent=True)
    power = float(M.real.sum())
    if not (math.isfinite(power) and power > MIN_FIELD_POWER):
        raise FieldError(f"the paths sum to a field of power {power:.3g}: the field cancels")
    return power


def mode_power(b: Beamlets) -> float:
    """Power for normalizing a coherent mode overlap. An edge takes L from the sum D of the paths' own
    field powers. The port carries the fraction held_power / D of the rays' power, so the corrected
    normalization is held_power * (D + L) / D. A shared aperture then scales with the whole fringe."""
    held = held_power(b)
    lost = edge_power(b, held)
    if not lost or path_count(b) < 2:
        return held + lost
    _, M = port_products(b, coherent=True)
    each = float(M.trace().real)
    return held * (1 + lost / each) if each > 0 else held


def edge_share(b: Beamlets) -> float:
    """The share of the light that passed a cut on its way here (an aperture, an edge) that the beamlets' field lacks
    (edge_power): 0 for a beam that was not cut, or a field that sums to nothing."""
    if b.share is None:
        return 0.0
    if b.piece is not None and path_count(b) > 1:
        _, M = port_products(b, coherent=True)
        power = float(M.trace().real)
        lost = edge_power(b)
        return lost / (power + lost) if power + lost > 0 else 0.0
    try:
        power = float(field_power(b))
    except FieldError:
        return 0.0
    lost = edge_power(b, power)
    parts = _copies(b)
    if len(parts) > 1:  # against what the copies carry, whatever their interference makes of it here
        power = sum(_power_or_zero(subset(b, m)) for m in parts)
    return lost / (power + lost) if power + lost > 0 else 0.0
