"""Ray statuses, branch identities and per-bounce inspection."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from ...analysis import report as analysis
from ...engine import kernels as K
from ...engine.trace import TraceResult
from ...scene import Scene, SceneError
from ..shared.geometry import _clean


def _source_of(res: TraceResult) -> tuple[np.ndarray, list[str]]:
    """Each source's first ray id in ascending order, and the source names in that order."""
    starts = sorted(res.chief_ray_ids.items(), key=lambda kv: kv[1])
    return np.array([v for _, v in starts], dtype=np.int64), [n for n, _ in starts]


# What the tracer says happened at a segment's end (trace.TraceResult.seg_status, the kernels' codes), by name.
SEGMENT_STATUS = {K.CONTINUES: "continues", K.ESCAPED: "escaped", K.BLOCKED: "blocked", K.RING: "ring",
                  K.EDGE_STOP: "edge", K.DETECTED: "detected", K.FROM_BEHIND: "detector back",
                  K.MONITORED: "monitored", K.ABSORBED: "absorbed", K.SPLIT: "split", K.GHOST: "continues",
                  K.EVANESCENT: "evanescent", K.DIFFRACTED: "diffracted"}
# The ends that stop a branch: hardware, an aperture's ring, a lens edge, a detector's back, an absorber, an order
# that does not propagate.
STOPS = (K.BLOCKED, K.RING, K.EDGE_STOP, K.FROM_BEHIND, K.ABSORBED, K.EVANESCENT)


def ray_status(scene: Scene, res: TraceResult, ids) -> dict[int, tuple[str | None, str, bool]]:
    """One summary per launch. Mixed means its children ended in different ways.
    The viewer filters individual paths with _segment_fates, including the shared path to each split."""
    from ..._native import native

    firsts, names = _source_of(res)
    phase = [k for k, s in enumerate(scene.traced_surfaces) if s.kind in ("phase", "phase_mirror")]
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    masks = native.viewer_summary(res.seg_ray, res.seg_surface, res.seg_status, res.seg_clipped,
                                  ids, np.asarray(phase, dtype=np.int64))
    out = {}
    sources = np.searchsorted(firsts, ids, side="right") - 1
    for r, index, mask in zip(ids.tolist(), sources.tolist(), masks.tolist()):
        terminal = mask & 13  # arriving, escaped, stopped, excluding clipping
        status = ("mixed" if terminal & (terminal - 1) else "stopped" if mask & 8 else "clipped" if mask & 2
                  else "arriving" if mask & 1 else "escaped" if mask & 4 else "unfinished")
        out[r] = (names[index] if firsts.size else None, status, bool(mask & 32))
    return out


def _segment_fates(res: TraceResult, rows: np.ndarray) -> list[list[str]]:
    """All outcomes reached through each displayed segment, in bounce order.

    A child starts at its parent's exact, unrounded endpoint. A backward pass joins outcomes
    only on the common prefix (also for coincident paths). Clipping can happen anywhere along
    an otherwise arriving or escaping path, so carry it forward before walking back.
    """
    from ..._native import native

    masks = native.viewer_fates(res.seg_ray, res.seg_bounce, res.seg_start, res.seg_end,
                                res.seg_status, res.seg_clipped, rows)
    return [list(_FATES[mask]) for mask in masks.tolist()]


# Bits in om::viewer::Fate order. Keep the public alphabetic ordering.
_FATES = [tuple(label for i, label in enumerate(("arriving", "clipped", "escaped", "stopped", "unfinished"))
                if mask & (1 << i)) for mask in range(32)]


def _branches(res: TraceResult, rows: np.ndarray, scene: Scene | None = None) -> list[str | None]:
    """A stable key for each drawn piece after a split. Supply all segments of the selected rays.

    Ray id and bounce alone no longer identify a line after a splitter or diffraction. Fingerprint the
    directed endpoints before display rounding, even if just one child survives. Coincident polarization
    copies are the same line. A moved or missing line must orphan the pin, never select a sibling by index.
    """
    from ..._native import native

    # Multi-order gratings may have just one propagating order at this wavelength.
    orders = [] if scene is None else [i for i, s in enumerate(scene.traced_surfaces) if len(s.orders) > 1]
    branches = native.viewer_branches(res.seg_ray, res.seg_bounce, res.seg_surface, res.seg_status,
                                      rows, np.asarray(orders, dtype=np.int64))
    keys: list[str | None] = [None] * rows.size
    if not branches.size:
        return keys
    selected = rows[branches]
    ends = np.concatenate((res.seg_start[selected], res.seg_end[selected]), axis=1, dtype="<f8")
    ends[ends == 0] = 0  # signed zero must not distinguish coincident copies
    for j, line in zip(branches, ends, strict=True):
        keys[j] = hashlib.blake2s(line.tobytes(), digest_size=16).hexdigest()
    return keys


def ray_path(scene: Scene, res: TraceResult, ray_id: int) -> dict:
    """One traced ray, segment by segment in bounce order (a split ray is a tree whose branches share the id), as the
    tracer recorded it (TraceResult.seg_*): where each piece ends (element and surface, or the hardware that stopped
    it) and what happened there, its length, the medium it crossed and that medium's index, n times the length, the
    optical path at its end, the power it carried, the aperture it passed just outside of (an optic without a mount
    lets it go on) and, where the scene is polarized, its field; and at each detector it reaches, the power and
    optical path recorded there."""
    m = np.nonzero(res.seg_ray == ray_id)[0]
    if m.size == 0:
        raise SceneError(f"ray {ray_id} has no recorded segments")
    m = m[np.lexsort((m, res.seg_bounce[m]))]
    surfs = scene.traced_surfaces
    types = {e.name: e.type for e in scene.elements}
    source, status, diffracted = ray_status(scene, res, [ray_id])[int(ray_id)]
    # A scalar source sharing a trace with an interferometer has zero placeholders for its field.
    polarized = res.seg_field.shape[0] == res.seg_ray.shape[0] and bool(res.seg_field[m].any())
    rows: list[dict[str, Any]] = []
    ends_opl: list[float] = []  # each row's optical path at its end, unrounded
    for i, branch in zip(m.tolist(), _branches(res, m, scene), strict=True):
        a, b = res.seg_start[i], res.seg_end[i]
        k, wl = int(res.seg_surface[i]), float(res.seg_wavelength_nm[i])
        length = float(np.linalg.norm(b - a))
        d = (b - a) / length if length > 0 else np.zeros(3)
        n, start_opl = float(res.seg_index[i]), float(res.seg_opl[i])
        code = int(res.seg_status[i])
        st = SEGMENT_STATUS.get(code, str(code))
        row: dict[str, Any] = {"bounce": int(res.seg_bounce[i]), "branch": branch,
                               "from_mm": [round(float(v), 4) for v in a],
                               "to_mm": [round(float(v), 4) for v in b], "wavelength_nm": wl,
                               "length_mm": round(length, 5), "status": st, "power": float(res.seg_power[i]),
                               "index": round(n, 6), "opl_mm": round(n * length, 5)}
        if k >= 0:
            s = surfs[k]
            ahead = float(np.dot(d, s.frame[2])) >= 0  # met from its -z side
            medium = s.material_before if ahead else s.material_after
            ends = ("arrives" if code == K.DETECTED else "detector back" if code == K.FROM_BEHIND else
                    "passes" if s.kind == "monitor" else "stopped" if code in STOPS else "meets")
            row.update(element=s.element, element_type=types.get(s.element), surface=s.name, kind=s.kind, ends=ends,
                       medium=_clean(medium))
        elif k == -2:
            j = int(res.seg_blocker[i])
            blocker = res.blockers[j] if 0 <= j < len(res.blockers) else {}
            row.update(element=blocker.get("element"), surface=None, kind="hardware", ends="blocked",
                       blocked_by=blocker.get("what"), part=blocker.get("part"))
        else:
            row.update(element=None, surface=None, kind=None, ends="escaped")
        c = int(res.seg_clipped[i])
        if c >= 0:  # passed just outside this aperture on its way (counted in the report's clipped rays)
            row.update(clipped_by=surfs[c].element, clipped_surface=surfs[c].name)
        if polarized:  # the field along it, in world x, y, z, and its Stokes over S0 in (horizontal, vertical)
            e = res.seg_field[i]
            up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
            v = up - float(up @ d) * d
            v /= np.linalg.norm(v)
            jones = np.array([np.cross(v, d) @ e, v @ e])
            row.update(field=[[round(float(x.real), 6) + 0.0, round(float(x.imag), 6) + 0.0] for x in e],
                       stokes=[round(float(x), 6) + 0.0 for x in analysis.ray_stokes(jones[None])[0]])
        ends_opl.append(start_opl + n * length)
        row["path_opl_mm"] = round(ends_opl[-1], 5)
        rows.append(row)
    from ..._native import native

    starts = res.seg_opl[m]
    parents = native.viewer_parents(res.seg_bounce[m], np.array([r["from_mm"] for r in rows]),
                                    np.array([r["to_mm"] for r in rows]), starts, np.asarray(ends_opl))
    for row, start_opl, parent in zip(rows, starts.tolist(), parents.tolist(), strict=True):
        row["parent"] = parent if parent >= 0 else None
        if parent >= 0 and abs(start_opl - ends_opl[parent]) > 1e-9:
            row["added_opl_mm"] = round(start_opl - ends_opl[parent], 6)
    arrivals = []
    for name, h in res.detector_hits.items():
        for j in np.nonzero(h["ray"] == ray_id)[0].tolist():
            arrival = {"detector": name, "x_mm": round(float(h["x"][j]), 6), "y_mm": round(float(h["y"][j]), 6),
                       "power": float(h["power"][j]), "opl_mm": round(float(h["opl"][j]), 6),
                       "wavelength_nm": float(h["wavelength_nm"][j])}
            if polarized and "jones" in h:  # transverse field rotated onto the signed detector axis, and its Stokes
                jones = h["jones"][j]
                s = analysis.ray_stokes(jones[None])[0]
                arrival.update(jones=[[round(float(c.real), 6) + 0.0, round(float(c.imag), 6) + 0.0] for c in jones],
                               stokes=[round(float(v), 6) + 0.0 for v in s], pol_copy=int(h["pol_copy"][j]))
            arrivals.append(arrival)
    ghosts = int((res.ghost_segments["ray"] == ray_id).sum()) if res.ghost_segments else 0
    return {"ray": int(ray_id), "source": source, "status": status, "diffracted": diffracted,
            "fates": sorted({f for outcomes in _segment_fates(res, m) for f in outcomes}),
            "chief": source is not None and res.chief_ray_ids[source] == ray_id,
            "segments": rows, "arrivals": arrivals, "ghost_segments": ghosts}


def ray_point(res: TraceResult, ray_id: int, bounce: int, t: float, branch: str | None = None,
              scene: Scene | None = None) -> list[float] | None:
    """The point on the named segment. A missing or unidentifiable branch has no safe position."""
    rows = np.flatnonzero(res.seg_ray == ray_id)
    matches = [i for i, key in zip(rows, _branches(res, rows, scene), strict=True)
               if res.seg_bounce[i] == bounce and key == branch]
    if not matches:
        return None
    a, b = res.seg_start[matches[0]], res.seg_end[matches[0]]
    if any(not np.array_equal(res.seg_start[i], a) or not np.array_equal(res.seg_end[i], b) for i in matches[1:]):
        return None
    return [float(v) for v in a + t * (b - a)]
