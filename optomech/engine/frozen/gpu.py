"""The host side of the GPU engines (metal.py, cuda.py): the bounce loop of trace._trace_batch with the ray state on
the device.

Each engine supplies one kernel launch per bounce that does what kernels.nearest and kernels.interact do on the CPU
and also the bookkeeping trace._trace_batch does on the host there: counts and powers per surface and per hardware
body summed on the device, and detector hits, ray segments and chief rays stopped by hardware appended to buffers on
the device, each with a key (bounce, index of the ray in that bounce) that puts them back in the CPU order at the
end. The host reads a handful of numbers once per bounce (how many rays go on, how many were split) to size the next
one, compacts the rays on the device, and reads everything else once at the end.

The kernel's tables, in one integer array `au` and one float array `af` (power sums, in `nbin` bins per counter, summed
in float64 at the end):
  au: counts (5, E, S) in the order COUNTS, rays per body (E, max(B, 1)), escaped (E), total internal reflections (E),
      rays going on per entry (E; a split ray counts twice: its cap on the ray count), then six counters: detector hits,
      segments and chief stops appended so far, and the running totals of split children, rays with the RECORD flag
      and rays with the CHIEF flag going on.
  af: powers (4, E, S) in the order WEIGHTS, then power per body (E, max(B, 1)), each entry nbin bins.
The append buffers: hits (float: local x, y, direction (3), optical path, power; int32: entry, surface, wavelength
index, ray id, flags; int64: path key, sort key), segments (float: start, end; int32: entry, ray id, surface
(-1 escaped, -2 stopped), body, wavelength index, flags; int64: sort key) and chief stops (int32: entry, body, ray id; int64: sort key).
"""

from __future__ import annotations

import numpy as np
import torch

from . import kernels as K

# Ray flags: a chief ray of a scene traced as such (its stop by hardware is reported), and a ray whose segments
# are kept. Above them, in four bits each: the ray's ghost order (its Fresnel reflections; counts and powers are of
# order 0 only) and its ghost budget (the reflections it may still take and be traced).
# Above those, in ten bits each, the surfaces (index + 1, 0: none or past 1022) of its first two reflections: set by
# the host, read only from the records (ghost_via).
CHIEF, RECORD = 1, 2
ORDER_SHIFT, BUDGET_SHIFT, GHOST_MASK = 2, 6, 15
VIA_SHIFT, VIA_BITS = 10, 10


def ghost_via(order, via, k):
    """A ghost child's packed reflection surfaces (via: the parent's, bits VIA_BITS each) with surface k added,
    where its parent had taken fewer than two reflections (order). Works on numpy arrays and torch tensors."""
    mark = (k + 1) * ((k + 1) < (1 << VIA_BITS))
    return via + mark * (order < 2) * (1 << VIA_BITS) ** (order * (order < 2))


def unpack_via(via) -> np.ndarray:
    """(n, 2) surface indices of the first two reflections from packed via values (-1: none)."""
    via = np.asarray(via, dtype=np.int64)
    m = (1 << VIA_BITS) - 1
    return np.stack([(via & m) - 1, ((via >> VIA_BITS) & m) - 1], 1)
# Count and power tables, in the order the kernels index them.
COUNTS = ("hits", "clipped", "wrong", "stopped", "behind")
WEIGHTS = ("clipped", "stopped", "hit", "behind")


def layout(E: int, S: int, B: int) -> dict:
    """Offsets into the kernel's tables (see the module docstring)."""
    nb1 = max(B, 1)
    off_body = 5 * E * S
    off_esc = off_body + E * nb1
    off_tir = off_esc + E
    off_onward = off_tir + E
    off_ctr = off_onward + E
    return {"nb1": nb1, "off_body": off_body, "off_esc": off_esc, "off_tir": off_tir, "off_onward": off_onward,
            "off_ctr": off_ctr, "n_counts": off_ctr + 6, "woff_body": 4 * E * S, "n_weights": 4 * E * S + E * nb1}


class Buffer:
    """An append buffer on the device, grown before a bounce could overflow it."""

    def __init__(self, dev, widths: dict, capacity: int):
        self.dev, self.widths, self.capacity = dev, widths, max(capacity, 1)
        self.used = 0
        self.arrays = {dt: torch.empty((self.capacity, w), dtype=dt, device=dev) for dt, w in widths.items()}

    def reserve(self, more: int):
        if self.used + more <= self.capacity:
            return
        cap = max(2 * self.capacity, self.used + more)
        for dt, a in self.arrays.items():
            b = torch.empty((cap, a.shape[1]), dtype=dt, device=self.dev)
            b[:self.used] = a[:self.used]
            self.arrays[dt] = b
        self.capacity = cap

    def __getitem__(self, dt):
        return self.arrays[dt]

    def ordered(self, key, group=None) -> list:
        """The used records ordered by group, then key (device tensors over the used rows), one device array per
        type."""
        if self.used == 0:
            return [a[:0] for a in self.arrays.values()]
        order = torch.sort(key).indices
        if group is not None:
            order = order[torch.sort(group[order], stable=True).indices]
        return [a[:self.used][order] for a in self.arrays.values()]


_NP = {torch.float32: np.float32, torch.float64: np.float64, torch.int32: np.int32, torch.int64: np.int64}


def read(arrays: list) -> list[np.ndarray]:
    """Device arrays to numpy in one transfer (each copy from the GPU waits for it): their bytes are joined as int32."""
    flat = [a.contiguous().view(torch.int32).reshape(-1) if a.numel() else a.new_zeros(0, dtype=torch.int32)
            for a in arrays]
    host = torch.cat(flat).cpu().numpy() if flat else np.zeros(0, dtype=np.int32)
    out, at = [], 0
    for a, f in zip(arrays, flat):
        out.append(host[at:at + f.numel()].view(_NP[a.dtype]).reshape(a.shape))
        at += f.numel()
    return out


def bounces(launch, dev, fdt, cdt, wdt, nbin: int, st, si, n_rec: int, n_chief: int, E: int, S: int, B: int,
            max_bounces: int, max_rays: int) -> dict:
    """The bounce loop of trace._trace_batch on a GPU. Takes the launched rays on the device: st (n, 9) position,
    direction, index of the medium, power and optical path in the engine's float type fdt; si (n, 4) int32 wavelength
    index, entry, ray id and flags (CHIEF, RECORD), with the number of rays of each flag; the counts E, S, B of
    entries, (padded) surfaces and bodies; the integer and float types of the kernel's tables (cdt, wdt) and its
    power bins. `launch(st, si, path, out, child, child_path, au, af, hits, segs, chief, n, bounce)` runs one bounce
    of the n rays: it updates st and path in place and writes out (n, 2) int32 (object met, status), and for split
    rays and ghosts child (n, 5) (direction, power, index of its medium) and child_path. A ghost child has its parent's flags, one order
    more, one reflection less to take, no CHIEF, and the surface it was reflected at (VIA_SHIFT).

    Returns the tables and records that loop builds, as numpy arrays: counts (5, E, S) and weights (4, E, S) in the
    order COUNTS and WEIGHTS, body_rays and body_power (E, B), escaped, tirs and at_limit (E), notes per entry, and
    the detector hits, segments and chief stops in CPU order."""
    L = layout(E, S, B)
    nb1, off_onward, off_ctr = L["nb1"], L["off_onward"], L["off_ctr"]
    n = st.shape[0]
    path = torch.zeros(n, dtype=torch.long, device=dev)
    au = torch.zeros(L["n_counts"], dtype=cdt, device=dev)
    af = torch.zeros(L["n_weights"] * nbin, dtype=wdt, device=dev)
    hits = Buffer(dev, {fdt: 7, torch.int32: 5, torch.int64: 2}, n)
    segs = Buffer(dev, {fdt: 6, torch.int32: 6, torch.int64: 1}, 4 * n_rec)
    chief = Buffer(dev, {torch.int32: 3, torch.int64: 1}, n_chief)
    out = child = child_path = None
    onward_before, sums_before = np.zeros(E, dtype=np.int64), np.zeros(3, dtype=np.int64)
    at_limit = np.zeros(E, dtype=np.int64)
    notes: list[list[str]] = [[] for _ in range(E)]

    for bounce in range(max_bounces + 1):
        if n == 0:
            break
        if bounce == max_bounces:
            at_limit += np.bincount(si[:, 1].cpu().numpy(), minlength=E)
            break
        hits.reserve(n)
        segs.reserve(n_rec)
        chief.reserve(n_chief)
        if out is None or out.shape[0] < n:
            cap = max(n, 2 * (0 if out is None else out.shape[0]))
            out = torch.empty((cap, 2), dtype=torch.int32, device=dev)
            child = torch.empty((cap, 5), dtype=fdt, device=dev)
            child_path = torch.empty(cap, dtype=torch.long, device=dev)
        launch(st, si, path, out, child, child_path, au, af, hits, segs, chief, n, bounce)
        # The one read per bounce: what goes on, and how full the record buffers are.
        totals = np.array(au[off_onward:off_ctr + 6].tolist(), dtype=np.int64) & 0xFFFFFFFF
        onward, (hits.used, segs.used, chief.used), sums = totals[:E], totals[E:E + 3], totals[E + 3:]
        per_entry, onward_before = onward - onward_before, onward
        nkids, n_rec, n_chief = (int(x) for x in sums - sums_before)
        sums_before = sums
        nkeep = int(per_entry.sum()) - nkids
        if hits.used > hits.capacity or segs.used > segs.capacity or chief.used > chief.capacity:
            raise RuntimeError("GPU trace: a record buffer overflowed (a bug: each ray adds at most one record of "
                               "each kind per bounce, and the buffers are grown for that)")
        if nkeep == n and nkids == 0:
            continue
        status = out[:n, 1]
        split = (status == K.SPLIT) | (status == K.GHOST)
        keep = (status == K.CONTINUES) | (status == K.MONITORED) | split
        idx = keep.nonzero()[:, 0] if nkeep < n else None
        if nkids:
            kids = split.nonzero()[:, 0]
            kids = kids[torch.sort(out[kids, 0], stable=True).indices]  # children in surface order, as on the CPU
            kst = st[kids]
            kst[:, 3:6] = child[kids, :3]
            kst[:, 6] = child[kids, 4]  # a ghost stays in the medium it was reflected in
            kst[:, 7] = child[kids, 3]
            st = torch.cat([st if idx is None else st[idx], kst])
            ksi = si[kids]
            ghost = status[kids] == K.GHOST
            if bool(ghost.any()):
                f = ksi[:, 3]
                order, via = (f >> ORDER_SHIFT) & GHOST_MASK, f >> VIA_SHIFT
                via = ghost_via(order, via, out[kids, 0])
                g = ((f & ((1 << VIA_SHIFT) - 1) & ~CHIEF) + ((1 << ORDER_SHIFT) - (1 << BUDGET_SHIFT))
                     + (via << VIA_SHIFT))
                ksi[:, 3] = torch.where(ghost, g, f)
            si = torch.cat([si if idx is None else si[idx], ksi])
            path = torch.cat([path if idx is None else path[idx], child_path[kids]])
        else:
            st, si, path = st[idx], si[idx], path[idx]
        n = st.shape[0]
        if nkids:
            over = per_entry > max_rays
            if over.any():  # that trace stops here, as on the CPU
                for e in np.nonzero(over)[0]:
                    notes[e].append(f"stopped: ray count exceeded max_rays={max_rays} after beam splitting")
                alive = ~torch.from_numpy(over).to(dev)[si[:, 1].long()]
                st, si, path = st[alive], si[alive], path[alive]
                n = st.shape[0]
                fl = si[:, 3]
                n_rec, n_chief = int(((fl & RECORD) != 0).sum()), int(((fl & CHIEF) != 0).sum())

    # Records in the CPU order: detector hits by entry and surface, segments by entry, then each by bounce and index.
    # Everything comes back in one transfer.
    u, hi = hits.used, hits[torch.int32]
    h = hits.ordered(hits[torch.int64][:u, 1], hi[:u, 0].long() * S + hi[:u, 1].long())
    sg = segs.ordered(segs[torch.int64][:segs.used, 0], segs[torch.int32][:segs.used, 0])
    ch = chief.ordered(chief[torch.int64][:chief.used, 0])
    acc, w, *rest = read([au, af, *h, *sg, *ch])
    h, sg, ch = rest[:3], rest[3:6], rest[6:]
    acc = acc.astype(np.int64) & 0xFFFFFFFF
    w = w.astype(np.float64).reshape(-1, nbin).sum(-1)
    ES = E * S
    return {
        "counts": acc[:5 * ES].reshape(5, E, S),
        "body_rays": acc[5 * ES:5 * ES + E * nb1].reshape(E, nb1),
        "escaped": acc[L["off_esc"]:L["off_tir"]],
        "tirs": acc[L["off_tir"]:off_onward],
        "weights": w[:4 * ES].reshape(4, E, S),
        "body_power": w[4 * ES:].reshape(E, nb1),
        "at_limit": at_limit, "notes": notes,
        "hits": {"f": h[0].astype(np.float64), "i": h[1], "path": h[2][:, 0]},
        "segs": {"f": sg[0].astype(np.float64), "i": sg[1], "bounce": (sg[2][:, 0] >> 32) // 3},
        "chief": ch[0],
    }
