"""CUDA kernels of the tracer (NVIDIA GPUs), built with Numba's CUDA target (the numba-cuda package, the `cuda`
extra) from the same Python source as the CPU kernels.

The physics is not copied: the per-ray functions of kernels.py (kernels.PHYSICS) are compiled again as CUDA device
functions, with their globals rebound so that the float type F is float32 (the default, as on the other GPUs) or
float64 (NVIDIA GPUs have it: slow on consumer cards, fast on datacenter ones). What this module adds is the kernel
entry point `_bounce` (one thread per ray, one launch per bounce: kernels.nearest, then kernels.interact, then the
bookkeeping of trace._trace_batch) and the device-side tallies and append buffers. The host side is gpu.bounces,
shared with the Metal engine: the ray state stays on the device (torch tensors), counts and powers are summed on the
device (integer atomics, and float64 atomics into gpu bins), there is one host read per bounce, and the records are
sorted into the CPU order at the end. Batches (trace_many, the wave neighbour traces, the optimizer's trial scenes) go
through in one launch per bounce, each ray carrying its batch entry.

Without a GPU the kernels run in Numba's CUDA simulator (NUMBA_ENABLE_CUDASIM=1): pure Python, one thread per ray, so
only for small ray counts. It checks the kernel logic and the host side, not float32 rounding, speed, the atomics
under contention or the compiled code (see tests/test_cuda.py).
"""

from __future__ import annotations

import math  # noqa: F401 - in the kernel's namespace
from types import FunctionType

import numpy as np
import torch

from . import gpu
from . import kernels as K
from .gpu import BUDGET_SHIFT, CHIEF, GHOST_MASK, ORDER_SHIFT, RECORD

# Power sums go into this many bins per counter (by thread index), against contention on one address.
NBIN = 16
# Threads per block (fewer in the simulator, where each is a Python thread).
THREADS = 128
SIM_THREADS = 32


def _numba_cuda():
    from numba import cuda

    return cuda


def simulated() -> bool:
    """Whether Numba's CUDA target is its simulator (NUMBA_ENABLE_CUDASIM=1 when numba.cuda was first imported)."""
    return _numba_cuda().jit.__module__.startswith("numba.cuda.simulator")


def available() -> bool:
    """Whether the CUDA kernels can run here: numba-cuda with an NVIDIA GPU that torch sees too, or the simulator."""
    try:
        cuda = _numba_cuda()
        if simulated():
            return True
        return bool(cuda.is_available()) and torch.cuda.is_available()
    except Exception:  # noqa: BLE001 - no numba-cuda, no driver, no GPU: no CUDA
        return False


def _rebind(f, namespace: dict):
    """The same function (the same code object) with its globals looked up in `namespace`."""
    g = FunctionType(f.__code__, namespace, f.__name__, f.__defaults__, f.__closure__)
    g.__qualname__ = f.__qualname__
    return g


def physics(F, jit) -> dict:
    """kernels.py's namespace with the per-ray physics (kernels.PHYSICS) rebound to the float type F and compiled by
    `jit` (cuda.jit(device=True), numba.njit, or nothing for the simulator). Constants follow F: inf, and Newton's
    tolerance on an asphere (1e-4 in float32, as in the Metal code)."""
    ns = dict(K.__dict__)
    ns.update(F=F, _INF=F(np.inf), NEWTON_TOL=F(1e-9 if F is np.float64 else 1e-4))
    for name in K.PHYSICS:
        ns[name] = jit(_rebind(getattr(K, name).py_func, ns))
    return ns


# ------------------------------------------------------------------------------------------------- kernel
#
# _tally, _append and _bounce are compiled from a namespace (kernel() below) that adds to this module's globals the
# physics of kernels.py, the float type F and MAXS, the largest surface count of the scenes it serves.


def _tally(au, af, ci, wi, v, b):
    """Adds 1 to counter ci, and v to power counter wi (wi < 0: none) in bin b."""
    cuda.atomic.add(au, ci, 1)
    if wi >= 0:
        cuda.atomic.add(af, wi * NBIN + b, F64(v))


def _append(au, ci):
    """A slot in an append buffer, from its counter ci."""
    return cuda.atomic.add(au, ci, 1)


def _bounce(st, ri, path, SF, SI, SA, SP, BF, NTAB, ent_geo, n_surf, n_body, out, child, child_path, au, af,
            hit_f, hit_i, hit_l, seg_f, seg_i, seg_l, chief_i, chief_l,
            n, bounce, cap_hits, cap_segs, cap_chief, E, cull, eps, escape_length):
    """One bounce of every ray: kernels.nearest, then kernels.interact, then the bookkeeping of trace._trace_batch.
    st: (n, 9) position, direction, index of the medium, power, optical path; ri: (n, 4) wavelength index, entry, ray
    id, flags; path: (n) path key. The ray's new state is written back in place. The tables and buffers are those of
    gpu.bounces."""
    i = cuda.grid(1)
    if i >= n:
        return
    S, B = SF.shape[1], BF.shape[1]
    px, py, pz, dx, dy, dz = st[i, 0], st[i, 1], st[i, 2], st[i, 3], st[i, 4], st[i, 5]
    nm, pw, op = st[i, 6], st[i, 7], st[i, 8]
    wi, e, rid, fl = ri[i, 0], ri[i, 1], ri[i, 2], ri[i, 3]
    pth = path[i]
    gord = (fl >> ORDER_SHIFT) & GHOST_MASK  # the ray's ghost order: counts and powers are of order 0 only
    pri = gord == 0
    g = ent_geo[e]
    sf, si, sa, sp, bf, ntab = SF[g], SI[g], SA[g], SP[g], BF[g], NTAB[g]

    # kernels.nearest
    clip = cuda.local.array(MAXS, F)
    bt, bk = _nearest_ray(px, py, pz, dx, dy, dz, n_surf[g], n_body[g], eps, cull, sf, si, sa, sp, bf, clip)
    # kernels.interact
    (status, hx, hy, hz, ox, oy, oz, nn, npw, no, npath, cx, cy, cz, cpw, cpath, r0, r1, r2, r3, r4, wrong,
     tir) = _interact_ray(bk, bt, px, py, pz, dx, dy, dz, nm, pw, op, wi, pth, ((fl >> BUDGET_SHIFT) & GHOST_MASK) > 0,
                         PATH_MULT, PATH_MOD, sf, si, sa, ntab)
    st[i, 0], st[i, 1], st[i, 2], st[i, 3], st[i, 4], st[i, 5] = hx, hy, hz, ox, oy, oz
    st[i, 6], st[i, 7], st[i, 8] = nn, npw, no
    path[i] = npath
    out[i, 0], out[i, 1] = bk, status
    split = status == SPLIT_ or status == GHOST_
    if split:
        child[i, 0], child[i, 1], child[i, 2], child[i, 3], child[i, 4] = cx, cy, cz, cpw, nm  # nm: its medium
        child_path[i] = cpath

    # Counts and powers (trace._trace_batch's tables), by entry and surface or body; powers binned by thread.
    b = i % NBIN
    nb1 = B if B > 1 else 1  # max(B, 1), without the builtin (see kernels._max)
    off_body = 5 * E * S
    off_esc = off_body + E * nb1
    off_tir = off_esc + E
    off_onward = off_tir + E
    off_ctr = off_onward + E
    woff_body = 4 * E * S
    hit = bk >= 0 and bk < S
    kk = bk if hit else 0
    if pri:
        for k in range(S):
            if clip[k] < bt:
                _tally(au, af, (1 * E + e) * S + k, (0 * E + e) * S + k, pw, b)
        if status == ESCAPED_:
            _tally(au, af, off_esc + e, -1, pw, b)
        if status == BLOCKED_:
            _tally(au, af, off_body + e * nb1 + bk - S, woff_body + e * nb1 + bk - S, pw, b)
        if status == RING_:
            _tally(au, af, (3 * E + e) * S + kk, (1 * E + e) * S + kk, pw, b)
        if hit and status != RING_:
            _tally(au, af, (0 * E + e) * S + kk, (2 * E + e) * S + kk, pw, b)
        if status == FROM_BEHIND_:
            _tally(au, af, (4 * E + e) * S + kk, (3 * E + e) * S + kk, pw, b)
        if wrong:
            _tally(au, af, (2 * E + e) * S + kk, -1, pw, b)
        if tir:
            _tally(au, af, off_tir + e, -1, pw, b)
    # Rays that go on to the next bounce, per entry (a split ray counts twice: its cap on the ray count), and in all:
    # the children split off (ghosts too), and the rays of each flag (a ghost child is no chief ray). Running totals:
    # the host takes differences.
    goes = status == CONTINUES_ or status == MONITORED_ or split
    if goes:
        more = 2 if split else 1
        cuda.atomic.add(au, off_onward + e, more)
        if split:
            cuda.atomic.add(au, off_ctr + 3, 1)
        if (fl & F_RECORD) != 0:
            cuda.atomic.add(au, off_ctr + 4, more)
        if (fl & F_CHIEF) != 0:
            cuda.atomic.add(au, off_ctr + 5, 2 if status == SPLIT_ else 1)

    # Records, each with its key: (bounce, kind of segment, index of the ray in this bounce) sorts them into the
    # CPU order.
    ii = I64(i)
    if status == DETECTED_ or status == MONITORED_:
        slot = _append(au, off_ctr)
        if slot < cap_hits:
            hit_f[slot, 0], hit_f[slot, 1], hit_f[slot, 2], hit_f[slot, 3], hit_f[slot, 4] = r0, r1, r2, r3, r4
            hit_f[slot, 5], hit_f[slot, 6] = no, pw
            hit_i[slot, 0], hit_i[slot, 1], hit_i[slot, 2], hit_i[slot, 3], hit_i[slot, 4] = e, bk, wi, rid, fl
            hit_l[slot, 0], hit_l[slot, 1] = npath, (bounce << 32) | ii
    if (fl & F_RECORD) != 0:
        slot = _append(au, off_ctr + 1)
        if slot < cap_segs:
            if status == BLOCKED_:
                cls, ex, ey, ez, surf, body = 0, px + bt * dx, py + bt * dy, pz + bt * dz, -2, bk - S
            elif status == ESCAPED_:
                cls, ex, ey, ez = 1, px + dx * escape_length, py + dy * escape_length, pz + dz * escape_length
                surf, body = -1, -1
            else:
                cls, ex, ey, ez, surf, body = 2, hx, hy, hz, bk, -1
            seg_f[slot, 0], seg_f[slot, 1], seg_f[slot, 2] = px, py, pz
            seg_f[slot, 3], seg_f[slot, 4], seg_f[slot, 5] = ex, ey, ez
            seg_i[slot, 0], seg_i[slot, 1], seg_i[slot, 2], seg_i[slot, 3], seg_i[slot, 4] = e, rid, surf, body, wi
            seg_i[slot, 5] = fl
            seg_l[slot, 0] = ((bounce * 3 + cls) << 32) | ii
    if status == BLOCKED_ and (fl & F_CHIEF) != 0:
        slot = _append(au, off_ctr + 2)
        if slot < cap_chief:
            chief_i[slot, 0], chief_i[slot, 1], chief_i[slot, 2] = e, bk - S, rid
            chief_l[slot, 0] = (bounce << 32) | ii


_KERNELS: dict = {}


def size_class(n_surfaces: int) -> int:
    """Kernels are compiled for scenes of up to this many surfaces (multiples of 16), once per size and float type."""
    return max(16, -(-n_surfaces // 16) * 16)


def kernel(F, max_surfaces: int):
    """The bounce kernel for float type F (np.float32 or np.float64) and scenes of up to max_surfaces surfaces:
    _bounce and its helpers compiled from this module's source and the physics of kernels.py, rebound to F."""
    from . import wave as wavemod

    key = (np.dtype(F).name, max_surfaces, simulated())
    if key in _KERNELS:
        return _KERNELS[key]
    cuda = _numba_cuda()
    sim = simulated()
    device = (lambda f: f) if sim else cuda.jit(device=True)  # the simulator runs plain Python
    phys = physics(F, device)
    ns = dict(globals())
    ns.update({name: phys[name] for name in ("_nearest_ray", "_interact_ray")})
    ns.update(cuda=cuda, F=F, F64=np.float64, I64=np.int64, MAXS=max_surfaces, NBIN=NBIN,
              PATH_MULT=wavemod.PATH_MULTIPLIER, PATH_MOD=wavemod.PATH_MODULUS, F_CHIEF=CHIEF, F_RECORD=RECORD,
              CONTINUES_=K.CONTINUES, ESCAPED_=K.ESCAPED, BLOCKED_=K.BLOCKED, RING_=K.RING, DETECTED_=K.DETECTED,
              FROM_BEHIND_=K.FROM_BEHIND, MONITORED_=K.MONITORED, SPLIT_=K.SPLIT, GHOST_=K.GHOST,
              ORDER_SHIFT=ORDER_SHIFT, BUDGET_SHIFT=BUDGET_SHIFT, GHOST_MASK=GHOST_MASK)
    for name in ("_tally", "_append"):
        ns[name] = device(_rebind(globals()[name], ns))
    k = _KERNELS[key] = cuda.jit(_rebind(_bounce, ns))
    return k


# --------------------------------------------------------------------------------------------------- host


def host_device() -> torch.device:
    """Where the ray state lives: the GPU, or the CPU when the kernels run in the simulator."""
    return torch.device("cpu") if simulated() else torch.device("cuda")


class _ReadOnly:
    """A numpy array the simulator passes to the kernel as it is: it wraps every array argument in an object that
    makes each element read a few Python calls, which would be most of the simulation's time for the geometry."""

    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def __getitem__(self, i):
        return self.a[i]


class _Args:
    """Kernel arguments from torch tensors: numpy views in the simulator, CUDA arrays (no stream sync) on a GPU.
    Nothing is cached: a wrapper holds its tensor, and the ray arrays are replaced every bounce, so keeping wrappers
    would keep every bounce's arrays in GPU memory until the trace ends. Wrapping is cheap next to a launch."""

    def __init__(self):
        self.sim = simulated()

    def __call__(self, t):
        if self.sim:
            return t.numpy()
        return _numba_cuda().as_cuda_array(t, sync=False)


def bounces(st, si, n_rec: int, n_chief: int, ent_geo, n_surf, n_body, SF, SI, SA, SP, BF, NTAB, E: int,
            max_bounces: int, max_rays: int, escape_length: float, eps: float, cull: bool, dtype: str = "float32"
            ) -> dict:
    """The bounce loop of trace._trace_batch on an NVIDIA GPU (gpu.bounces, with this module's kernel). Takes the
    launched rays on host_device(): st (n, 9) position, direction, index of the medium, power and optical path in
    `dtype`; si (n, 4) int32 wavelength index, entry, ray id and flags (CHIEF, RECORD), with the number of rays of each
    flag; and the stacked geometry (numpy). Returns what gpu.bounces returns."""
    cuda = _numba_cuda()
    dev = host_device()
    F, fdt = {"float32": (np.float32, torch.float32), "float64": (np.float64, torch.float64)}[dtype]
    S = SF.shape[1]
    kern = kernel(F, size_class(S))
    arg = _Args()

    def put(a, dt):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=dt)).to(dev)

    geo = [arg(put(a, F)) for a in (SF,)] + [arg(put(SI, np.int32))] + [arg(put(a, F)) for a in (SA, SP, BF, NTAB)]
    tables = [arg(put(a, np.int32)) for a in (ent_geo, n_surf, n_body)]
    if arg.sim:  # read only in the kernel
        geo, tables = [_ReadOnly(a) for a in geo], [_ReadOnly(a) for a in tables]
    tpb = SIM_THREADS if arg.sim else THREADS

    def launch(st, si, path, out, child, child_path, au, af, hits, segs, chief, n, bounce):
        stream = None
        if not arg.sim:
            ptr = torch.cuda.current_stream().cuda_stream
            stream = cuda.external_stream(ptr) if ptr else cuda.default_stream()
        cfg = kern[(n + tpb - 1) // tpb, tpb] if stream is None else kern[(n + tpb - 1) // tpb, tpb, stream]
        cfg(arg(st), arg(si), arg(path), *geo, *tables, arg(out), arg(child), arg(child_path), arg(au), arg(af),
            arg(hits[fdt]), arg(hits[torch.int32]), arg(hits[torch.int64]),
            arg(segs[fdt]), arg(segs[torch.int32]), arg(segs[torch.int64]),
            arg(chief[torch.int32]), arg(chief[torch.int64]),
            np.int64(n), np.int64(bounce), np.int64(hits.capacity), np.int64(segs.capacity),
            np.int64(chief.capacity), np.int64(E), bool(cull), F(eps), F(escape_length))

    return gpu.bounces(launch, dev, fdt, torch.int64, torch.float64, NBIN, st, si, n_rec, n_chief, E, S,
                       BF.shape[1], max_bounces, max_rays)
