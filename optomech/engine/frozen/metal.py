"""Metal kernels of the tracer (Apple GPUs, float32): kernels.py, one thread per ray, compiled with
torch.mps.compile_shader.

One launch per bounce does what kernels.nearest and kernels.interact do on the CPU (the nearest object with
bounding-sphere culling, then what the surface does to the ray) and also the bookkeeping that trace._trace_batch does
on the host there: counts and powers per surface and per hardware body are summed on the device (atomics, summed
first across each SIMD group), and detector hits, ray segments and chief rays stopped by hardware are appended to
buffers on the device, each with a key (bounce, index of the ray in that bounce) that puts them back in the CPU
order at the end. The host side, shared with the CUDA engine, is gpu.bounces: the ray state stays on the device, and
the host reads a handful of numbers once per bounce (how many rays go on, how many were split) to size the next one. Geometry is the packed layout of kernels.pack_geometry,
index_table and stack, so the batches are the ones trace_many builds: each ray carries its batch entry, and
through it its scene.

Each Metal function names its CPU counterpart in kernels.py; a change to the physics is made in both places
(kernels.py, which cuda.py shares, and here), and tests/test_metal.py holds this engine to the CPU one.
"""

from __future__ import annotations

from pathlib import Path
from string import Template

import numpy as np
import torch

from . import gpu
from . import kernels as K
from .gpu import BUDGET_SHIFT, CHIEF, COUNTS, GHOST_MASK, ORDER_SHIFT, RECORD, WEIGHTS  # noqa: F401 - shared with cuda.py

# Power sums go into this many bins per counter (by SIMD group), summed in float64 at the end: float32 atomics
# summing a million rays into one number would lose digits.
NBIN = 16

_SOURCE = Template("".join(Path(__file__).with_name(name).read_text()
                           for name in ("geometry.metal", "bounce.metal")))


def available() -> bool:
    """Whether the Metal kernels can run here: an MPS device and a torch that compiles Metal shaders."""
    try:
        return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")
    except Exception:  # noqa: BLE001 - any failure to query means no Metal
        return False


_LIBRARIES: dict[int, object] = {}


def source(max_surfaces: int) -> str:
    """The Metal source, with the column layout and codes of kernels.py, for scenes of up to max_surfaces surfaces."""
    from . import wave as wavemod

    names = {n: getattr(K, n) for n in ("NF", "NI", "NB", "O", "R0", "C", "K1", "APRAD", "STOPRAD", "EDGE0", "EDGE1",
                                        "REFL", "TRANS", "FOCAL", "AP0", "AP1", "BR2", "I_KIND", "I_SHAPE", "I_NASPH",
                                        "I_NPOLY", "B_C", "B_AX", "B_H", "B_ROUND", "B_BORE", "B_BOREZ",
                                        "B_BOREEND", "B_BR2", "NTAB_COLS", "CONTINUES", "ESCAPED", "BLOCKED", "RING", "EDGE_STOP",
                                        "DETECTED", "FROM_BEHIND", "MONITORED", "ABSORBED", "SPLIT", "GHOST")}
    names.update({f"K_{kind.upper()}": code for kind, code in K.KIND.items()})
    return _SOURCE.substitute(names, MAXS=max_surfaces, SAMPLES=K.ASPHERE_SAMPLES, BISECTIONS=K.ASPHERE_BISECTIONS,
                              PATH_MULT=wavemod.PATH_MULTIPLIER, PATH_MOD=wavemod.PATH_MODULUS,
                              F_CHIEF=CHIEF, F_RECORD=RECORD, ORDER_SHIFT=ORDER_SHIFT, BUDGET_SHIFT=BUDGET_SHIFT,
                              GHOST_MASK=GHOST_MASK)


def library(n_surfaces: int):
    """The compiled kernels for scenes of up to n_surfaces surfaces (compiled once per size class)."""
    size = max(16, -(-n_surfaces // 16) * 16)
    lib = _LIBRARIES.get(size)
    if lib is None:
        lib = _LIBRARIES[size] = torch.mps.compile_shader(source(size))
    return lib


def bounces(st, si, n_rec: int, n_chief: int, ent_geo, n_surf, n_body, SF, SI, SA, SP, BF, NTAB, E: int,
            max_bounces: int, max_rays: int, escape_length: float, eps: float, cull: bool) -> dict:
    """The bounce loop of trace._trace_batch on an Apple GPU (gpu.bounces, with this module's kernel). Takes the
    launched rays on the device: st (n, 9) float32 position, direction, index of the medium, power and optical path;
    si (n, 4) int32 wavelength index, entry, ray id and flags (CHIEF, RECORD), with the number of rays of each flag;
    and the stacked geometry (numpy). Returns what gpu.bounces returns."""
    dev = torch.device("mps")
    S, B = SF.shape[1], BF.shape[1]
    lib = library(S)
    f32, i32 = np.float32, np.int32
    floats = [SF, SA, SP, BF, NTAB]
    offs = np.cumsum([0] + [a.size for a in floats])
    gf = torch.from_numpy(np.concatenate([a.astype(f32).ravel() for a in floats])).to(dev)
    ints = [np.zeros(20, dtype=i32), SI.astype(i32).ravel(), n_surf.astype(i32), n_body.astype(i32),
            ent_geo.astype(i32)]
    ioffs = np.cumsum([0] + [a.size for a in ints])
    ints[0][2:] = [S, B, SA.shape[2], SP.shape[2], NTAB.shape[2], E, int(cull), offs[1], offs[2], offs[3], offs[4],
                   ioffs[2], ioffs[3], ioffs[4], ioffs[1], 0, 0, NBIN]  # P, the kernel's parameters
    gi = torch.from_numpy(np.concatenate(ints)).to(dev)

    def launch(st, si, path, out, child, child_path, au, af, hits, segs, chief, n, bounce):
        lib.bounce(st, si, path, gf, gi, out, child, child_path, au, af,
                   hits[torch.float32], hits[torch.int32], hits[torch.int64],
                   segs[torch.float32], segs[torch.int32], segs[torch.int64],
                   chief[torch.int32], chief[torch.int64], n, bounce, hits.capacity, segs.capacity, chief.capacity,
                   float(eps), float(escape_length), threads=n)

    return gpu.bounces(launch, dev, torch.float32, torch.int32, torch.float32, NBIN, st, si, n_rec, n_chief, E, S, B,
                       max_bounces, max_rays)
