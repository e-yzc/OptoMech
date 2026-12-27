"""Check every bounce and time the largest packet per kernel and the complete optical trace.

Run from the repository root with uv run --with ./native benchmarks/native/trace_bench.py.
Packet replay excludes JIT, packing and checks. Trace times include packing and bookkeeping.
"""

import inspect
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numba
import numpy as np

from optomech import load_scene
from optomech._native import backend
from optomech.engine import kernels as K
from optomech.engine.trace import trace_many
from optomech.scene.build import set_rays

ROOT = Path(__file__).resolve().parents[2]
FIRST_OUTPUT = {"nearest": "best_t", "interact": "new_pos", "interact_pol": "new_pos", "orders": "out_flag"}


def workloads():
    def sized(name):
        scene = load_scene(ROOT / f"examples/{name}.yaml")
        set_rays(scene, 16384)
        return scene

    # Mixed linear and indexed search, monitor coincidence checks, hardware, clipping and ghosts.
    yield "mixed", [sized("shaped_apertures"), sized("clipped_beam"), sized("spectrometer")], 1
    yield "indexed", [load_scene(ROOT / "optomech/view/static/examples/confocal_spectrometer.yaml")], 0
    # Explicit polarization on the grating exercises order fields as well as the splitter.
    grating = sized("spectrometer")
    polar = sized("polarization")
    for source in grating.sources:
        source.polarization = polar.sources[0].polarization
        source.polarization_given = True
    yield "polarized", [polar, grating], 0


def masks(name, a):
    """Only rows written by the reference kernel have defined values."""
    if name == "nearest":
        gorder = a["gorder"]
        direct = gorder == 0 if gorder.size else slice(0, 0)
        return {"clipped": direct, "coincident": slice(0, len(a["pos"]))}
    if name == "orders":
        rows = a["rows"]
        count = a["SI"][a["geo"][rows], a["best_k"][rows], K.I_NORD]
        active = np.arange(K.NORD_MAX) < count[:, None]
        return {key: active for key in a if key.startswith("out_") and key != "out_flag"}
    child = np.isin(a["status"], (K.SPLIT, K.GHOST, K.DIFFRACTED))
    return {"child_dir": child, "child_path": child, "child_power": child, "child_field": child,
            "rec": np.isin(a["status"], (K.DETECTED, K.MONITORED))}


def capture(name, ext, packets):
    ref = getattr(K, name)
    cpp = getattr(ext, name)
    keys = tuple(inspect.signature(ref.py_func).parameters)
    outputs = keys[keys.index(FIRST_OUTPUT[name]):]
    if name == "nearest":
        outputs = ("best_t", "best_k", "clipped", "coincident")  # exclude scratch and ghost flags

    def check(*args):
        a = dict(zip(keys, args, strict=True))
        b = a.copy()
        if name == "nearest":
            for key in ("scratch", "hit_scratch"):
                b[key] = np.full_like(a[key], np.nan)
        for key in outputs:
            buf = a[key]
            buf.fill({"f": np.nan, "i": -101, "b": False}[buf.dtype.kind])
            b[key] = buf.copy()
        ref(*args)
        # A Boolean has no unused sentinel. Force every active flag to be written.
        for key in outputs:
            if a[key].dtype.kind == "b":
                np.logical_not(a[key], out=b[key])
        cpp(*b.values(), numba.get_num_threads())
        active = masks(name, a)
        for key in outputs:
            take = active.get(key, slice(None))
            actual, expected = b[key][take], a[key][take]
            where = f"{name}.{key} on {len(args[0])} rows"
            if expected.dtype.kind == "f":
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, strict=True, err_msg=where)
            else:
                np.testing.assert_array_equal(actual, expected, strict=True, err_msg=where)
        if name not in packets or len(args[0]) > len(packets[name][keys[0]]):
            # Some arrays are reused or updated after this bounce.
            packets[name] = {k: x.copy() if isinstance(x, np.ndarray) else x for k, x in a.items()}

    return check


def replay(name, args, ext, workers):
    ref, cpp = getattr(K, name), getattr(ext, name)
    return measure((lambda: ref(*args), lambda: cpp(*args, workers)), 16)


def measure(calls, repeats):
    samples = ([], [])
    for call in calls:
        call()
    for i in range(repeats):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            calls[j]()
            samples[j].append((perf_counter_ns() - start) / 1e6)
    return tuple(map(median, samples))


def trace_times(scenes, ghosts):
    def run(mode):
        os.environ["OPTOMECH_BACKEND"] = mode
        trace_many(scenes, device="cpu", record_segments=False, ghost_order=ghosts)

    try:
        return measure((lambda: run("numba"), lambda: run("cpp")), 6)
    finally:
        os.environ["OPTOMECH_BACKEND"] = "numba"


def main():
    os.environ["OPTOMECH_BACKEND"] = "cpp"
    ext = backend()
    os.environ["OPTOMECH_BACKEND"] = "numba"
    for workers in sorted({1, min(4, numba.config.NUMBA_NUM_THREADS)}):
        numba.set_num_threads(workers)
        print(f"Threads {workers} (ms)                    rows      Numba        C++  speedup")
        for label, scenes, ghosts in workloads():
            packets = {}
            hooks = {name: capture(name, ext, packets) for name in FIRST_OUTPUT}
            with patch.multiple(K, **hooks):
                trace_many(scenes, device="cpu", record_segments=False, ghost_order=ghosts)
            search = packets["nearest"]
            if label == "indexed":
                assert search["n_nodes"].any()
            if label == "mixed":
                assert "interact" in packets and "orders" in packets and search["coincident"].size
                assert search["n_nodes"].any() and not search["n_nodes"].all()
            if label == "polarized":
                assert "interact_pol" in packets and packets["orders"]["pol"]
            for name, packet in packets.items():
                args = tuple(packet.values())
                ref, cpp = replay(name, args, ext, workers)
                print(f"{label:12} {name:16} {len(args[0]):8} {ref:10.4f} {cpp:10.4f} {ref / cpp:7.2f}x")
            ref, cpp = trace_times(scenes, ghosts)
            print(f"{label:12} {'full trace':16} {'':8} {ref:10.4f} {cpp:10.4f} {ref / cpp:7.2f}x")


if __name__ == "__main__":
    main()
