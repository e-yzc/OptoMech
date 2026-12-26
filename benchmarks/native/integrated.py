"""Warm dispatch timings. Run from the repository root with uv run --with ./native benchmarks/native/integrated.py."""

import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from workloads import turn

from optomech import load_scene, trace, wave
from optomech.engine.trace import _carry, _turns
from optomech.wave.field import _grid


def measure(name, run):
    samples = {"numba": [], "cpp": []}
    results = []
    for backend in samples:
        os.environ["OPTOMECH_BACKEND"] = backend
        results.append(run())
    for actual, reference in zip(*results, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-10)
    for i in range(16):
        for backend in (samples if i % 2 else reversed(samples)):
            os.environ["OPTOMECH_BACKEND"] = backend
            start = perf_counter_ns()
            run()
            samples[backend].append((perf_counter_ns() - start) / 1e6)
    ref, cpp = map(median, samples.values())
    print(f"{name:20} {ref:10.4f} {cpp:10.4f} {ref / cpp:7.2f}x")


def transport(n):
    (v, a, b, counts, status, hit, tir, si), _ = turn(n)
    args = counts, v, a, b, status.astype(np.int8), hit, np.zeros_like(hit), tir.astype(bool), si[None]
    measure(f"turn {n}", lambda: _turns(*args, None)[:2])
    measure(f"carry {n}", lambda: (_carry(v, a, b, args[7]),))


def main():
    os.environ["OPTOMECH_BACKEND"] = "numba"
    scene = load_scene(Path(__file__).resolve().parents[2] / "examples/fiber_to_fiber.yaml")
    (beam,) = wave.groups(trace(scene, device="cpu").detector_hits["fiber_out"])
    pts, _ = _grid(*wave.moments(beam).window, 128)
    for workers in sorted({1, min(4, numba.config.NUMBA_NUM_THREADS)}):
        numba.set_num_threads(workers)
        print(f"Threads {workers} (ms)            Numba        C++  speedup")
        transport(4096)
        transport(262144)
        measure("fibre + gradient", lambda: wave.field(beam, pts, grad=True))


if __name__ == "__main__":
    main()
