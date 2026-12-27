"""Run with uv run --with ./native benchmarks/native/bookkeeping.py.

Check every bounce with segment history enabled. Replay the largest tally and
segment packets, and the offspring and regroup packets with the most children.
The hybrid trace keeps these four kernels on Numba and runs the rest on C++.
"""

import inspect
import os
from contextlib import nullcontext
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numba
import numpy as np
from trace_bench import workloads

from optomech._native import backend
from optomech.engine import kernels as K
from optomech.engine.trace import trace_many

KERNELS = ("tally", "segments", "offspring", "regroup")
TOTALS = tuple(inspect.signature(K.tally.py_func).parameters).index("n_hits")


def fresh(name, args):
    """Only tally updates its inputs. Start each independent run with the same accumulated totals."""
    if name == "tally":
        return args[:TOTALS] + tuple(a.copy() for a in args[TOTALS:])
    return args


def capture(name, ext, packets):
    ref, cpp = getattr(K, name), getattr(ext, name)

    def check(*args):
        initial = fresh(name, args)
        native = fresh(name, initial)
        expected = ref(*args)
        actual = cpp(*native)
        where = f"{name} on {len(args[0])} rays"
        for j, (a, b) in enumerate(zip(actual, expected, strict=True)):
            np.testing.assert_array_equal(a, b, strict=True, err_msg=f"{where}, output {j}")
        if name == "tally":
            for j in range(TOTALS, len(args)):
                np.testing.assert_array_equal(native[j], args[j], strict=True, err_msg=f"{where}, accumulator {j}")
        children = len(expected[3]) if name == "offspring" else len(expected[-1]) if name == "regroup" else 0
        score = (children, len(args[0]))
        if name not in packets or score > packets[name][0]:
            saved = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in initial)
            packets[name] = score, saved
        return expected

    return check


def measure(prepare, modes, repeats):
    """Interleave warm runs. Copying inputs and changing implementations are outside the timer."""
    samples = {mode: [] for mode in modes}
    for i in range(repeats + 1):
        # Rotate all three backends through first, middle and last position.
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            context, call, args = prepare(mode)
            with context:
                start = perf_counter_ns()
                call(*args)
                elapsed = perf_counter_ns() - start
            if i:
                samples[mode].append(elapsed / 1e6)
    return tuple(median(s) for s in samples.values())


def benchmark(label, scenes, ghosts, ext):
    def run():
        trace_many(scenes, device="cpu", record_segments=True, ghost_order=ghosts)

    packets = {}
    hooks = {name: capture(name, ext, packets) for name in KERNELS}
    os.environ["OPTOMECH_BACKEND"] = "numba"
    with patch.multiple(K, **hooks):
        run()
    if label == "mixed":
        # Replay a packet containing both Fresnel and grating children.
        _, regroup = packets["regroup"]
        status = K.regroup(*regroup)[-1]
        assert K.GHOST in status and K.DIFFRACTED in status
        del regroup

    print(f"{label:12}      rows  children      Numba        C++  speedup")
    for name in KERNELS:
        (children, rows), packet = packets[name]

        def prepare(mode):
            kernel = getattr(K if mode == "numba" else ext, name)
            return nullcontext(), kernel, fresh(name, packet)

        ref, cpp = measure(prepare, ("numba", "cpp"), 16)
        print(f"{name:12} {rows:9} {children:9} {ref:10.4f} {cpp:10.4f} {ref/cpp:7.2f}x")
    packets.clear()

    def trace_case(mode):
        os.environ["OPTOMECH_BACKEND"] = "numba" if mode == "numba" else "cpp"
        context = nullcontext()
        if mode == "hybrid":
            context = patch.multiple(ext, **{name: getattr(K, name) for name in KERNELS})
        return context, run, ()

    ref, hybrid, cpp = measure(trace_case, ("numba", "hybrid", "cpp"), 6)
    print(f"Trace (ms)   Numba {ref:.2f}   hybrid {hybrid:.2f}   C++ {cpp:.2f}   "
          f"vs Numba {ref/cpp:.2f}x   vs hybrid {hybrid/cpp:.2f}x")


def main():
    os.environ["OPTOMECH_BACKEND"] = "cpp"
    ext = backend()
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    print(f"Warm medians (ms), {numba.get_num_threads()} threads for the parallel ray kernels")
    for label, scenes, ghosts in workloads():
        benchmark(label, scenes, ghosts, ext)


if __name__ == "__main__":
    main()
