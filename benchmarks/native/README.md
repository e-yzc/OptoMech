# Native optical kernel prototypes on Apple M5

Archived measurements from the [dual-engine checkout](https://github.com/e-yzc/OptoMech/tree/8735c9757f7ce420ff5c878dfdcb82abccedb1ce). Run the commands below in that checkout.

C++ is the strongest candidate for a first integration experiment on this Mac.
The scalar fibre field and both derivatives took 46.49 ms with four workers,
down from 60.67 ms in production Numba. That saves 14.17 ms per evaluation.
For geometry, specializing the existing Numba implementation captured almost
all of the observed gain. The prototypes leave the shipping engine unchanged.

## Warm results

Median milliseconds per call over 15 interleaved trials. Each cell shows
**one worker / four workers**. Lower is better. The [raw samples](m5.json)
include individual trials, maximum errors, compiler versions and platform details.

| Workload | Production Numba | C++ | Rust | Blood |
| --- | ---: | ---: | ---: | ---: |
| Nearest, 65,536 rays | 21.82 / 6.86 | 12.19 / 3.69 | 12.23 / 3.68 | 11.92 / 3.64 |
| Turn, 262,144 rays | 1.699 / 0.661 | 1.399 / 0.543 | 1.625 / 0.614 | 1.596 / 0.612 |
| Turn, 4,096 rays | 0.058 / 0.057 | 0.013 / 0.060 | 0.016 / 0.059 | 0.015 / 0.059 |
| Synthetic field, 256 beamlets | 63.36 / 22.65 | 47.03 / 16.72 | 59.18 / 21.24 | 63.20 / 22.32 |
| Fibre field, 798 beamlets | 174.65 / 60.67 | 133.13 / 46.49 | 160.51 / 57.15 | 174.60 / 60.74 |

- **Nearest** uses the engine's packed spatial index over 64 parallel circular
  mirror faces. All implementations reuse the previous hit within 32-ray runs.
  The native prototypes specialize the plane equation and omit the general
  surface dispatcher, body tests, clipping reports and monitor handling.
  [Numba with the same specialization](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/benchmarks/native/control.py) took **12.11 / 3.68 ms**.
  Four-worker interquartile ranges overlapped across these four specialized
  implementations. The small differences don't justify ranking them.
- **Turn** updates reflection counts and transports a unit launch axis using
  the status, surface kind and total internal reflection flag. Native code
  assumes one geometry. It covers the projection and zero-norm fallbacks.
  For small batches a single native call avoided the thread scheduling overhead.
- **Field** evaluates the scalar complex Gaussian sum and both transverse
  derivatives at 128 × 128 points in double precision. The real input comes
  from the receiving detector in [the fibre example](../../examples/fiber_to_fiber.yaml)
  using the fitted moments window. Tracing, fitting, image rendering and
  coupling are outside the timed region. The prototypes omit the polarized
  Jones branches. On this build, nm showed combined sine/cosine calls in the
  C++ and Rust libraries and separate calls in Blood. This alone cannot
  establish why their times differ.

The production references are nearest and turn in
[engine/kernels.py](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/optomech/engine/kernels.py) and the scalar path of
[field.py](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/optomech/wave/field.py). All backends use the same inputs
and preallocated NumPy outputs. Each library exports the same pointer/length
interface. Python ctypes calls release the GIL. At four workers a persistent
Python thread pool submits four disjoint chunks for each native call. Numba
uses its own parallel scheduler. Dispatch and waiting are timed. Worker counts
do not imply CPU affinity. Each round shuffles backend order with a fixed seed.

The harness checks every output before and after timing. IDs and counts
matched exactly. Distances and carried axes had zero measured error, including
a tied hit and misses. C++ and Rust also matched all field values and gradients
with zero measured error. Blood's largest absolute errors were 1.43e-14 for
the field and 7.28e-12 for derivatives. All passed NumPy allclose with relative
tolerance 1e-10 and absolute tolerance 1e-11. Agreement is limited to these
inputs and this machine.

## Build, load and memory

| Backend | Clean build | Library | First process | Later processes | Peak RSS increase in later processes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numba 0.68.1 | JIT | — | 462.6 ms | 190.96 ms | 90.63 MiB |
| Apple Clang 21.0.0 | 68 ms | 32.7 KiB | 145.6 ms | 0.31 ms | 0.23 MiB |
| Rust 1.101.0 | 118 ms | 311.4 KiB | 130.0 ms | 0.43 ms | 0.25 MiB |
| Blood 0.0.24 | 856 ms | 115.8 KiB | 0.4 ms | 0.40 ms | 0.25 MiB |

[Clean builds](m5-builds.json) are medians from five fresh source directories
per backend, using installed compilers and a disposable Blood home. They
exclude installation. The ordinary benchmark's build_s records an incremental
invocation and can include compiler cache hits. File sizes are for just these
three kernels as built. Rust uses symbol stripping. The binaries rely on system
libraries and include no Python packaging, general optical engine or CAD.

Startup measures loading each backend and calling turn once on 4,096 rays
in a fresh process after importing NumPy and preparing data. The first
Numba process uses an empty kernel cache. The next five share that cache.
Native libraries were already built and Blood had an incremental build hit.
The first-process figures are single observations with uncontrolled OS caching
and binary validation. Later figures are medians of five additional processes.
The Numba path imports OptoMech and its dependencies while native paths load
a standalone library. Peak RSS is the change in the process high-water mark
over this interval. These figures cannot predict app startup, bundle savings,
or peak memory during a full trace. Shipping even one remaining JIT-dependent
path may still require bundling LLVM.

## Reproduce

Run from the repository root on Apple Silicon macOS with Xcode command line
tools, rustc and the [Blood 0.0.24 compiler](https://github.com/anomalyco/blood/releases/tag/v0.0.24)
on PATH. Use the pinned engine revision in m5.json and at least four available
Numba threads. Keep the machine otherwise idle.

```sh
uv sync --compile-bytecode
uv run python benchmarks/native/bench.py --repeats 15
uv run python benchmarks/native/clean_build.py > build/native/clean-builds.json
```

Results default to build/native/results.json. The harness also writes
build/native/{cpp,rust,blood}.dylib and the Blood ABI header there.
The [C++](kernels.cpp), [Rust](kernels.rs) and [Blood](blood/kernels.blood)
entry points are private to the benchmark. They assume the exact shapes,
types, valid indices and non-overlapping buffers prepared by [workloads.py](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/benchmarks/native/workloads.py).
Do not expose them directly to arbitrary callers. A production integration
would need validated array bindings, cancellation, error handling and tests
across platforms and scene types.
