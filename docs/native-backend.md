# Optional C++ kernels

The CPU engine can run eight operations in C++17. The rest of the trace,
including the general intersection search and surface interactions, still
uses the existing engine. Numba remains required and provides an independent
reference for each migrated operation.

| Operation | C++ | Numba reference |
| --- | --- | --- |
| Gaussian field and spatial derivatives, including Jones vectors and incoherent copies | [field.cpp](../native/field.cpp) | [field._field_sum](../optomech/wave/field.py) |
| Carried launch axes and reflection counts | [turn.cpp](../native/turn.cpp) | [kernels.turn and kernels.carry](../optomech/engine/kernels.py) |
| Beamlet neighbour matching | [focus.cpp](../native/focus.cpp) | [kernels.focus_neighbours](../optomech/engine/kernels.py) |
| Clipped ray counts, power and first missed aperture | [clip.cpp](../native/clip.cpp) | [kernels.clip_reduce](../optomech/engine/kernels.py) |
| Branch signs and line focus counts | [phases.cpp](../native/phases.cpp) | [phases._numba_flood_signs and phases._numba_count_foci](../optomech/wave/phases.py) |
| Gaussian pair overlaps and power reduction | [power.cpp](../native/power.cpp) | [power._pair_kernel](../optomech/wave/power.py) |

## Run from a checkout

Use a C++17 compiler and CMake. macOS uses system dispatch queues. Other
platforms need an OpenMP-capable toolchain. The commands below use a POSIX shell.

```sh
uv sync --locked --compile-bytecode
OPTOMECH_BACKEND=cpp uv run --with ./native optomech trace examples/fiber_to_fiber.yaml
OPTOMECH_BACKEND=numba uv run optomech trace examples/fiber_to_fiber.yaml
```

The default mode, `auto`, uses the extension when installed. The standard
Python installation works on its own. Set `OPTOMECH_BACKEND=cpp` to require
the extension or `OPTOMECH_BACKEND=numba` to bypass it. Unsupported ray array
layouts and dtypes retain the Numba path in both automatic and C++ modes.
Errors from an installed extension propagate to the caller.

To include C++ in a local portable build, run
`uv run --with ./native --with pyinstaller==6.22.3 scripts/build_portable.py`.
The build seeds the Numba cache explicitly so reference mode remains usable.
Both implementations ship in this configuration.

## Check a migration

```sh
uv run pytest -q
OPTOMECH_BACKEND=cpp uv run --with ./native python -m pytest -q
uv run --with ./native benchmarks/native/integrated.py
```

The [transport tests](../tests/engine/test_cpp_turn.py) require exact axes
and reflection counts. The [field tests](../tests/physics/test_cpp_field.py)
check complex values and derivatives for scalar, polarized, paired and
independent copies. The [gallery tests](../tests/engine/test_native_parity.py)
check native calls, compare the entire trace including ghost hits, and compare
integrated power, sampled fields and gradients for each wave group at the detector.
They require identical discrete data and
allow absolute and relative errors of 1e-10 for floating-point results.

The integrated benchmark times warm Python calls including dispatch and
output allocation. It alternates backends for 16 samples per implementation
and reports medians. The fibre case uses a 128 × 128 grid. The
[prototype comparison](../benchmarks/native/README.md) measures isolated
kernels with preallocated outputs.

Keep the summation order within a point fixed. Partition independent points
or rays across workers and release the GIL only after validating the buffers.
The worker count follows Numba's thread setting, capped by hardware concurrency.
When changing the extension interface, bump the ABI version in
[module.cpp](../native/module.cpp) and [the loader](../optomech/_native.py) together.

## First integrated measurements

On the Apple M5, warm call medians in milliseconds were as follows.
Each cell gives one worker / four workers.

| Workload | Numba | C++ |
| --- | ---: | ---: |
| Reflection counts and axes, 4,096 rays | 0.0834 / 0.0720 | 0.0390 / 0.0229 |
| Axes only, 4,096 rays | 0.0730 / 0.0592 | 0.0159 / 0.0113 |
| Reflection counts and axes, 262,144 rays | 1.7874 / 0.5173 | 2.4309 / 0.6640 |
| Axes only, 262,144 rays | 0.5367 / 0.2049 | 0.4524 / 0.1660 |
| Fibre field and gradient, 798 beamlets | 191.32 / 96.54 | 132.65 / 67.23 |

The original large reflection-count case took 28% longer with four workers.
The ARM64 implementation now handles two rays together using NEON. Each
lane preserves the scalar arithmetic order. Other targets and the last
odd ray of each worker use the scalar path. Zero-length normals and
projections retain the reference fallbacks.

## Results after the ARM64 change

On the same M5, a fresh run of the integrated benchmark gave these warm
medians in milliseconds. Absolute times varied across runs, so compare
backends within each row. The focus case uses 10,000 direct rays and
40,000 offsets. The power case computes beamlet shares without using a
cached total.

| Workload | Workers | Numba | C++ | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Reflection counts and axes, 262,144 rays | 1 | 4.105 | 2.438 | 1.68× |
| Reflection counts and axes, 262,144 rays | 4 | 1.142 | 0.957 | 1.19× |
| Reflection counts and axes, 4,096 rays | 4 | 0.084 | 0.072 | 1.16× |
| Neighbour matching and line foci | 1 | 4.274 | 2.586 | 1.65× |
| Fibre power shares | 4 | 12.661 | 12.140 | 1.04× |
| Fibre field and gradient | 4 | 116.075 | 82.824 | 1.40× |

Three additional runs of the large reflection case gave 1.66–1.67× at
one worker and 1.09–1.22× at four. These are operation timings. They
do not establish a whole-scene speedup or a gain on other architectures.
