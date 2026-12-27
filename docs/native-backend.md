# Optional C++ kernels

The CPU engine can run sixteen operations in C++17, including intersection
search, surface response and ray bookkeeping at every bounce. Numba remains
the reference for each migrated operation. The engine still imports Numba
for worker settings, and the portable build includes both backends.

| Operation | C++ | Numba reference |
| --- | --- | --- |
| Nearest surface or body, direct and indexed search | [nearest.cpp](../native/nearest.cpp) and [intersection.h](../native/intersection.h) | [kernels.nearest](../optomech/engine/kernels.py) |
| Scalar and polarized surface response and additional diffraction orders | [interact.cpp](../native/interact.cpp) and [interaction.h](../native/interaction.h) | [kernels.interact, interact_pol and orders](../optomech/engine/kernels.py) |
| Hit counts, power totals and child selection | [bookkeeping.cpp](../native/bookkeeping.cpp) | [kernels.tally and offspring](../optomech/engine/kernels.py) |
| Segment history and compact ghost segments | [segments.cpp](../native/segments.cpp) | [kernels.segments](../optomech/engine/kernels.py) |
| Stable next-bounce ordering, fields and ghost routes | [regroup.cpp](../native/regroup.cpp) | [kernels.regroup](../optomech/engine/kernels.py) |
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
uv run --with ./native python -m pytest -q --slow tests/engine/test_native_parity.py
uv run --with ./native benchmarks/native/integrated.py
uv run --with ./native benchmarks/native/trace_bench.py
uv run --with ./native benchmarks/native/bookkeeping.py
```

The [transport tests](../tests/engine/test_cpp_turn.py) require exact axes
and reflection counts. The [field tests](../tests/physics/test_cpp_field.py)
check complex values and derivatives for scalar, polarized, paired and
independent copies. The [gallery tests](../tests/engine/test_native_parity.py)
check native calls, compare the entire trace including ghost hits, and compare
integrated power, sampled fields and gradients for each wave group at the detector.
They require identical discrete data and
allow absolute and relative errors of 1e-10 for floating-point results.
The slow parity run includes all top-level YAML examples. The
[nearest tests](../tests/engine/test_cpp_nearest.py) check exact distances,
surface indices, clipping and coincident monitors. The
[interaction tests](../tests/engine/test_cpp_interact.py) cover all fifteen
surface kinds and compare active and untouched output slots.
The [bookkeeping tests](../tests/engine/test_cpp_bookkeeping.py) require
exact counts, cumulative powers and proposed children, including those
at the power cutoff. The [segment tests](../tests/engine/test_cpp_segments.py)
check every recorded column. The [regroup tests](../tests/engine/test_cpp_regroup.py)
compare all 18 outputs and independently verify child ordering.

The native kernels use the same packed tables as Python. Update the constants
in [physics.h](../native/physics.h) whenever the layout in
[kernels.py](../optomech/engine/kernels.py) changes. The C++ bindings check
dimensions, packed indices and output aliasing before the unchecked table
accesses. The direct and indexed searches share the intersection routines.
An indexed search reuses the previous object as a hint within fixed runs
of 32 rays. A tie still goes to the lower object index.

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

## General intersections and interactions on Apple M5

[The trace benchmark](../benchmarks/native/trace_bench.py) captures the packed
inputs at every bounce and compares all defined outputs with Numba. It times
the largest batch for each kernel over 16 alternating trials per backend.
Full traces use six alternating trials per backend with the same loaded scenes.
They include packing and ray bookkeeping with segment recording disabled.
They exclude loading YAML, JIT compilation, report rendering and CAD.

Warm median milliseconds with four workers are shown below.

| Optical trace | Numba | C++ | Speedup |
| --- | ---: | ---: | ---: |
| Shaped apertures, clipped beam and spectrometer, with ghosts | 81.72 | 58.29 | 1.40× |
| Gallery confocal spectrometer | 335.82 | 247.32 | 1.36× |
| Polarization and a polarized grating | 53.36 | 42.23 | 1.26× |

For the same traces with one worker the speedups were 1.71×, 1.59× and
1.58× respectively. Absolute timings vary with machine load.

| Four-worker operation | Rays or order rows | Numba (ms) | C++ (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Mixed nearest search | 115,441 | 11.944 | 5.843 | 2.04× |
| Mixed interaction | 115,441 | 1.262 | 0.978 | 1.29× |
| Mixed diffraction orders | 32,768 | 0.980 | 0.775 | 1.26× |
| Confocal indexed search | 54,000 | 11.306 | 6.166 | 1.83× |
| Confocal interaction | 54,000 | 0.796 | 0.568 | 1.40× |
| Polarized nearest search | 98,304 | 7.397 | 3.768 | 1.96× |
| Polarized interaction | 98,304 | 1.336 | 1.124 | 1.19× |
| Polarized diffraction orders | 32,768 | 1.277 | 1.069 | 1.19× |

On this machine, all 27 top-level example files and five gallery files
matched exactly across both modes for trace arrays, sampled complex fields,
gradients and integrated power. The automated floating-point comparisons
retain tolerances for differences between platforms.

## Ray bookkeeping on Apple M5

[The bookkeeping benchmark](../benchmarks/native/bookkeeping.py) records
segments and compares every returned column and updated tally exactly with
Numba at each bounce. It replays the largest ray batch for tallies and
segments, and the batch with the most children for selection and regrouping.
Each operation uses 16 timed trials per backend.

The full trace comparison uses six warm trials per backend and rotates the
execution order. The hybrid configuration runs the earlier twelve operations
in C++ and the four bookkeeping operations in Numba. The difference between
hybrid and C++ isolates this migration. Each trace includes packing and
segment history and excludes YAML loading, compilation, report generation
and CAD.

Each cell below is the median of three run medians in milliseconds with
four workers. The hybrid and C++ times were close. The confocal trace took
up to 3% less time with C++ across the three paired runs. For mixed and
polarized traces the difference was within 2% in either direction.

| Trace with segment history | Numba | Hybrid | C++ | Speedup over Numba |
| --- | ---: | ---: | ---: | ---: |
| Mixed with ghosts | 70.90 | 56.62 | 55.85 | 1.27× |
| Confocal spectrometer | 250.38 | 197.74 | 191.54 | 1.31× |
| Polarized grating and splitter | 43.96 | 37.26 | 37.35 | 1.18× |

| Mixed workload operation | Rays | Numba (ms) | C++ (ms) |
| --- | ---: | ---: | ---: |
| Tally | 115,441 | 0.223 | 0.296 |
| Segment recording | 115,441 | 3.107 | 2.521 |
| Child selection | 74,482 | 0.220 | 0.265 |
| Regrouping | 74,482 | 1.149 | 1.146 |

Tally and child selection remained slower in isolation. Segment recording
saved more time on the largest mixed packet. Regrouping gathers each column
in a separate pass over the same ordered parent indices to limit concurrent
memory streams. The selection and regrouping packets each had 53,624 children.
