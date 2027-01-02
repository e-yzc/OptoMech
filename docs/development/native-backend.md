# C++ engine

The CLI, Python API, MCP server and desktop viewer use the same C++17 extension.
The offline HTML viewer compiles those sources to WebAssembly and runs them in one browser worker.
The extension and the standalone geometric command share C++ ray transport, polarization,
Fresnel reflections, Gaussian launch sampling, beamlet transfer, phase tracking and overlap
integrals. The standalone CLI computes supported full reports, including bench mechanics, beam measurements,
field diagnostics and primitive collisions. The complete package supplies the Python services and exact CAD.

## Installation

The [wheel workflow](../../.github/workflows/ci.yml) builds for standard CPython 3.12 and later
on macOS (Apple silicon and Intel), Windows x64 and Linux (manylinux x86-64 and arm64).
A matching wheel includes the compiled extension. Install the published package with
`uv tool install --python 3.12 optomech` or add CAD with `uv tool install --python 3.12 "optomech[cad]"`.
The [desktop app](desktop.md) supplies its own Python runtime.

A source archive or checkout needs a compiler. Install Xcode Command Line Tools on macOS,
Visual Studio Build Tools with the Desktop development with C++ workload on Windows,
or GCC with OpenMP on Linux. The build backend provides CMake and Ninja as needed.
From the repository root, run

```sh
uv sync --locked
uv run optomech trace examples/beam_expander.yaml
```

The first sync builds the extension. Editable installs keep object files under
`build/editable/` by wheel tag and build type. Changes to C++ sources, headers or CMake
settings trigger an incremental build on the next sync. Release wheels use a fresh build
directory. For a clean local rebuild, remove `build/editable/` and run
`uv sync --locked --reinstall-package optomech`.

Set `OPTOMECH_NUM_THREADS` to a positive integer to limit parallel work.
The engine uses system dispatch queues on macOS, the Windows thread pool on Windows
and OpenMP on Linux. It caps the worker count at the available hardware concurrency.

## Check sequential ray vectorization

The ordered tracer processes up to 64 rays at a time. Plane and spherical
faces use packed double arithmetic for the common transmitted path. Aspheres
use the bench intersection routine. If a ray clips, misses or undergoes total
internal reflection, the tracer retries the face from the saved input rays
to classify each result.

Linux x86-64 and Windows x64 include three versions of the same ray loop.
At first use, the engine checks CPU features and the registers saved by the
operating system. It selects AVX2 when available and falls back to SSE2.
AVX-512 is opt-in because the fastest width depends on the processor.
No CPU-specific package is required.

Set `OPTOMECH_SIMD_WIDTH` before starting the process to cap the selected
width. In Python, restart the process to change an existing selection.

| Setting | Preferred instructions | Double-precision rays per vector |
|---|---|---:|
| `128` | SSE2 | 2 |
| `256` or unset | AVX2 | 4 |
| `512` | AVX-512 | 8 |

If a width is unavailable, the engine selects the widest supported width
below the cap. The setting does not affect macOS or ARM64 builds. Linux
ARM64 uses NEON with GCC 13 and earlier. GCC 14 and later on ARM64 and
Apple Clang vectorize the same equations automatically.

To repeat the CI check from a checkout, run

```sh
uv run scripts/packaging/cli/build_geometric.py --check-simd
uv run --no-project --python 3.12 scripts/packaging/cli/check_ordered_simd.py
```

The check inspects the register width of packed multiplication, division
and square root instructions in each compiled full and geometry-only kernel.
Only this check needs `objdump` (`llvm-objdump` on Windows). It compares
supported kernels bit for bit with single-ray calculations, verifies
fallback for exceptional rays and reports median time per ray per face
over twelve refracting surfaces. Timings are informational. An unsupported
width exercises the fallback and has no timing of its own.

## Complete standalone CLI

Start with the optical CLI. Extract the [CLI workflow](../../.github/workflows/cli.yml)
archive for your operating system and processor. Keep the entire `OptoMech` folder.
Add its `bin` directory to your PATH. All packages use `optomech` (`optomech.exe` on Windows).

```sh
optomech trace examples/clipped_beam.yaml
optomech detectors examples/clipped_beam.yaml --hits
optomech trace examples/clipped_beam.yaml --collisions
```

All three commands account for the 323 rays stopped by hardware. Only the last
checks the layout for overlaps. For a solid check use `--cad` with the CAD package.

| Command | Native coverage |
| --- | --- |
| `detectors` | Detector summaries and optional hits, polarization, ghosts and Gaussian fields |
| `trace` | Reports for supported inline and catalog optics, mounts, tables, cages, Gaussian beams, polarization, fibre coupling, multiple sources, branches and ghost paths |
| `trace --collisions` | Full reports with primitive body checks, including contacts with the breadboard |
| `bom` | Parts and prices for supported bench assemblies and cages |
| `stream`, `irradiance` | Batched scalar ray hits and detector accumulation, including sequential detector images |
| `sequential` | Fixed prescriptions, geometry-only summaries, multi-field optimization, aberrations, PSF, MTF, through-focus imaging and bench export |
| `optimize` | Target-based least squares for supported detectors and placements, bounded scalar RMS objectives with source groups, coverage and RMS constraints, solved files |
| `physical` | Angular spectrum, scaled Fresnel propagation and centred surface propagation for supported single-source paths, including interference and fibre overlap |
| `view FILE` | Interactive YAML, 3D optical geometry, sampled rays, ghosts, primitive collision checks and full detector reports |

For `physical`, use one Gaussian or collimated source in air and at most 36,000
launch rays. Check the sampling diagnostics. Surface propagation covers a centred
objective or two-lens relay. Use `--tolerance` and `--max-samples` to refine a supported route.
Mesh propagation uses the complete driver.

For multidimensional placement the native poll uses deterministic rotations.
Custom Python callbacks can explore a different sequence of trial positions.
Inspect feasibility and convergence on the returned solution. The complete
driver handles complex mount adjustments and cases where numerical rank
cannot be resolved reliably in the native solver.

The native report limits field and inspector calculations to 200,000 launches.
Eligible scalar reports can use up to 400,000 launches, or five million with
`--allow-large`. The complete CLI uses its private runtime for PNG rendering,
exact CAD, the workspace editor, MCP and requests beyond the native command
subset. The archive includes STEP export, CAD checks, diffraction and fibre
scans. You can run them without installing Python, `uv` or any extras.

Set `OPTOMECH_DEBUG_RUNTIME=1` to log dispatches to the private runtime on
standard error. Set `OPTOMECH_REQUIRE_NATIVE=1` to reject such requests with
a JSON error and exit code 2. This is useful for checking a particular workload.

The [CLI build](../../scripts/packaging/cli/build_cli.py) bundles the parts of build123d and HCIPy that
these commands use. It omits texture libraries, interactive shell tools, astronomy file
readers and third-party test suites. It keeps precompiled Python modules so the CLI
can start from a read-only installation. For Python scripts, install the wheel in your
own environment.

To build an archive for the current platform, run `uv run scripts/packaging/cli/build_cli.py`.
Extract it to use the CLI. Each package includes the capabilities of the row above.

| Package | Build option | Output | Includes |
|---|---|---|---|
| CLI | default | `dist/cli` | Optical calculations, bench layout, inspection and approximate collisions |
| CLI Tools | `--with-tools` | `dist/cli-tools` | Workspace editor, MCP, plotting, diffraction and fibre scans |
| CLI CAD | `--with-cad` | `dist/cli-cad` | Solid collision checks, vendor meshes and STEP export |

All three run without a system Python installation. For separate downloads add
`--split-runtime` to either optional build. Extract the matching Core and Runtime
archives into the same parent directory. The command checks their build tags.

## Optical inspector

Run `optomech view examples/beam_expander.yaml`. The command prints a private loopback
URL. Pass `--no-open` to skip opening a browser. Stop the session with Ctrl+C.

Edit the YAML to see a geometric preview followed by the detector report.
The drawing samples up to 400 primary launch IDs. Full measurements use the
requested sampling. Hardware and optical bodies are schematic. Use **Export
YAML** to keep a copy. The inspector never writes the input file. For the
full design editor and CAD preview, use `optomech edit FILE` in the CAD
installation.

For an offline inspector, activate the Emscripten SDK and run
`uv run scripts/packaging/web/build_inspector.py`. Open `dist/OptoMech-Optics.html`
in a modern browser. The file contains the native engine compiled to WebAssembly,
the catalog and the viewer. Neither a server nor an interpreter is required.

## Building from a checkout

For a local executable without an archive, run `uv run scripts/packaging/cli/build_geometric.py`.
Then run `build/geometric-install/bin/optomech trace examples/clipped_beam.yaml`.
Rebuild after editing the catalog. On Linux the checkout build uses the system
OpenMP library. The packaged command includes it.

## Catalog loading

Wheels and standalone viewers include a snapshot built from the validated YAML records.
In a checkout the first catalog lookup creates a local cache in `.cache/`. On the next
launch, the loader checks the names and contents of the YAML files before using it.
Changing a record or deleting the cache triggers a fresh load. A read-only checkout
can always load the YAML directly.

## Gaussian field grids

Along a row of equally spaced samples, a Gaussian beamlet's complex phase is quadratic
in the sample index. The [grid evaluator](../../native/wave/field_grid.h) uses this to step
from one sample to the next by complex multiplication. It starts again from the
actual coordinates at least every 24 samples to limit drift. It skips the tails where
the amplitude has fallen below `exp(-96)` of that beamlet's peak.

The engine checks the spacing, phase and curvature before using this method on a
scalar field. It uses the [direct sum](../../native/wave/field.cpp) for irregular samples,
Jones fields and grids outside the numerical limits. If the field is weak across
the grid relative to the sum of the beamlet amplitudes, the engine recomputes it
directly. This matters near a dark port where small phase errors can dominate
the remaining light.

Intensity images and beam moments use tiles of up to 256 × 256 samples to limit
temporary memory. The sample locations and grid resolution stay the same.
Calling `wave.field` directly still returns the full arrays requested.

## Kernel map

| Operation | Implementation |
| --- | --- |
| Nearest surface or body, direct and indexed search | [nearest.cpp](../../native/tracing/nearest.cpp) and [intersection.h](../../native/tracing/intersection.h) |
| Prism faces and wedged plates | [glass_geometry.h](../../native/mechanics/glass_geometry.h) |
| Coating samples and angular shifts | [coating.h](../../native/wave/coating.h) |
| Phase ramps, axicons and grating geometry | [phase_geometry.h](../../native/wave/phase_geometry.h) |
| Scalar and polarized surface response and additional diffraction orders | [interact.cpp](../../native/tracing/interact.cpp) and [interaction.h](../../native/tracing/interaction.h) |
| Hit counts, power totals and child selection | [bookkeeping.cpp](../../native/tracing/bookkeeping.cpp) |
| Segment history and compact ghost segments | [segments.cpp](../../native/tracing/segments.cpp) |
| Stable next-bounce ordering, fields and ghost routes | [regroup.cpp](../../native/tracing/regroup.cpp) |
| Nearest launch samples and overlapping beamlet pairs | [spatial.cpp](../../native/core/spatial.cpp) |
| Plane probes, terminal and unresolved flux | [trace_power.cpp](../../native/tracing/trace_power.cpp) |
| Gaussian field and spatial derivatives, including Jones vectors and incoherent copies | [field.cpp](../../native/wave/field.cpp) |
| Carried launch axes and reflection counts | [turn.cpp](../../native/tracing/turn.cpp) |
| Beamlet neighbour matching | [focus.cpp](../../native/tracing/focus.cpp) |
| Clipped ray counts, power and first missed aperture | [clip.cpp](../../native/tracing/clip.cpp) |
| Branch signs and line focus counts | [phases.cpp](../../native/wave/phases.cpp) |
| Beamlet width and complex curvature | [attach.cpp](../../native/mechanics/attach.cpp) |
| Differential rays and phase tracking | [differentials.cpp](../../native/core/differentials.cpp) and [beam_phase.h](../../native/wave/beam_phase.h) |
| Gaussian pair overlaps, clipping and port power | [beam_power.cpp](../../native/wave/beam_power.cpp) |
| Fibre mode projection | [beam_mode.h](../../native/wave/beam_mode.h) |

## Checking changes

Run `uv run pytest -q` for the standard suite, including the golden traces and
closed-form physics checks. Use `uv run --with optiland==0.7.1 pytest -q tests/verification`
for independent comparisons with Optiland. Only the comparison run installs this reference tracer.

The [earlier engine comparison](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/docs/native-backend.md)
records the measurements before the reference engine was retired.
