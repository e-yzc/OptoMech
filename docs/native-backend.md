# C++ engine

The CLI, Python API, MCP server and desktop viewer use the same C++17 extension.
The offline HTML viewer compiles those sources to WebAssembly and runs them in one browser worker.
The extension and the standalone geometric command share C++ ray transport, polarization,
Fresnel reflections, Gaussian launch sampling, beamlet transfer, phase tracking and overlap
integrals. The standalone CLI computes supported full reports, including bench mechanics, beam measurements,
field diagnostics and primitive collisions. The complete package supplies the Python services and exact CAD.

## Installation

The [wheel workflow](../.github/workflows/ci.yml) builds for standard CPython 3.12 and later
on macOS (Apple silicon and Intel), Windows x64 and Linux (manylinux x86-64 and arm64).
A matching wheel includes the compiled extension. Install the published package with
`uv tool install --python 3.12 optomech` or add CAD with `uv tool install --python 3.12 "optomech[cad]"`.
The [native launcher](native-launcher.md) supplies its own Python runtime.

A source archive or checkout needs a compiler. Install Xcode Command Line Tools on macOS,
Visual Studio Build Tools with the Desktop development with C++ workload on Windows,
or GCC with OpenMP on Linux. The build backend provides CMake and Ninja as needed.
From the repository root, run

```sh
uv sync --locked
uv run optomech trace examples/beam_expander.yaml
```

The first sync builds the extension. Changes to C++ sources, headers or CMake settings
trigger a rebuild on the next sync. After switching branches, use
`uv sync --locked --reinstall-package optomech` if Python reports an incompatible extension.

Set `OPTOMECH_NUM_THREADS` to a positive integer to limit parallel work.
The engine uses system dispatch queues on macOS, the Windows thread pool on Windows
and OpenMP on Linux. It caps the worker count at the available hardware concurrency.

## Complete standalone CLI

Extract the [CLI workflow](../.github/workflows/cli.yml) archive for your operating system and
processor. On Windows, extract the ZIP archive. On macOS or Linux, use
`tar -xf` with the archive name. Keep the whole `OptoMech` folder together. Add its `bin` directory to your
`PATH` or run the executable directly. On Windows the executable is `bin\optomech.exe`.

```sh
OptoMech/bin/optomech geometric examples/clipped_beam.yaml
OptoMech/bin/optomech trace examples/clipped_beam.yaml
OptoMech/bin/optomech --help
```

Both traces count the 323 rays stopped by the hardware. For a quick detector report,
`geometric` runs entirely in C++ with the catalog compiled into the executable.
The `parts` command reads a compiled listing. `audit-dimensions` reads the same
catalog's recorded STEP measurements, checked at build time at the default
0.05 mm tolerance. The complete CLI checks for edits and uses the Python
loader when the records change or you request a custom tolerance.
The table describes the native routes in the CLI. The complete package
dispatches requests outside these routes to its private runtime.

| Command | Native coverage |
| --- | --- |
| `geometric` | Detector summaries and optional hits, polarization, ghosts and Gaussian fields |
| `trace --no-collisions` | Reports for supported inline and catalog optics, mounts, tables, cages, Gaussian beams, polarization, fibre coupling, multiple sources, branches and ghost paths |
| `trace --no-cad` | Full reports with primitive body checks, including contacts with the breadboard |
| `bom` | Parts and prices for supported bench assemblies and cages |
| `stream`, `irradiance` | Batched scalar ray hits and detector accumulation, including sequential detector images |
| `sequential` | Fixed prescriptions, geometry-only summaries, multi-field optimization, aberrations, PSF, MTF, through-focus imaging and bench export |
| `optimize` | Target-based least squares for supported detectors and placements, bounded scalar RMS objectives with source groups, coverage and RMS constraints, solved files |
| `physical` | Angular spectrum, scaled Fresnel propagation and centred surface propagation for supported single-source paths, including interference and fibre overlap |
| `view FILE --native` | Interactive YAML, 3D optical geometry, sampled rays, ghosts, primitive collision checks and full detector reports |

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

The [CLI build](../scripts/build_cli.py) bundles the parts of build123d and HCIPy that
these commands use. It omits texture libraries, interactive shell tools, astronomy file
readers and third-party test suites. It keeps precompiled Python modules so the CLI
can start from a read-only installation. For Python scripts, install the wheel in your
own environment.

To build an archive from a checkout, run `uv run scripts/build_cli.py` on the target
platform with the compiler listed above. On Linux use Ubuntu with GCC and libgomp.
The archive goes in `dist/cli`. Run `uv run --no-project --python 3.12 tests/cli_smoke.py`
to extract and test it in a temporary directory.

For a smaller archive, pass the same option to both the build and smoke test.

| Build option | Directory | What runs after extraction |
|---|---|---|
| Default | `dist/cli` | Complete CLI, including CAD and STEP |
| `--without-cad` | `dist/cli-optics` | Optical commands, MCP and viewer with approximate primitive collisions |
| `--native-only` | `dist/cli-native` | C++ commands only, with the embedded catalog and no interpreter |
| `--split-runtime` | `dist/cli-split` | Core and Runtime archives for separate installation |

Extract the Core archive first. Its `bin/optomech` executable uses the embedded
catalog. Choose `trace FILE --no-cad` for primitive checks or
`trace FILE --no-collisions` to skip them. To add the remaining services,
extract the matching Runtime archive into the same parent directory, so
`OptoMech/runtime` sits next to `OptoMech/bin`. The CLI checks the build tag
before using a split installation. Combine `--split-runtime` with
`--without-cad` for the optics runtime in `dist/cli-optics-split`.

All archives run without a system Python installation. Use the
complete archive when the design needs vendor meshes or solid clearances.

## Native optical inspector

Run `optomech view examples/beam_expander.yaml --native` in the packaged CLI
or `optomech-native view examples/beam_expander.yaml` in the standalone
build. The command prints a private loopback URL. Pass `--no-open` to skip
opening a browser. Stop the session with Ctrl+C.

Edit the YAML to see a geometric preview followed by the detector report.
The drawing samples up to 400 primary launch IDs. Full measurements use the
requested sampling. Hardware and optical bodies are schematic. Use **Export
YAML** to keep a copy. The inspector never writes the input file. For the
full design editor and CAD preview, use `optomech view FILE` in the complete
installation.

For an offline inspector, activate the Emscripten SDK and run
`uv run scripts/web/build_inspector.py`. Open `dist/OptoMech-Optics.html`
in a modern browser. The file contains the native engine compiled to WebAssembly,
the catalog and the viewer. Neither a server nor an interpreter is required.

## Standalone geometric command

The wheel includes [`optomech geometric`](commands.md#geometric). To run the same calculation on
a machine without Python, build the executable on the target platform with `uv`
and the compiler listed above. The build script supplies CMake and uses PyYAML to validate the catalog.

```sh
uv run scripts/build_geometric.py
build/geometric-install/bin/optomech-native trace examples/clipped_beam.yaml
build/geometric-install/bin/optomech-native trace examples/achromat.yaml --ghosts 2
build/geometric-install/bin/optomech-native trace examples/michelson.yaml
build/geometric-install/bin/optomech-native trace examples/fiber_to_fiber.yaml
build/geometric-install/bin/optomech-native trace examples/showcase/confocal_spectrometer.yaml
build/geometric-install/bin/optomech-native trace examples/achromat.yaml --no-collisions --rays 500
build/geometric-install/bin/optomech-native audit-dimensions LA1509-A BA1S/M
build/geometric-install/bin/optomech-native optimize examples/worst_field.yaml
build/geometric-install/bin/optomech-native stream examples/beam_expander.yaml -o hits.jsonl
build/geometric-install/bin/optomech-native irradiance examples/sequential/pair.yaml image --sequential
```

The executable reads a YAML scene at each launch and uses the parts and materials compiled into
it. Rebuild after editing a catalog record. Keep the licences in `share/optomech` with the executable.
Source builds on Linux use the system OpenMP runtime. The archive includes
libgomp. Plain `optomech-native trace` returns the
[`geometric` report](commands.md#geometric) without collisions. Explicit
`--no-cad` and `--no-collisions` select the inline report. When the native
build cannot handle a request it returns a JSON error and exits with code 2.

## Catalog loading

Wheels and standalone viewers include a snapshot built from the validated YAML records.
In a checkout the first catalog lookup creates a local cache in `.cache/`. On the next
launch, the loader checks the names and contents of the YAML files before using it.
Changing a record or deleting the cache triggers a fresh load. A read-only checkout
can always load the YAML directly.

## Gaussian field grids

Along a row of equally spaced samples, a Gaussian beamlet's complex phase is quadratic
in the sample index. The [grid evaluator](../native/field_grid.h) uses this to step
from one sample to the next by complex multiplication. It starts again from the
actual coordinates at least every 24 samples to limit drift. It skips the tails where
the amplitude has fallen below `exp(-96)` of that beamlet's peak.

The engine checks the spacing, phase and curvature before using this method on a
scalar field. It uses the [direct sum](../native/field.cpp) for irregular samples,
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
| Nearest surface or body, direct and indexed search | [nearest.cpp](../native/nearest.cpp) and [intersection.h](../native/intersection.h) |
| Prism faces and wedged plates | [glass_geometry.h](../native/glass_geometry.h) |
| Coating samples and angular shifts | [coating.h](../native/coating.h) |
| Phase ramps, axicons and grating geometry | [phase_geometry.h](../native/phase_geometry.h) |
| Scalar and polarized surface response and additional diffraction orders | [interact.cpp](../native/interact.cpp) and [interaction.h](../native/interaction.h) |
| Hit counts, power totals and child selection | [bookkeeping.cpp](../native/bookkeeping.cpp) |
| Segment history and compact ghost segments | [segments.cpp](../native/segments.cpp) |
| Stable next-bounce ordering, fields and ghost routes | [regroup.cpp](../native/regroup.cpp) |
| Nearest launch samples and overlapping beamlet pairs | [spatial.cpp](../native/spatial.cpp) |
| Plane probes, terminal and unresolved flux | [trace_power.cpp](../native/trace_power.cpp) |
| Gaussian field and spatial derivatives, including Jones vectors and incoherent copies | [field.cpp](../native/field.cpp) |
| Carried launch axes and reflection counts | [turn.cpp](../native/turn.cpp) |
| Beamlet neighbour matching | [focus.cpp](../native/focus.cpp) |
| Clipped ray counts, power and first missed aperture | [clip.cpp](../native/clip.cpp) |
| Branch signs and line focus counts | [phases.cpp](../native/phases.cpp) |
| Beamlet width and complex curvature | [attach.cpp](../native/attach.cpp) |
| Differential rays and phase tracking | [differentials.cpp](../native/differentials.cpp) and [beam_phase.h](../native/beam_phase.h) |
| Gaussian pair overlaps, clipping and port power | [beam_power.cpp](../native/beam_power.cpp) |
| Fibre mode projection | [beam_mode.h](../native/beam_mode.h) |

## Checking changes

Run `uv run pytest -q` for the standard suite, including the golden traces and
closed-form physics checks. Use `uv run --with optiland==0.6.3 pytest -q tests/verification`
for independent comparisons with Optiland. Only the comparison run installs this reference tracer.

For a timing comparison, save the output of `uv run python benchmarks/convergence.py`
and pass that file to the same command with `--baseline` after the change.
The [earlier engine comparison](https://github.com/e-yzc/OptoMech/blob/8735c9757f7ce420ff5c878dfdcb82abccedb1ce/docs/native-backend.md)
records the measurements before the reference engine was retired.
