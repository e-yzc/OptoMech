# Where the example trace time goes

On an Apple M5 the beam expander took 28 ms to load and report in a warm Python session.
Launching the CLI for that scene took about four seconds. A single possible contact between
the beamsplitter and its post triggered the first import of the CAD kernel.

## Reproduce the baseline

Run from the repository root with the default development dependencies, including CAD.

```sh
uv sync --locked
uv run --locked python benchmarks/example_traces.py > timings.csv
uv run --locked python benchmarks/example_traces.py --baseline-ghosts > with-ghosts.csv
```

The [baseline](example_traces_m5.csv) covers 48 distinct setups at revision `c333a44`
on macOS 26.5.2, CPython 3.12.13, with ten workers. The [script](example_traces.py)
groups byte-identical files and converts the two sequential prescriptions to benches.
Each setup runs once before three timed repetitions in the same process.
The first command uses the current ghost settings. The second restores the baseline's
two reflections wherever a scene omits `fresnel.ghost_order`. Both respect explicit orders.

- `load_ms` includes reading YAML and constructing the scene.
- `trace_ms` measures the engine with the report's ghost and segment settings.
- `report_ms` includes tracing, detector analysis and collision checks.
- `total_ms` includes loading and reporting. Each column has its own median.
- `cli_ms` measures a single fresh process for each workspace example, including JSON output.
  The other rows leave it blank.

The profiles below used separate runs. The proposed changes were temporary experiments.
Startup and CAD measurements overlap when a scene first needs a solid.

## Startup

Median wall time over three fresh CLI processes was 0.87 s for clipped beam, 4.12 s
for beam expander and 3.77 s for Michelson. Clipped beam needed no solid intersections.
In one beam expander import profile, build123d took 2.76 s including 1.16 s in
`sklearn.cluster`. In a separate two-run comparison, the [portable viewer's staged
imports](../scripts/build_portable.py) reduced mean build123d import time from 2.05 s
to 1.29 s. An upstream lazy import would help regular installations.

Reading the [catalog](../optomech/parts/catalog.py) took 445 ms for 1,537 YAML files
and 37 ms for a single 1.99 MB JSON snapshot, medians of five loads with validation.
The prototype encoded dates and nonfinite floats explicitly and checked record values,
order and paths against YAML. A packaged snapshot would need regeneration when the
catalog changes. Keep YAML authoritative in a checkout.

## CAD checks

The [first pass](../optomech/mechanics/cad.py) bounds each optic with a cube.
A prototype used [tighter boxes](../optomech/mechanics/primitives.py) for simple
optics and bounded spherical lens sag along the axis. It retained the original bounds
for unsupported profiles and left solid intersections unchanged.

| Setup | Current check (ms) | Tighter bounds (ms) |
| --- | ---: | ---: |
| Cage stack | 380 | 83 |
| Confocal spectrometer | 82 | 10 |
| Confocal imaging arm | 24 | 11 |
| Beam expander | 3.2 | 1.3 |
| Michelson | 3.0 | 0.5 |

These five-run medians exclude initial imports. Building solids took 311 ms on the
cage stack, mostly cutting rod holes in clamps. Across all 48 examples the number of
candidate pairs fell from 88 to 20. The number of setups requiring solids fell from
27 to 13, including savings on both the beam expander and Michelson.

All 48 collision reports agreed, but none contained a collision. Fifteen additional
cube and obstacle placements agreed across three orientations, including overlapping,
touching and separated bodies. Start with cubes. Before extending the change, verify
that each new box encloses the entire solid for every supported pose and profile.

## Detector reports

Three-run medians after warming, with a fresh trace result for each report.
The field column is part of the report column. Both exclude the ray trace and collision check.

| Setup | Report (ms) | Field summation (ms) |
| --- | ---: | ---: |
| Fibre coupling | 212 | 177 |
| Michelson fringes | 1,279 | 1,058 |
| Soft aperture | 1,105 | 1,068 |
| Confocal spectrometer | 2,012 | 1,852 |
| Confocal imaging arm | 2,078 | 1,775 |

The [interactive report](../optomech/analysis/report.py) already defers beam moments
for a single group above 1,000 beamlets. The imaging arm made nine smaller measurements
and still took 1.76 s in an interactive run. A budget across detectors could defer
some of those calculations until the user requests beam widths, waist or M².

For full reports, the [field sum](../native/field.cpp) and [ISO window fit](../optomech/wave/moments.py)
are the main candidates. Michelson fringes used 126 field grids, 115 of them 40 × 40.
Compare convergence and final beam measurements on clipped beams and near dark ports
before changing the fit. Deferring a measurement improves response time only until
the user requests it.
