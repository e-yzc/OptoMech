# Viewer performance after Track 1

The largest improvements came from reusing the parsed design during edits, skipping
the hidden schematic during physical previews, and computing only the power needed
by the throughput panel. A full confocal trace with ghost paths remains expensive.

## Local measurements

Warm CPU medians in milliseconds, five runs per operation, alternating which
version ran first. The baseline was a snapshot of the checkout before Track 1
at `b1e9ac4`. The candidate was the shared checkout with concurrent work on
the tracer and launcher. A separate run with only the Track 1 backend changes
also passed the numerical comparisons. Other jobs were active during timing.
Small differences such as the change in full confocal time with ghosts are
within the observed variation.

| Operation | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Beam expander, first drawing | 140 | 33 |
| Beam expander, quick physical | 31 | 16 |
| Beam expander, quick schematic | 50 | 16 |
| Beam expander, settled schematic | 185 | 75 |
| Beam expander, full with ghosts | 262 | 93 |
| Confocal, first drawing | 6,376 | 192 |
| Confocal, quick physical | 380 | 46 |
| Confocal, quick schematic | 266 | 148 |
| Confocal, settled schematic | 2,406 | 757 |
| Confocal, full with ghosts | 2,369 | 2,235 |
| Fibre-to-fibre, field throughput | 580 | 0.24 |
| Michelson, field throughput | 588 | 12 |

Drawing times include JSON encoding and exclude HTTP and browser rendering.
The first drawing used to wait for the report. It now shows sampled geometry
while the viewer requests the complete trace, CAD checks and report. Opening
therefore adds a small drawing pass before the design becomes editable.
Settled schematic drafts defer ghost paths. The viewer requests them in
physical views with the ghost layer enabled. Saved traces retain their
configured ghost order. Throughput timings start from an existing trace and
exclude computing the beam profile.

The confocal quick physical trials ranged from 40 to 234 ms after the change,
and the schematic trials ranged from 120 to 410 ms. These timings measure the
cost of individual requests. They do not establish a sustained frame rate.

## Repeat the checks

Use the same [benchmark script](../scripts/benchmark_viewer.py) and example
files on both revisions. Run from each checkout root with a shared temporary
reference directory. Keep the default five repetitions on both sides. The
script moves the first element by 0.01 mm more on each iteration to avoid
measuring repeated cache hits. Each command measures one revision.

```sh
# Baseline
uv run python scripts/benchmark_viewer.py --write-reference /tmp/optomech-reference
# Candidate
uv run python scripts/benchmark_viewer.py --compare /tmp/optomech-reference
```

The final pose of each workload contributed to 314 checked arrays. The
comparison covers segment IDs and geometry, numeric detector hit arrays,
full ghost segments, and field power, throughput and loss. Floating values
use a relative tolerance of 1e-7 and absolute tolerance of 1e-10. Discrete
values must agree exactly with one exception. In the schematic a refracted
primary ray can change from GHOST to CONTINUES when the reflected child is
deferred. The viewer labels both as continuing. Full ghost runs compare
the original flags and the reflected paths.

The viewer tests also cover bright and dark interference ports, field limits,
stale edits, quick fibre sampling, and parity between draft and saved geometry.

## Track 2 compared with Track 1

The following measurements use commit `c475d8f` as the baseline, including the
Track 1 sampling and deferred ghost policy on both sides. Compare values within
this table. CPU contention differed from the earlier run.

Each row is the median of five warm runs, alternating which of two isolated
processes ran first. Drawing requests include response encoding. The engine
and diagram measurements are independent runs on a fixed pose. Their times
can exceed a complete request measured at a different time.

| Operation | Track 1 (ms) | Track 2 (ms) |
| --- | ---: | ---: |
| Confocal, diagram generation alone | 44.3 | 15.5 |
| Confocal, first drawing | 112.8 | 77.0 |
| Confocal, quick schematic | 79.0 | 44.0 |
| Confocal, quick physical | 40.5 | 27.4 |
| Confocal, settled schematic | 348.5 | 305.7 |
| Confocal, full drawing with ghosts | 970.2 | 769.8 |
| Confocal, engine trace with ghosts | 1,090.0 | 874.7 |
| Beam expander, diagram generation alone | 1.82 | 0.78 |
| Beam expander, first drawing | 20.3 | 19.2 |
| Beam expander, quick schematic | 12.0 | 10.1 |
| Beam expander, quick physical | 9.6 | 7.6 |
| Beam expander, settled schematic | 36.3 | 21.0 |
| Beam expander, full drawing with ghosts | 57.5 | 29.6 |
| Beam expander, engine trace with ghosts | 15.9 | 16.6 |

The small beam expander showed no clear benefit in engine time alone. Its
full drawing benefited from faster diagram preparation and coordinate transport.
For the confocal example, full drawing times ranged from 937 to 2,624 ms before
and 736 to 1,185 ms after. The confocal example still exhausts its ghost budget.
The warning and partial ghost results are preserved. Nothing here increases the
amount of ghost light resolved.

### What gets reused

- A diagram prepares the chief path and its branches once for aperture sizing
  and drawing. Blocked margins retain their traced source and optical path.
- Viewer pose edits and least-squares pose trials can reuse validated part
  geometry and refit the spatial index. The solver still verifies the rounded
  placement with a fresh build and trace.
- The browser waits for a settled draft before requesting its measurements.
  A complete drawing supplies both views. When a physical view first needs
  deferred ghosts, it requests a full trace. Subsequent view switches reuse it.
- Each trace keeps the latest reading for each panel. Changing the throughput
  reference recomputes ratios from plane powers. The saved YAML is parsed and
  checked before a matching full draft trace can be reused for a save. A missing
  ghost order, different scene or ray override requires fresh propagation.
- The viewer opts into binary drawing responses with
  `Accept: application/vnd.optomech.rays-v1`. Two little-endian uint32 row counts
  precede the direct and reflected segments, each seven little-endian float64
  values per row, followed by UTF-8 JSON metadata. Other clients keep JSON.
  Neither path changes measurement precision.

### Regression checks

Run the commands above with the current benchmark script and add `--extended`
to both. Start with a separate reference directory for Track 2. All 460 arrays
matched, including schematic coordinates, path fates, obstruction labels, stops,
segment powers and optical path lengths, ghost detector hits and trace warnings.
Extended mode requires exact status codes even for the schematic. The same
floating tolerances apply. A separate comparison of six engine configurations
also matched the previous reference results exactly.

In a separate warm check, repeating the same Michelson field profile through
JSON encoding took 1,043 ms before and 27 ms after. Fibre-to-fibre took
1,039 ms before and 27 ms after. Both encoded profiles matched their references.
These are cache hits. Computing a new field image still requires grid integration.

For the native least-squares optimizer, constructing a trial from
`fiber_confocal_draft.yaml` took 1.15 ms with a full build and 0.37 ms with
prepared geometry. These are per-placement medians over eleven alternating
batches of twenty poses, excluding propagation. The two paths produced the
same written solution, merit history, target results, status and launch count.

## Track 3 — ghost propagation and wave fields

The baseline is Track 2 (`ae6e4da`). Times are warm CPU medians from alternating
runs on the same machine. Fresh profiles reuse detector hits from a trace but
start each trial without fitted fields. They include a new 181 × 181 image
and beam report. The field and gradient measurements integrate 128 × 128
points in a fixed window. They exclude profile fitting and JSON encoding.

| Operation | Track 2 (ms) | Track 3 (ms) |
| --- | ---: | ---: |
| Fibre-to-fibre, fresh profile | 1,111 | 803 |
| Michelson, fresh profile | 1,044 | 361 |
| Fibre-to-fibre, field and gradient | 157 | 154 |
| Michelson, field and gradient | 246 | 106 |
| Beam expander, trace with ghosts | 95 | 101 |
| Beam expander, full drawing with ghosts | 120 | 118 |
| Confocal, trace with ghosts | 2,303 | 2,277 |
| Confocal, full drawing with ghosts | 2,688 | 2,426 |

These are five trials each, with fifteen for the shorter beam expander runs
(three rounds of the same five poses). The ghost rows come from the repeat
after targeted tests finished. Other jobs were active throughout. In the first
five trials the confocal drawing took 2,837 ms before and 3,112 ms after.
Wall times for ghost tracing varied too much to establish a consistent gain.
The scalar field gradient times were also close.

### What changed

- For bundles of at least 1,024 rays, the spatial index can test a nearby
  ray's previous hit first. Each ray still gets its own intersection, aperture
  checks and search for closer hits. Drawing traces separate reflected segments
  as they are recorded and omit unused history. With the same one million
  ghost segments, peak tracked allocations on the confocal example fell
  from 209.1 MB to 178.7 MB. This measures allocations with `tracemalloc`,
  excluding other process memory.
- Two polarization copies share an exponential only when their centres,
  slopes, path lengths, curvature matrices and amplitudes agree exactly.
  The Jones components still accumulate independently. The scalar and
  polarized paths both retain double precision.
- Profiles, reports and PNGs can share fitted windows, standard moment
  summaries and caustics for matching beamlets on one trace. Changes to the
  input arrays invalidate the fit. The cache stores no sampled images.

### Single-worker check and reproduction

A separate run measured process CPU time with one worker to limit scheduling
noise. Confocal trace time fell from 3,211 to 2,849 ms (11.3%). All five
Track 3 trials fell between 2,813 and 2,868 ms, below the Track 2 range
of 3,186 to 3,284 ms. The full confocal drawing fell from 3,416 to 3,050 ms.
The smaller beam expander trace changed from 23.8 to 23.3 ms. These values
measure CPU work under a different thread configuration, so compare them
only within this run.

For a new comparison, copy the current script into the Track 2 checkout.
Use the commands above with a fresh reference directory and add
`--extended --fields` on both revisions. For single-worker measurements,
set `OPTOMECH_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and
`VECLIB_MAXIMUM_THREADS=1` on each command and add `--cpu-time`.

All 492 comparisons passed across four scenes. These include the complex
field and both derivatives, beam moments, profile images and power, ghost
segments, detector hits, clipping and warnings. Floating arrays use relative
tolerance 1e-7 and absolute tolerance 1e-10. IDs, status codes and notes
must agree exactly. Separate analytical tests cover coherent cancellation,
clipped beams, and scalar and polarized field derivatives.
