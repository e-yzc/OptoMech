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
