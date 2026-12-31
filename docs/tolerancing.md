# Installed bench tolerancing

Use a two-sided sweep to see which single placement errors can violate a requirement.
Use Monte Carlo to estimate the fraction of assemblies that meet every requirement
before adjustment. Start with the [fold mirror](../examples/tolerancing/fold.yaml).

```sh
optomech trace examples/tolerancing/fold.yaml
optomech tolerance examples/tolerancing/fold.yaml --sensitivity
optomech tolerance examples/tolerancing/fold.yaml --monte-carlo 10000 --seed 73
optomech tolerance examples/tolerancing/fold.yaml --replay 7 --seed 73
```

The mirror is 100 mm from the camera. A rotation of 0.05° moves the spot by
100 tan(0.1°) = 0.17453 mm. Either extreme fails the 0.1 mm requirement.
For a uniform error from −0.05° to +0.05°, the expected yield is
atan(0.1 / 100) in degrees divided by 0.1°, or 57.30%.

## Describe the installation

Append this block to [the beam expander](../examples/beam_expander.yaml)
to study two independent errors. The numbers are illustrative.

```yaml
tolerancing:
  errors:
    - {of: L2, vary: local_x, half_width_mm: 0.025}
    - {of: M1, vary: tilt_y_deg, sigma_deg: 0.01}
  requirements:
    - {at: cam_transmitted, measure: centroid_displacement_mm, max: 0.1}
    - {at: cam_reflected, measure: throughput, min: 0.4}
```

Ordinary tracing uses the nominal bench. The tolerance command validates the block
and studies the bench as written. If alignment is needed first, use a solved scene.
The study keeps the nominal hardware and blockers fixed. Displacing a lens moves
its faces and rim together. Moving a source transforms its emitted rays. Neither
action relocates the holder. Check available clearance and fit separately.

Each row targets one element or source and optionally has a unique `name`.
Choose one positive scale per row. A half width specifies a symmetric uniform
distribution and a sigma specifies an unbounded, zero-mean normal distribution.
Rows are independent. Sensitivity traces minus and plus one scale for each row,
holding the others at zero. These probes do not bound the combined error.

| vary | Scale keys | Meaning |
|---|---|---|
| x, y, z | half_width_mm or sigma_mm | World translation |
| local_x, local_y, local_z | half_width_mm or sigma_mm | Nominal optical frame translation |
| tilt_x_deg, tilt_y_deg, roll_deg | half_width_deg or sigma_deg | Right-handed rotation about nominal local X, Y or Z |

Local Z follows the optical axis. For a horizontal beam local X is
world up crossed with the axis, normalized, and local Y points up.
The frame follows the engine's `frame_from_axis` convention near vertical.
Operations compose in list order about the nominal element or source position.
List rotations before translations to keep a decenter independent of tilt.

## Read the result

Each requirement applies to the combined light of all sources at one detector.
A missing beam fails even a zero minimum. Power weights the centroid and radius.
Coverage counts distinct positive-power launch IDs divided by all launched rays.
Split branches can reach different detectors. Check throughput as well as coverage.

| Measure | Bound | Default min_coverage |
|---|---|---|
| centroid_displacement_mm | max distance from nominal centroid in detector coordinates | 1 |
| rms_radius_mm | max RMS radius about the trial centroid | 1 |
| throughput | min fraction of emitted power received | 0 |
| coverage | min fraction of launch IDs seen | 0 |

Set `min_coverage` explicitly for a deliberately clipped beam. A missing centroid
or radius is null. Failure counts can overlap. Only Monte Carlo reports yield,
a 95% Wilson interval and the zero-based first_failure index (null if all pass).
The interval estimates sampling error across assemblies. Repeat near-threshold
studies with denser rays to check the separate optical sampling error.

Use `--details` for per-trial results. Offsets and measurements follow the
reported error and requirement order. A summary uses bounded batches, while
detailed output grows with trial count. Replay needs the same scene, error order,
seed and index. Keep the build and platform fixed for bitwise comparisons.

```python
from optomech import prepare_tolerance

study = prepare_tolerance("examples/tolerancing/fold.yaml")
sweep = study.sensitivity()
result = study.monte_carlo(10_000, seed=73)
if result["first_failure"] is not None:
    print(study.replay(result["first_failure"], seed=73))
```

Use `ToleranceStudy(yaml_text)` for in-memory YAML. The native study prepares
the catalog, launch and nominal measurements once. Each call releases the GIL,
runs the geometric transport with one thread per assembly and reduces results
in index order. Set `OPTOMECH_NUM_THREADS` to limit parallelism. Use
`first=` to run a contiguous subset of Monte Carlo trials.

This release supports scalar geometric sources in the native bench format.
It excludes wave propagation, polarization, ghosts, sequential prescriptions,
manufacturing variations, compensation, collisions and CAD qualification.
A truncated trace aborts the study. A low yield does not predict aligned yield.

## Benchmark

Run `uv run python benchmarks/tolerancing.py` from the checkout. The benchmark
uses the same sampled lens and mirror offsets for the native study and installed
`evaluate_many` batches of 64. It checks individual pass decisions before reporting median
wall time and assemblies per second. Setup and warmup are excluded. The baseline
receives precomputed placements. Native timing includes sampling. Keep other
builds and tests idle when comparing machines.

On macOS or Linux, run `uv run python benchmarks/tolerancing.py --memory-only --rays 3000`
in a fresh process to measure peak resident bytes for a native summary run.
The total includes Python, imported libraries and the prepared bench. It excludes
the baseline and detailed trial storage. Change `--trials` to compare populations.
