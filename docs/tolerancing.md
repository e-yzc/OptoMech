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
manufacturing variations, translation stages, collisions and CAD qualification.
A truncated trace aborts the study. A low yield does not predict aligned yield.

## Recover failed assemblies

Use the [mounted fold mirror](../examples/tolerancing/recovery.yaml) to compare
as-built and aligned populations with exactly the same errors.

```sh
optomech tolerance examples/tolerancing/recovery.yaml --monte-carlo 10000 --seed 73 --compensate
optomech tolerance examples/tolerancing/recovery.yaml --replay 1 --seed 73 --compensate
optomech tolerance examples/tolerancing/recovery.yaml --sensitivity --compensate
```

The scene allows a centroid displacement of 0.01 mm after a 100 mm path.
The 0.05° uniform half width gives an angular acceptance of
atan(0.01 / 100) / 2 ≈ 0.002865° after converting to degrees. An unadjusted
assembly therefore passes about 5.73% of the time. A ±0.03° yaw correction
raises the theoretical yield to about 65.73%. Each 0.001° step is narrower
than the acceptance interval, so the reachable intervals overlap.
These travel and resolution values are study assumptions. Verify critical
specifications with the vendor before selecting hardware.

Declare only the controls available to the technician. The example uses
the following entries inside the existing `tolerancing` mapping.

```yaml
  compensators:
    - {of: fold, vary: adjust_yaw_deg, min: -0.03, max: 0.03, resolution: 0.001}
  max_evaluations: 24
```

| Control | Motion and limits |
|---|---|
| adjust_yaw_deg | Rotate the optic and moving plate around the seat, within the mount's angular range |
| adjust_pitch_deg | Tilt the optic and moving plate about the transverse axis, accounting for installed pitch |
| adjust_height_mm | Move the post and mount vertically, within the post extension limits |
| adjust_post_deg | Swivel around the installed post axis, using the canonical range from −180° to 180° |

The seat coordinates and stops come from the original installation. Optical
errors follow the moving seat. The front plate tilts before yaw, then the
assembly swivels and changes height. The base and holder remain fixed.
The native transport checks ray blocking at every placement. It does not
check collisions, clearance during motion or whether a technician can reach
the knobs. A full turn is a coordinate convention for the post, so choose
practical bounds for a real alignment.

All readings start at zero. Optional `min` and `max` narrow the installed
range and must include zero. Use the control's units for all four options.
A positive `resolution` restricts commands to multiples of that increment
inside the bounds. A positive `repeatability_sigma` adds an independent
zero-mean normal positioning error to each nonzero final command, clipped to
the effective bounds. Both default to zero. The solver does not see the
final positioning error. A replay reproduces it using a separate random
stream from the assembly errors. Sensitivity uses seed zero.

### Search and verification

Without `--compensate`, the command only scores as-built assemblies. With
compensation, passing units retain their initial settings and cost no extra
traces. Failed units use the signed centroid response to estimate a coupled
correction with damped least squares. When centering is unavailable or
insufficient, a bounded local search probes actuator settings, including
combined moves. It ranks missing beams first, then requirement violations,
then centering error. The search stops on a passing command. It does not
seek the largest possible margin or prove that a failed unit is irrecoverable.

`max_evaluations` defaults to 64 extra traces per failed unit and accepts
integers from 2 through 10,000. One trace is reserved to verify the final
setting after repeatability. Repeated commands on the same grid reuse their
search scores. An iteration or evaluation limit is a search outcome. Only
the verified result counts toward aligned yield.

```python
from optomech import prepare_tolerance

study = prepare_tolerance("examples/tolerancing/recovery.yaml")
report = study.monte_carlo(10_000, seed=73, compensate=True)
print(report["yield"], report["aligned"]["yield"])
failed = report["aligned"]["first_failure"]
if failed is not None:
    trial = study.replay(failed, seed=73, compensate=True)
    print(trial["alignment"])
```

Top-level results always describe the original population. The `aligned`
summary reports the verified pass count, recovered units, extra evaluations,
and how many passing commands failed after setting (`lost_after_setting`).
It includes a separate Wilson interval for aligned Monte Carlo yield.
Each requirement reports `aligned_failures`. Per-control summaries give
installed limits, effective bounds, mean absolute travel over all units,
peak absolute travel and the number of nonzero settings at a bound.

Use `--details` or replay to see `alignment.settings` in compensator order.
Each contains the requested command, actual setting, limit flag and remaining
negative and positive travel. Compare `alignment.search_status` with
`alignment.result.passed` to distinguish a search failure from a positioning
error. The available statuses are `already_passed`, `target_met`,
`evaluation_limit`, `iteration_limit` and `no_recovery`.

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

Run `uv run python benchmarks/alignment.py` to measure the extra cost of
two-axis alignment on the beam expander. The benchmark alternates paired and
as-built runs, checks thread-independent reports and verifies each final pose
on both cameras against the installed Python bench outside the timed region.
It reports the median time, extra trace count and assemblies per second for
one worker and the configured worker limit.

### Example benchmark results

On a macOS 26.5.2 arm64 host with other workloads running, the default seed
73 produced 3 passes before alignment and 64 after alignment at both ray
counts. Each of the 61 recoveries used four additional traces. All 64 final
settings agreed with independent installed-bench measurements at both cameras.
The times below are medians of three runs per case. Use them as an example of
the workload, since machine load varied during this run.

| Rays per assembly | Workers | As-built study, 64 units | Paired study, 64 units |
|---:|---:|---:|---:|
| 300 | 1 | 191 ms | 666 ms |
| 300 | 10 | 45 ms | 263 ms |
| 3,000 | 1 | 845 ms | 5,787 ms |
| 3,000 | 10 | 335 ms | 2,066 ms |
