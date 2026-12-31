# Bench and sequential tolerancing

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
Placement errors compose in list order about the nominal element or source position.
List rotations before translations to keep a decenter independent of tilt.

## Read the result

On a bench, each requirement applies to the combined light of all sources at one detector.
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

The study supports scalar geometric beams and centered singlet prescriptions.
It excludes wave propagation, polarization, ghosts, translation stages, collisions
and CAD qualification. Compound and cylindrical lenses cannot be targets of
manufacturing errors.
A truncated trace aborts the study. A low yield does not predict aligned yield.

## Manufacturing errors

Use the [installed singlet](../examples/tolerancing/singlet.yaml) to combine
manufacturing errors, decenter and camera height adjustment. The
[sequential pair](../examples/tolerancing/prescription.yaml) uses the nominal
solution of `examples/sequential/pair.yaml` with two fields, three wavelengths
and a common focus adjustment. Both examples use illustrative distributions.
Check vendor specifications before assigning tolerances to purchased parts.

```sh
optomech tolerance examples/tolerancing/singlet.yaml --sensitivity
optomech sequential examples/tolerancing/prescription.yaml --trace-field-deg 1 0
optomech tolerance examples/tolerancing/prescription.yaml --monte-carlo 1000 --seed 73 --compensate
optomech tolerance examples/tolerancing/prescription.yaml --replay 7 --seed 73 --compensate
```

Use the same `of` and `vary` rows as for placement errors. Each manufacturing
row adds a signed deviation to a circular singlet. Face numbering follows
the installed prescription after any flip, in forward propagation order.

| vary | Uniform half width or normal sigma | Interpretation |
|---|---|---|
| r1, r2 | half_width_mm, sigma_mm | Signed front or rear radius. A positive change makes a negative radius less negative. A plane has no finite radius to perturb. |
| thickness | half_width_mm, sigma_mm | Center thickness between the vertices |
| gap_after | half_width_mm, sigma_mm | Air gap after a sequential lens, including the final distance to the image |
| index | half_width_index, sigma_index | Additive refractive index change, identical at each wavelength for that lens |
| wedge_x_deg, wedge_y_deg | half_width_deg, sigma_deg | Tilt of a planar rear face toward local X or Y about its vertex |

The index offset changes refraction and Fresnel transmission at both
interfaces while preserving the nominal dispersion differences. A fixed
coating reflectance stays fixed. Wedge components set the exit normal
proportional to `[tan(x), tan(y), 1]` in the lens frame. The model retains the
circular aperture in the tilted face plane. It checks clearance conservatively
using the maximum wedge height across the rim. It does not model edge grinding.

An installed bench keeps the midpoint of the two vertices fixed while
thickness changes. The native engine updates both faces, the barrel edge and
the wavelength table before applying placement errors and moving adjusters.
Holders stay as installed. Verify retaining geometry separately. A sequential
train fixes the first vertex and accumulates thicknesses and gaps downstream.
Changing a thickness therefore moves every following vertex and the image
plane. Use a bench scene for independent spatial placements.

### Fields, wavelengths and refocus

For `kind: sequential`, attach a study to the fixed prescription as follows.
The names here match the two-lens example.

```yaml
tolerancing:
  rays_per_wavelength: 200
  fields_deg: [[0, 0], [1, 0]]
  errors:
    - {of: front, vary: r1, half_width_mm: 0.15}
    - {of: rear, vary: index, sigma_index: 0.0003}
    - {of: rear, vary: gap_after, half_width_mm: 0.25}
  requirements:
    - {at: image, measure: rms_radius_mm, max: 0.015}
    - {at: image, measure: throughput, min: 0.8, wavelength_nm: 587.6}
  compensators:
    - {of: rear, vary: adjust_gap_mm, min: -0.3, max: 0.3, resolution: 0.005}
```

The defaults are one on-axis field and 200 rays per field and wavelength.
The pupil is shared by all realizations. Each requirement expands in field
order, then wavelength order. The optional `wavelength_nm` selects one listed
wavelength. Each result reports its field and wavelength in `requirements`.
Throughput is relative to incident power in that channel. Centroid displacement
uses that channel's nominal centroid. A pass requires all expanded limits.
The native ordered tracer retains its vectorized path for centered systems.
Nonzero wedge uses the scalar ordered intersection and refraction kernels in
the rotated exit frame.

Use `--compensate` to vary the final gap by one common offset for the whole
assembly. Specify `adjust_gap_mm` on the last lens with explicit `min` and
`max` bounds including zero. These limits come from the study, since a
prescription has no mount inventory. The offset adds to the manufactured
image gap. The same resolution, repeatability and verification rules apply
as on the bench. The ordinary `optimize` block never runs during a study.

A nonpositive thickness, overlapping prescription surfaces, a radius crossing
zero, invalid refractive index or excessive wedge can invalidate a sample.
The summary includes `invalid_geometry` in the failed population. Replay
shows `invalid_geometry: true` and null measurements for that sample.
The solver skips such assemblies. A valid geometry with clipped or missing
rays follows the normal coverage rules.

In Python use `prepare_tolerance(path)` for either input format. The
standalone CLI and Python binding share the C++ study implementation.

### Reproduce a travel limit

With the supplied two-field example, 1,000 assemblies and seed 73, 611
assemblies passed as built and 999 after refocus. Repeating the study with
800 and 3,200 rays per field and wavelength preserved every pass decision
from the 200-ray run. The limits and distributions are illustrative.

```sh
optomech tolerance examples/tolerancing/prescription.yaml --replay 302 --seed 73 --compensate
```

Trial 302 used all 0.30 mm of negative focus travel. At 486.1 nm and a
1° horizontal field, the RMS radius was 15.369 µm against a 15 µm limit.
An independent trace of that channel at each of the 121 permitted settings
confirmed that the lower stop was the best available setting.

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
`evaluation_limit`, `iteration_limit`, `no_recovery` and `invalid_geometry`.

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

Run `uv run python benchmarks/manufacturing.py` for an installed singlet, a
two-field sequential pair and the same pair with exit wedge. Each workload
compares native as-built and compensated runs on identical draws and checks
that changing the worker count preserves the complete summary. The Python
harness times one native call per population. Change `--rays`, `--trials`,
`--seed` and `--repeats` to explore other workloads.

### Manufacturing benchmark results

The default manufacturing benchmark used 64 assemblies, seed 73 and 200
rays per field and wavelength. These are median wall times from three runs
on macOS arm64 with 10 workers and concurrent workloads. Use the script
to measure local performance. Both worker settings produced the same
reports. The paired times include the as-built trace and recovery.

| Workload | Rays per assembly | As built | With recovery | Passes before → after |
|---|---:|---:|---:|---:|
| Installed singlet | 200 | 6.17 ms | 75.33 ms | 33 → 64 |
| Centered pair | 1,200 | 2.53 ms | 6.64 ms | 34 → 64 |
| Pair with rear wedge | 1,200 | 13.84 ms | 37.87 ms | 34 → 64 |

### Beam expander benchmark results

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
