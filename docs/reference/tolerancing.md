# Bench and sequential tolerancing

**Beta**. Start with the [Bench Builder sensitivity exercise](../site/bench_optimize.md#test-detector-placement-beta) or [manufacturing errors in Lens Design](../site/lens_optimize.md#test-manufacturing-errors-beta).

For a joint search over process grades, material prices and optical geometry, see [manufacturing yield and cost](thermal.md#manufacturing-yield-and-cost-in-the-design-objective).

To optimize an installed prescription before assessing yield, see [co-design across temperatures](thermal.md#co-design-across-temperatures).

For sequential barrels with annular spacers, retainers and detector flanges, see [barrel mechanics](thermal.md#sequential-lens-barrels).

For housing contraction, glass expansion and yield across temperatures, see [thermal analysis](thermal.md).

Use a two-sided sweep to see which single placement errors can violate a requirement.
Use Monte Carlo to estimate the fraction of assemblies that meet every requirement
before adjustment. Start with the [fold mirror](../../examples/tolerancing/fold.yaml).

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

For automatic motion from table bolts, mount shoulders, spacers and sensor seats, see [installed hardware](thermal.md#expansion-from-the-installed-hardware).

## Reports and visualization

Generate an offline HTML report for review or a CSV table for analysis.
Both the standalone CLI and the development command keep the JSON result on
standard output. Choose a new file for each export. Existing paths are refused.

```sh
optomech tolerance examples/tolerancing/fold.yaml --report sensitivity.html
optomech tolerance examples/tolerancing/recovery.yaml --monte-carlo 2048 --seed 73 --compensate --report recovery.html
optomech tolerance examples/tolerancing/prescription.yaml --compensate --report channels.csv
optomech tolerance examples/tolerancing/cost.yaml --allocate --seed 73 --report cost.html
```

The C++ renderer builds both formats from the study result. HTML has no
external dependencies or scripts. Print it from a browser for a paper copy.
CSV uses UTF-8 and the columns `section`, `label`, `value`, `context` and
`status`. Yield values in CSV are fractions. Text fields starting with
spreadsheet formula characters receive a leading apostrophe.

- Sensitivity compares each signed probe to the nominal reading. Bars
  show the fraction of an upper limit or the absolute throughput or
  coverage fraction. Bars stop at 100%. Read the value and pass flag
  for overshoot and missing light. Sequential rows identify field and wavelength.
- Monte Carlo shows yield and Wilson intervals, failure counts per requirement
  and the first failure index when available. With compensation it includes
  verified recovery and adjuster use. Failures can overlap. Use `--replay N`
  with the same seed and compensation setting to inspect offsets, commands
  and achieved settings. Adding `--details` renders every trial and increases
  memory and file size with the population.
- Worst case lists the witness offsets and limiting measurement. Robust design
  and allocation open with the independent validation comparison. For an
  enumerated allocation with multiple frontier points, the step plot shows
  the highest **training** yield at each spending limit. The vertical dashed
  line marks a budget inside the plotted range. The outlined point marks
  the selected grade pair when it lies on the frontier. Intermediate prices
  buy the preceding available grade combination.
- Keep the input scene and JSON for reproduction. Reports summarize the
  study and do not contain the complete prescription or correlation model.

Render again in Python without another trace.

```python
from optomech import prepare_tolerance
from optomech.tolerancing import tolerance_report

study = prepare_tolerance("examples/tolerancing/cost.yaml")
result = study.allocate(seed=73)
html = tolerance_report(result)
csv_text = tolerance_report(result, "csv")
```

## Describe the installation

Append this block to [the beam expander](../../examples/beam_expander.yaml)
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
Add a signed `bias` in the row's units to shift its center from zero.
Rows are independent unless grouped under `correlations`. Sensitivity traces
minus and plus one scale around each bias, holding other rows at their biases
even when correlated. These probes do not bound the combined error.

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
or radius is null. Failure counts can overlap. Monte Carlo reports yield,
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

The study supports scalar geometric beams, singlet prescriptions and ordered surface tables.
It excludes wave propagation, polarization, ghosts, translation stages, collisions
and CAD qualification. On installed benches, compound and cylindrical lenses cannot be targets of
manufacturing errors. Use a surface table for cemented optics.
A truncated trace aborts the study. A low yield does not predict aligned yield.

## Robust design and tolerance allocation

Start with the [correlated height example](../../examples/tolerancing/robust.yaml).
The beam and camera share some vertical motion. The mirror preserves beam height,
so the spot displacement equals the absolute difference between the two heights.

```sh
optomech tolerance examples/tolerancing/robust.yaml --worst-case
optomech tolerance examples/tolerancing/robust.yaml --robust-design --seed 73
optomech tolerance examples/tolerancing/robust.yaml --allocate --seed 73
```

The equivalent prepared study methods are `worst_case()`, `robust_design(seed=73)`
and `allocate(seed=73)`. Both interfaces use the same C++ sampler, transport and
bounded search. Each command starts from the input file. To combine searches,
apply the selected values to the corresponding error rows before the next run.
Use `--compensate` or `compensate=True` to score verified readings after adjustment.
Each fixed design applies to all assemblies. Individual compensators can vary
from assembly to assembly.

### Shared errors

```yaml
  errors:
    - {of: beam, vary: z, sigma_mm: 0.09, bias: 0.06}
    - {of: camera, vary: z, sigma_mm: 0.08}
  correlations:
    - errors: [beam.z, camera.z]
      matrix: [[1, 0.6], [0.6, 1]]
```

Refer to each error by its explicit name or the default `of.vary`. Each error
may appear in at most one block. Supply a symmetric positive semidefinite
matrix with unit diagonal in the listed order. The sampler mixes standard
normals using a Cholesky factor, then maps each uniform row through the normal
CDF. Thus the entries specify Gaussian correlations. Two normal rows have the
specified Pearson correlation ρ. Two uniform rows have Pearson correlation
6 asin(ρ/2)/π. Perfect shared or opposing errors use +1 or −1. Separate blocks
are independent. For the example the standard deviation of the relative height
is √(0.09² + 0.08² − 2 × 0.6 × 0.09 × 0.08) mm.

### Bounded worst case

`worst_case` is optional. Its defaults are `normal_sigma: 3` and
`max_evaluations: 128`. Each uniform row spans its half width and each normal
row spans the specified multiple of sigma, centered on its bias. This box
includes rare combinations even with strong full-rank correlations. Exact
positive or negative links between like distributions share one coordinate.
Other singular dependencies require Monte Carlo and are rejected by this search.
Compensator repeatability uses the same trial-zero draw for every candidate.

The engine probes the center and extremes, enumerates corners when the budget
allows, then refines by bounded direction polling. A failure outranks any pass.
Within each group the search maximizes the largest requirement loss. Upper
limits use value divided by the limit (denominator floor 1e−12). Lower limits
use one plus the shortfall, with credit for exceeding the limit. Coverage
shortfalls can raise the loss. Ordinary losses are capped at 1e10, missing
beams score 1e11 and invalid geometry scores 1e12. Read `passed` and the
measurement flags for actual acceptance. The returned `offsets` include biases.
`limiting_requirement` indexes the expanded measurements from zero.
The example reaches 0.57 mm at +0.33 mm beam and −0.24 mm camera offsets.
The witness is a sampled bound violation. A passing search cannot certify
the entire box or the tails of an unbounded distribution.

### Fixed design offsets and production widths

```yaml
  robust_design:
    variables:
      - {error: camera.z, min: -0.12, max: 0.12}
    samples: 512
    validation_samples: 4096
    max_evaluations: 32
  allocation:
    variables:
      - {error: beam.z, min: 0.01, max: 0.12, weight: 2}
      - {error: camera.z, min: 0.01, max: 0.12}
    criterion: wilson_lower
    target_yield: 0.90
    samples: 512
    validation_samples: 4096
    max_evaluations: 64
```

Each variable names one error. Its bounds use that row's units and must
include the initial value. Robust design changes the signed `bias` within
those bounds, keeping the reference centroid fixed. The solver maximizes
joint yield, breaking ties by lower mean and then lower peak loss.
Allocation changes the positive sigma or half width. By default it minimizes the sum
of weight × original scale / proposed scale over variable rows. Weights
default to one. This cost is a relative manufacturing effort proxy.
For quoted prices and spending limits see [cost and yield optimization](#cost-and-yield-optimization).
`criterion` defaults to `empirical` for observed yield. Use `wilson_lower` to
require the lower endpoint of the 95% Wilson interval to meet `target_yield`.
If no feasible candidate is found the solver returns the highest observed
yield with `training.target_met` false.

Both searches default to 128 training trials, 512 validation trials and 64
candidate evaluations. Each count accepts integers from 1 to 100000.
The budget includes the starting design and excludes two validation runs.
The native poll reuses identical random draws across candidates and caches
repeated probes. The report compares `baseline` and `selected` on the same
training indices starting at zero and on disjoint validation indices starting
at `samples`. For replay, copy `selected.biases` to the corresponding bias
keys or `selected.scales` to the existing scale keys. Keep the seed and error
order, then use `monte_carlo(validation_samples, first=samples, seed=73)`
with the original compensation setting.

Check `status`, `evaluations` and the independent validation results separately.
These searches provide no global guarantee. Selection can make training
intervals optimistic. With seed 73 the example moves the camera bias to
+0.06159 mm and improves validation yield from 68.16% to 80.98%. A separate
allocation from the original file meets the training criterion but passes
only 3681 of 4096 fresh assemblies (89.87%, interval 88.91–90.76%).
Its validation target remains unmet. Use fresh trials after any further tuning.

## Cost and yield optimization

Run the [priced bench example](../../examples/tolerancing/cost.yaml) with
`optomech tolerance examples/tolerancing/cost.yaml --allocate --seed 73`
or call `prepare_tolerance("examples/tolerancing/cost.yaml").allocate(seed=73)`.
Both use the same native search on benches or sequential prescriptions.
Use `--compensate` to score yield after alignment or refocus.

Choose one objective under `tolerancing.allocation`.

| Objective | Required input | Selection among feasible candidates |
|---|---|---|
| `minimize_cost` (default) | `target_yield` | Lowest build cost, then highest yield |
| `maximize_yield` | `cost_budget` | Highest yield, then lowest build cost |
| `minimize_cost_per_good` | Positive observed yield | Lowest build cost divided by observed yield |

You can impose both constraints in any mode. The cost budget always applies
to one attempted build. A yield target uses the observed fraction or the
lower 95% Wilson endpoint according to `criterion`. The criterion controls
feasibility. Cost per good unit always uses the observed fraction and is
null for zero passes. It assumes independent builds, full cost on every
attempt and scrapping failures without salvage or rework.

### Enter prices

Use one common `cost_unit` label (default `units`) and enter all prices in
that unit. Each build costs `fixed_cost` (default zero) plus the sum of
`variable_costs`. Include unchanging expenses once in the fixed amount.
Use incremental prices for features on the same part to avoid counting
a base price twice. The engine does no currency conversion, catalog pricing
or automatic costing of compensator travel. Example prices are illustrative.

This block combines a discrete quote with a continuous curve for the
[sequential pair](../../examples/tolerancing/prescription.yaml).

```yaml
  allocation:
    objective: maximize_yield
    cost_unit: USD
    fixed_cost: 30
    cost_budget: 55
    variables:
      - error: front.r1
        grades:
          - {scale: 0.05, cost: 18}
          - {scale: 0.15, cost: 9}
          - {scale: 0.30, cost: 4}
      - error: rear.gap_after
        min: 0.03
        max: 0.4
        cost: {reference_scale: 0.25, reference_cost: 5, exponent: 1.5}
```

- Grades specify 2 to 10000 positive scales in increasing order with
  positive, nonincreasing prices. Include the original scale for comparison.
  The solver can select only listed grades.
- Continuous costs follow `reference_cost × (reference_scale / scale)^exponent`.
  Use a positive reference price and scale. The exponent defaults to 1 and
  must be positive and at most 10. The price reference stays fixed when
  replaying a different initial tolerance.
- Scales use the existing error's sigma or half width in its original units.
  Give every variable a price model or keep all variables in relative
  weight mode. Use fixed costs and unit labels only with explicit prices.

### Interpret the search

When the product of all grade counts fits `max_evaluations` and every
variable has grades, C++ evaluates every combination. The report gives
`status: enumerated` and a `training_frontier` sorted by price. Each point
improves yield over every cheaper choice. The frontier includes choices
outside the constraints to show what extra spending could buy. Exhaustive
coverage applies only to those grades on those training draws.

For larger grids, curves and mixed plans, the bounded search snaps grade
coordinates to quoted levels and checks neighboring grades. A limited search
can miss a better combination. Check `selected.training.feasible` and
`selected.validation.feasible` separately. If the solver finds no feasible
choice it prefers the highest yield within budget, or the cheapest visited
choice if all exceed budget. Inspect `budget_met` and `target_met` when
the corresponding constraints are present.

In the priced bench example, nine combinations fit the search budget.
At seed 73 the solver selects 0.045 mm source and 0.040 mm camera sigma
for $52 per attempt under a $55 limit. Validation yield rises from 67.81%
to 85.24% on 8192 fresh draws. The additional yield raises the cost per
passing unit from $57.51 to $61.00. With `minimize_cost_per_good` the
original $39 grades win instead.

## Manufacturing errors

Use the [installed singlet](../../examples/tolerancing/singlet.yaml) to combine
manufacturing errors, decenter and camera height adjustment. The
[sequential pair](../../examples/tolerancing/prescription.yaml) uses the nominal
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

Singlet studies inherit the prescription's `fields_deg`. An explicit
`tolerancing.fields_deg` replaces the entire grid. If neither is present,
the study uses one on-axis field. Every selected field is checked, including
zero-weight fields. Sampling defaults to 200 rays per field and wavelength.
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

## Surface-table tolerancing

Use [the cemented doublet](../../examples/tolerancing/doublet.yaml) to trace a
finite object through a stop, two glasses sharing a curved interface and a
conic rear surface with polynomial terms. The study uses the native ordered
surface tracer for all assemblies. Both the standalone CLI and the prepared
Python study consume the same YAML.

```sh
optomech tolerance examples/tolerancing/doublet.yaml --sensitivity --compensate
optomech tolerance examples/tolerancing/doublet.yaml --monte-carlo 128 --seed 73 --compensate
optomech tolerance examples/tolerancing/doublet.yaml --worst-case --compensate --report worst.html
```

Start with `kind: sequential-surfaces` and add a `tolerancing` mapping.
The surface numbers match the input table, including coordinate breaks.
`S0` is the object. In this example `S1` is the stop, `S3` is the cemented
interface, `S4` is the exit face and `S5` is the image. A change to `S3`
moves or reshapes the shared interface only once.

```yaml
tolerancing:
  rays_per_wavelength: 73
  errors:
    - {of: S3, vary: radius, half_width_mm: 0.05}
    - {of: S3, vary: index, sigma_index: 0.0003}
    - {of: S4, vary: a4, half_width_coefficient: 1.0e-8}
    - {of: S4, vary: thickness, half_width_mm: 0.3}
  requirements:
    - {at: image, measure: rms_radius_mm, max: 0.987}
    - {at: image, measure: throughput, min: 0.8}
  compensators:
    - {of: S4, vary: adjust_gap_mm, min: -0.3, max: 0.3, resolution: 0.025}
  max_evaluations: 26
```

The following scale suffixes apply to both `half_width_` and `sigma_`.

| Variable | Suffix | Meaning |
|---|---|---|
| `radius` | mm | Signed finite radius |
| `thickness` | mm | Nonzero finite distance to the next row, including the signed image gap in a folded design |
| `semi_diameter` | mm | Finite clear radius |
| `index` | index | Offset added at every wavelength to the medium after this row, retained through mirrors and breaks |
| `conic` | conic | Dimensionless conic constant on a curved surface |
| `a2`, `a4`, `a6`, … | coefficient | Additive coefficient of the indicated radial power. For power p the unit is mm^(1−p). Supply a finite aperture and include the A4 or higher term in the nominal list, even if zero. |
| `decenter_x`, `decenter_y` | mm | Transverse displacement in the incoming coordinate frame |
| `tilt_x_deg`, `tilt_y_deg`, `roll_deg` | deg | Changes to the row's X, Y or Z Euler angle |

Decenter and tilt must follow the stop. An optical row changes its own pose.
A coordinate break transforms subsequent rows. The entrance pupil diameter
stays fixed at its nominal value. Entrance pupil location and iterative
aiming are recomputed for each assembly and wavelength. Fields default to
the table's `fields_deg` and can be overridden in the study. Every selected
channel must pass independently, including channels with zero nominal weight.
Use a fixed configuration, with any design optimization already applied.
For imported designs, convert to surface YAML first and then attach the study.
Keep the study file separately when exchanging optical geometry.

Nonpositive apertures or indices, sign reversals of nonzero thicknesses or
radii and non-real conic rims invalidate the trial. Positive centered gaps
between ordinary adjacent forward profiles are checked for intersection.
This clearance check does not certify tilted, decentered, folded or A2
surfaces. Verify mechanical clearance separately. The model traces scalar
geometric rays and uses scalar coating powers or Fresnel transmission.

### Validation and regression limits

The doublet requirement is an illustrative threshold near nominal RMS for
this 73-ray sample. It is not a production acceptance specification. For
repeatable cross-engine checks run the following command.

```sh
uv run --with optiland==0.7.1 pytest -q tests/verification/test_surface_trace_vs_optiland.py
```

The independent reference rebuilds four perturbed doublets in Optiland
at front radii 49.85 and 50.15 mm or image gaps 39.7 and 40.3 mm. Two
fields and three wavelengths yield 24 RMS comparisons at 1e−9 mm absolute
tolerance and 24 transmission comparisons at 1e−12. The power reference
uses the unpolarized Fresnel equations with directions from Optiland.
Additional tests cover exact plane-interface losses, internal stop aiming,
coordinate breaks, a folded paraboloid and discrete refocus.

## Recover failed assemblies

Use the [mounted fold mirror](../../examples/tolerancing/recovery.yaml) to compare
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

When the complete discrete grid fits the evaluation budget, the solver
checks remaining settings until it finds a pass or exhausts the grid.
The zero command reuses the initial reading. One trace is reserved for
physical verification. Mixed searches also probe coarse travel limits.
For a compensated worst case, inspect `alignment.settings` for the selected
commands, actual settings and travel bounds. Measurements include the
limit, coverage threshold and, for ordered designs, field and wavelength.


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

[Archived timing results](https://github.com/e-yzc/OptoMech/blob/ff3f0275b379aec262c7c77f13b7b0ea6e1da32e/docs/tolerancing.md#benchmark) cover the earlier tolerance and manufacturing benchmarks.
