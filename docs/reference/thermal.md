# Thermal analysis and tolerancing

**Beta**. Follow the [Python temperature study](../site/python.md#test-the-same-build-at-two-temperatures-beta) or [compare temperatures in Lens Design](../site/lens_optimize.md#compare-temperatures-beta).

Use `thermal` to trace a nominal assembly at a set of uniform temperatures. Use
`tolerance` on the same file to test manufactured assemblies at those temperatures.
Both commands use the native scalar geometric tracer. Temperatures are absolute kelvin,
positions and lengths are millimetres, and wavelengths are nanometres.

```sh
uv run optomech thermal examples/thermal/housing.yaml
uv run optomech thermal examples/thermal/pair.yaml
uv run optomech tolerance examples/thermal/pair.yaml --sensitivity
uv run optomech tolerance examples/thermal/pair.yaml --monte-carlo 1024 --seed 73 --compensate --report pair.html
uv run optomech tolerance examples/thermal/pair.yaml --replay 294 --seed 73 --compensate
```

Python exposes the same results through `optomech.tolerancing.thermal(path)` and
`optomech.prepare_tolerance(path)`. For a sequential barrel,
`sequential` evaluates the reference design with the same file. Other ordinary
`trace` and `sequential` inputs should omit the thermal block.

## Sequential lens barrels

The [barrel example](../../examples/thermal/barrel.yaml) uses the same file for optical
design, mechanical dimensions, uniform temperatures and manufacturing yield.

```sh
uv run optomech sequential examples/thermal/barrel.yaml
uv run optomech sequential examples/thermal/barrel.yaml --optimize solved.yaml
uv run optomech thermal solved.yaml
uv run optomech tolerance solved.yaml --sensitivity
uv run optomech tolerance solved.yaml --monte-carlo 1024 --seed 73 --compensate --report barrel.html
uv run optomech tolerance solved.yaml --replay 4 --seed 73 --compensate
```

Add a top-level `barrel` to a `kind: sequential` air-spaced singlet prescription.
The optical inputs retain the full physical lens diameters. Supply the bore and
annular contact diameters in mm. The illustrative assignments below use the
built-in material models. Check those assumptions against the intended hardware.

```yaml
barrel:
  material: aluminum_6061_t6
  bore_mm: 12.04
  shoulder_id_mm: 10
  spacers:
    front: {material: titanium_grade_5, id_mm: 10.5, od_mm: 12}
  retainer: {material: stainless_304, id_mm: 10, od_mm: 12, thickness_mm: 2, clearance_mm: 0.15}
  detector: {material: invar_36, flange_to_sensor_mm: 5}
```

Each spacer key names the preceding lens. Supply one per inter-lens gap.
A single lens needs no spacer. The barrel replaces `thermal.gaps`. A room
temperature prescription can omit `thermal` entirely. For a sweep, supply
`thermal.reference_k`, `thermal.cases` and any custom models in
`thermal.materials`. Model validity is checked when running the thermal study.

### From an optical design to a stack

The first shoulder sets axial zero. Positive coordinates point toward the image.
At each annular seat the contact spans the overlap of the metal and lens radii.
The front contact uses the minimum sag there and the rear uses the maximum.
A planar exit with wedge adds the rise at the outer contact radius.

At design time the solver sizes each spacer to the distance between contacts.
For a rear vertex followed by a front vertex at gap g, the spacer length is
g plus the next front contact sag minus the current rear contact sag. The
example needs an 8.276389 mm spacer for an 8 mm vertex gap. Its sensor is
5 mm behind the mounting flange. The solver locates the flange from the
prescribed image plane and the retainer stop from the prescribed axial clearance.
Each nominal optimization candidate resizes these dimensions. The solved file
retains the barrel, thermal cases and tolerances.

At manufacturing time the dimensions are fixed except for their own errors.
The solver seats each perturbed lens in turn and reconstructs its optical gaps.
Changing glass thickness can shift the rest of the stack relative to the sensor.
Each metal dimension and each glass profile expand independently. The retainer
extends back toward the stack from its barrel stop. Axial clearance is the free
space between its front and the final lens contact. The detector flange follows
the barrel, and its distance to the sensor follows the detector material.

| Tolerancing input | Interpretation with a barrel |
| --- | --- |
| `of: barrel, vary: bore_diameter` | Diametral bore error in mm before thermal expansion |
| `gap_after` on a nonfinal lens | Spacer length error in mm |
| `gap_after` on the last lens | Shoulder-to-flange distance error in mm |
| `r1`, `r2`, `thickness`, wedge | Recompute seat contacts and optical geometry |
| `adjust_gap_mm` on the last lens | Move the detector flange by the achieved travel in operating mm |

### Reading the result

The `barrel` report gives vertex and seat coordinates, clear apertures, spacer
lengths, radial clearances per side, retainer clearance, flange position,
image position and actual vertex gaps in mm. Temperature cases also list the
model, source and scale for each component. Sensitivity, replay and detailed
Monte Carlo include factory geometry and `barrel_cases` for each draw. With
compensation, inspect the same fields under `alignment` for the actual setting.
An `assembly_error` identifies invalid geometry. Interference, lost contact
area or an impossible spacer invalidates the draw even if the rays would focus.

For the example at 253.15 K, the inter-lens gap closes by 2.60 µm and the
image gap closes by 41.45 µm relative to 293.15 K. Lens radial clearance
falls from 20.00 to 16.29 µm per side. The change in image gap is mechanical
motion. Evaluate the ray metrics separately to judge focus.

### Model limits

The model assumes a straight cylindrical bore, coaxial singlets and a stack
held against the first shoulder. Positive retainer clearance measures available
space. It does not establish retention or preload. A retainer is modeled as an
annulus against a stop. The model omits threads, bevels, contact stress,
decenter, tilt, gravity, thermal gradients and deformation. Check retention and
material choices separately. A real stack with free play may move.

For ray clipping, both faces of each lens use the smaller of the adjacent
openings. This approximation can differ from a finite-length mechanical bore,
especially off axis. Bench export carries these optical apertures only. No
solid CAD assembly is generated. General surface tables, surface configurations
and surface-only focus or aiming conversions cannot preserve the barrel.
Use a sequential `gap_after` design variable for nominal focus or the final
gap compensator for factory refocus. Nominal optimization does not optimize
yield across temperatures.


## Co-design across temperatures

The [co-design example](../../examples/thermal/codesign.yaml) searches the optical
prescription and installed barrel together. Run from the project root and choose
a fresh output path for each solve.

```sh
uv run optomech sequential examples/thermal/codesign.yaml --optimize solved.yaml
uv run optomech thermal solved.yaml
uv run optomech tolerance solved.yaml --monte-carlo 1024 --seed 73 --compensate --report solved.html
```

Add `thermal` inside `optimize` to opt in. The top-level `thermal` block still
defines the reference temperature, cases and custom material models. The
ordinary sequential optimizer remains available when `optimize.thermal` is absent.

```yaml
optimize:
  max_iterations: 64
  variables:
    - {of: front, vary: r1, bounds: [46, 54]}
    - {of: rear, vary: gap_after, bounds: [40, 48]}
  thermal:
    min_radial_clearance_mm: 0.02
    min_axial_clearance_mm: 0.1
    variables:
      - {of: barrel, vary: bore_mm, bounds: [12.02, 12.08]}
      - {of: barrel, vary: material, choices: [aluminum_6061_t6, stainless_304, titanium_grade_5]}
      - {of: spacer, after: front, vary: length_mm, bounds: [8.1, 8.45]}
      - {of: spacer, after: front, vary: material, choices: [titanium_grade_5, aluminum_6061_t6]}
```

The outer variable list holds the usual optical variables. The inner list
holds the mechanical choices. Either list can be empty. Include both lists
and at least one variable overall. Dimensions use mm. Bounds must include
the initial value. Each material list must include the installed material
and at least one distinct alternative. All choices must have valid expansion
models over the entire requested temperature range.

| `of` | Bounded dimensions | Discrete variable |
| --- | --- | --- |
| `barrel` | `bore_mm`, `shoulder_id_mm` | `material` |
| `spacer` with `after: <lens name>` | `id_mm`, `od_mm`, `length_mm` | `material` |
| `retainer` | `id_mm`, `od_mm`, `thickness_mm`, `clearance_mm` | `material` |
| `detector` | `flange_to_sensor_mm`, `flange_mm` | `material` |

A physical spacer length sets the following vertex gap through the two
contact sags. The shoulder-to-flange distance sets the final image gap
through the stack and the detector offset. Omit the corresponding optical
`gap_after` variable when using either dimension. The solved prescription
stores the resulting vertex gaps. Reloading it recovers the physical dimensions.

### Merit and acceptance

Each candidate is one geometry assembled at the reference temperature.
The solver minimizes the **largest geometric RMS spot radius in mm** over
all operating temperatures, wavelengths and fields, without refocusing
between cases. It checks the installation and every case for interference,
full pupil coverage and both requested clearance floors. Radial clearance
is per side across the lenses, spacers and retainer. Axial clearance is
between the stack and the retainer. Both minima default to zero.

The solver takes fields from `tolerancing.fields_deg`. Explicit trace fields
supplement them. With neither, it evaluates on axis. The sequential ray
count controls sampling during design. Use at least two rays per wavelength
and verify the result with finer sampling. The separate thermal and tolerance
commands use the saved study's fields and `rays_per_wavelength`.

The solver enumerates up to 256 material combinations. Each gets its own
bounded coordinate search from the original design, with joint midpoint
trials when the starting geometry cannot be traced. An iteration polls both
directions for each variable. An unsuccessful iteration halves the step,
initially half the variable range. `converged` describes the selected local
search reaching a fractional step of 1e-6 or a material-only search. A budget
limit can leave a feasible solution unconverged. Failure to find a feasible
candidate does not prove that no feasible geometry exists. Ordinary nominal
objectives, focal constraints, draft rays, callbacks and solver variants
are unavailable in this mode.

Read `optimization.merit`, `limiting_case`, `field_deg`, `wavelength_nm`,
`variables`, `materials`, `combinations` and the two clearance minima.
The main sequential trace still describes the reference prescription.
`initial_merit` can be reported for a fully illuminated input even when
a clearance floor fails. By default tolerancing requirements and manufacturing errors
are retained for separate yield evaluation. A feasible optimization result
alone does not establish that those requirements pass.

### Example comparison

The example starts with a tight cold bore and deliberate defocus. At 200
rays per wavelength and field, the worst RMS radius falls from 17.90 µm
to 11.16 µm when the original materials are held fixed and to 10.61 µm
with material choices enabled. To reproduce the fixed-material comparison,
remove only the two `vary: material` rows. The selected Grade 5 titanium
barrel and aluminum 6061-T6 spacer have 34.38 µm minimum radial clearance
and 149.11 µm minimum axial clearance across the factory and all three cases.
These are illustrative geometric results for the stated model and tolerances.


## Manufacturing yield and cost in the design objective

Use the [manufacturing example](../../examples/thermal/manufacturing.yaml) to
choose lens geometry, barrel materials, spacer length and a process grade
in the same search. The extra Monte Carlo work runs only when the thermal
design plan has a `manufacturing` block. Ordinary sequential and bench
optimization follow their existing solvers.

```sh
uv run optomech sequential examples/thermal/manufacturing.yaml --optimize production.yaml
uv run optomech thermal production.yaml
uv run optomech tolerance production.yaml --monte-carlo 1024 --seed 74 --compensate --report validation.html
```

The following fragment belongs inside `optimize.thermal`. Keep the ordinary
`optimize.variables` list for optical design variables and the top-level
`thermal`, `barrel` and `tolerancing` blocks for the installed assembly.
The example uses illustrative cost units. Replace the prices and process
capabilities with traceable manufacturing data before making a sourcing decision.

```yaml
min_radial_clearance_mm: 0.02
min_axial_clearance_mm: 0.10
manufacturing:
  samples: 64
  validation_samples: 1024
  seed: 73
  compensate: true
  weights: {yield: 5, thermal: 1, margins: 1, cost: 1}
  rms_scale_mm: 0.015
  radial_target_mm: 0.03
  axial_target_mm: 0.15
  fixed_cost: 60
  cost_scale: 100
  cost_unit: example_units
  processes:
    - error: front.gap_after
      grades:
        - {scale: 0.025, cost: 9}
        - {scale: 0.05, cost: 4}
variables:
  - {of: barrel, vary: bore_mm, bounds: [12.02, 12.08]}
  - of: barrel
    vary: material
    choices: [aluminum_6061_t6, titanium_grade_5]
    costs: {aluminum_6061_t6: 10, titanium_grade_5: 22}
```

### How candidates are ranked

Nominal pupil coverage and clearance floors remain hard constraints at
installation and in every operating case. Among feasible designs the solver
minimizes the weighted mean of four dimensionless losses. Each weight must be
nonnegative and at least one must be positive. Equal scores favor lower worst
RMS. The targets describe preferred margins above the hard floors.

| Loss | Calculation |
| --- | --- |
| `yield` | One minus the fraction of sampled assemblies passing every required field, wavelength and temperature |
| `thermal` | Worst nominal RMS radius divided by `rms_scale_mm` |
| `margins` | Mean fractional shortfall below the radial and axial targets, with zero penalty above each target |
| `cost` | Cost per attempted assembly divided by `cost_scale` |

A clearance shortfall is `max(0, 1 - minimum / target)`. The radial minimum
covers the lenses, spacers and retainer per side. The axial minimum is the
remaining clearance at the retainer. The targets use nominal geometry.
For each manufactured draw the ordinary interference and optical checks
determine acceptance. An assembly that cannot be installed fails the draw.

Supply each selectable material's **part cost** once for each component.
Include all constant items in `fixed_cost`. The solver adds one price per
selected material and one per selected process grade. Use a common cost unit.
The model does not infer prices from geometry or include unlisted scrap,
assembly labor or rework charges. Yield already has a separate loss term.

The optional `processes` list uses the same discrete grade rules as tolerance
allocation. Reference an error by its name, which defaults to `of.vary`.
A grade replaces its sigma or half-width in the error's original units and
keeps its bias, distribution and correlations. List strictly increasing
scales with positive, nonincreasing prices and include the starting scale.
The selected widths are written to the solved prescription. The combined
number of material and process combinations cannot exceed 256.

### Search, validation and replay

Each candidate uses the same draw IDs and search seed. A single physical
assembly is evaluated at all operating temperatures. With `compensate: true`
the selected compensator policy, travel, resolution and setting repeatability
apply exactly as in `tolerance --compensate`. Otherwise the score uses as-built
yield. Search and validation use `tolerancing.rays_per_wavelength`, while
`sequential --rays` sets the nominal RMS sampling. Additional explicit trace
fields are included in the exported study. Both counts must be at least two.

With fixed sampling the solver evaluates it once with `seed + 1`
and `validation_samples` fresh draws. Validation never changes the ranking.
Use the saved prescription with this seed, count and compensation setting
to reproduce the validation result. The model accepts a search seed from
0 through 4294967295 and 1 through 100000 samples per population.

Read `optimization.merit` as a dimensionless score. Inspect `losses`, `cost`,
`worst_rms_radius_mm`, `process_scales`, the two clearance minima and
`combinations` for the tradeoffs. The `search` and `validation` sections
by default include pass and invalid counts, sample size, seed, yield and a 95% Wilson
interval. Use validation to assess the chosen design. With small search
samples, optimizing the empirical pass count can overstate production yield.
The local solver can return a feasible incumbent before convergence.

### Adaptive manufacturing sampling

The [adaptive example](../../examples/thermal/adaptive.yaml) adds one setting
to `optimize.thermal.manufacturing`. Leave out `adaptive` for fixed sampling.

```yaml
samples: 64
validation_samples: 4096
adaptive: {batch: 16, validation_half_width: 0.015}
```

During search the solver first tries a perfect yield for a challenger.
After each batch it assumes every remaining assembly passes. Once even
this optimistic score loses to the feasible incumbent, including the RMS
tie-break, sampling stops. Each surviving design uses all `samples` draws.
This preserves fixed-budget rankings and the original common draw IDs.
It does not remove selection bias or refine the search beyond `samples`.
Increase that budget to resolve smaller differences in empirical yield.
Inspect `optimization.adaptive` for actual `search_draws`, the corresponding
fixed `search_budget` and the number of challengers `pruned`. Similar designs
can need every draw, with some extra batch overhead.

Independent validation starts at `batch` and doubles the cumulative count
until half the interval width is at most `validation_half_width` (0.015 means
1.5 percentage points) or it reaches `validation_samples`. Both populations
clip the final batch to their respective budgets. Choose an integer batch
from one through the smaller budget and a half-width strictly between zero
and 0.5. Replay with the **actual** `validation.samples` and `validation.seed`.
If `precision_reached` is false, the available draws were insufficient.

Adaptive validation reports `confidence_sequence_95` in place of a fixed
Wilson interval. For k passes in n independent assemblies, retain yields q
whose binomial probability of exactly k passes is at least 0.05/(n+1).
The uniform mixture over possible yields assigns probability 1/(n+1) to
each count. Its likelihood ratio against the true yield starts at one and
has conditional mean equal to its previous value (at most that value at
the boundaries). Stopping at the first ratio above 20 or at the cap thus
gives probability at most 1/20 of ever excluding the true yield. This
accounts for repeated checks within one validation run. It excludes model
uncertainty and does not cover choosing among designs using validation data.
The observed fraction can be biased by stopping. Use the interval endpoints
when judging a yield target.


## A folded beam at 77 K

In the [housing example](../../examples/thermal/housing.yaml), the beam travels along X,
reflects at a plane mirror and travels along Y to a camera. A 50 mm aluminum arm
positions the mirror. A 50 mm Invar arm and 100 mm stainless spacer position the camera.
The mirror and detector surfaces retain their shapes. The temperature label refers to
the hardware. There is no liquid nitrogen in the optical path.

```yaml
thermal:
  reference_k: 293.15
  cases:
    - {name: room, temperature_k: 293.15}
    - {name: nitrogen, temperature_k: 77}
  supports:
    - {of: fold, material: aluminum_6061_t6, vector_mm: [50, 0, 0]}
    - {of: camera, material: invar_36, vector_mm: [50, 0, 0]}
    - {of: camera, material: stainless_304, vector_mm: [0, 100, 0]}
```

Each support is a directed length from a fixed datum or the preceding joint, expressed
in world coordinates at the reference temperature. The solver adds
`(scale - 1) * vector_mm` for each segment to the named element and its associated
hardware blockers. Vectors describe the expanding portions of a load path. They need
not sum to the world position. Unlisted supports, the table and sources stay fixed.
Include shared segments once for each element they support.

At 77 K the mirror moves −194.52 µm along X and the camera moves −20.01 µm along X.
The 174.51 µm difference exceeds the 100 µm pointing allowance. The steel spacer
contracts by 280.19 µm along Y, which does not affect the nominal on-axis pointing.
### Comparing support materials on the same assemblies

Changing the camera's X arm from Invar to 6061-T6 cancels the nominal X drift.
The comparison below holds the steel spacer, 0.05° mirror tilt half-width,
100 µm centroid limit and 10,000 manufacturing draws fixed (seed 73).

| X arms | Pass at 293.15 K | Pass at 77 K | Pass at both |
|---|---:|---:|---:|
| 6061-T6 and Invar | 56.98% | 29.39% | 7.09% |
| Both 6061-T6 | 56.98% | 57.01% | 56.98% |

The mixed pair shifts the cold acceptance interval toward negative mirror tilt.
Only a small part overlaps the room-temperature interval. Matching the X arms
restores that overlap. The remaining failures come from mirror tilt in this
idealized geometry. These simulated fractions do not predict hardware yield
without measured assembly tolerances.

```python
from pathlib import Path
from optomech import ToleranceStudy

scene = Path("examples/thermal/housing.yaml").read_text()
for arm in ("invar_36", "aluminum_6061_t6"):
    study = ToleranceStudy(scene.replace("invar_36", arm))
    result = study.monte_carlo(10_000, seed=73)
    print(arm, [c["yield"] for c in result["thermal_cases"]], result["yield"])
```

## Expansion from the installed hardware

Run `uv run optomech thermal examples/thermal/assembly.yaml` for two independent
post stacks or `uv run optomech thermal examples/thermal/spacer.yaml` for a
camera located from the lens. Both work with `tolerance` and the same case list.
Use the following block inside `thermal` in place of manual `supports`.

```yaml
  assembly:
    datum_mm: [0, 0, 0]
    materials:
      MB4560/M: aluminum_6061_t6
      BA1S/M: aluminum_6061_t6
      PH30/M: aluminum_6061_t6
      TR30/M: stainless_304
      LMR05/M: aluminum_6061_t6
      CS165MU/M: aluminum_6061_t6
```

These are illustrative material assignments. Verify each construction and
temperature range before using a result. Each part number maps to one expansion
model across the scene. Use `fixed` for a deliberate zero expansion assumption.
Missing and unused assignments are errors. Glass still uses the optical models
below. The table datum defaults to the world origin and must lie on the table top.
Sources stay fixed in world coordinates.

The tracer follows the bolt selected by mechanical placement, including any
lateral offset through the base, to the holder top. It assumes the post is
clamped there. Only the exposed length contributes to the height above the
holder. The next segment runs from the tapped mounting position to the seat.
A flush thread insert adds no length. For a camera this includes the signed
offset to the sensor and its axis height. A mirror is located by its back face
with constant substrate thickness.

For a singlet, placement supplies the shoulder contact annulus. Each draw
recomputes the contact from the perturbed surface and thickness with the
mount aperture and glass radius scaled independently. The optic midpoint
follows that contact. The rear contact includes wedge when checking the
mount thickness limit. Automatic paths also scale the dimensions and bores
of the associated hardware blockers. Detector active area stays fixed.

### Connecting a spacer

Remove the downstream element's mount and add this list under `assembly`.

```yaml
    spacers:
      - {from: lens, to: camera, material: titanium_grade_5}
```

The placement graph has no spacer connectivity. Declare each link once.
The solver infers the signed axial length from the upstream rear vertex
to the next lens front vertex, the axial station of the camera tap or an
inline detector plane. It adds the camera's tap-to-sensor distance with
the camera material. These are ideal axial constraints. No spacer solid,
aperture or annular end contact is inferred. Only forward coaxial chains
with one mounted root are accepted. Lens thickness changes propagate to
downstream seats. The profile check includes
relative axial placement errors and wedge. It does not resolve collisions
introduced by decenter or tilt.

In these examples, cooling from 293.15 K to 253.15 K reduces the lens
midpoint to sensor distance by about 46.17 µm on separate posts and
18.04 µm on the titanium link. This is mechanical travel. Use the optical
measurements to assess focus. Each case's `models` lists the segment
vectors, materials, sources and displacements. `assembly_paths` gives
the nominal total XYZ translation in mm, including the contact correction.
The reported shoulder `contact_mm` is relative to the reference midpoint.

Placement errors describe local deviations about a moving seat. A root
height compensator carries its spacer chain. Other compensators, tilted
mounts, unverified shoulders, cages, fibre assemblies and launch plates
require a different support model. Check radial fits, bevels, preload,
retention and collisions separately. The model assumes unconstrained
isotropic strain within each part and a single mounting path per optic.


## Axial dimensions

The [air-spaced pair](../../examples/thermal/pair.yaml) uses two N-BK7 singlets.
For a prescription without a barrel, declare one gap per lens, including the final image distance.

```yaml
  gaps:
    front: {material: aluminum_6061_t6, datum: front_vertex}
    rear: {material: invar_36, datum: rear_vertex}
```

For as-built thickness `t`, clear gap `g`, glass scale `s` and structure scale `h`,

- `rear_vertex` (default) gives a new gap of `h*g`. The spacer starts at the back face.
- `front_vertex` gives `h*(t+g) - s*t`. The housing locates the next front seat or
  image plane from the current front seat. The glass consumes part of that distance.

The reported `delta_mm` is the change in the constrained length before manufacturing
errors. It describes the pitch for a front seat. Use `material: fixed` for a deliberately
invariant length. The entrance pupil is fixed. Radii, thickness and diameter expand
together. Conic constants stay fixed and each aspheric coefficient of degree p scales
by s raised to 1−p. Without assembly paths, bench singlets expand about their midpoint.

For `sequential-surfaces`, use S0, S1, … as targets. A glass row controls its outgoing
index, thickness, aperture and radius. Its air exit face inherits the glass scale
unless assigned a separate surface model in `optics`. At a cemented interface
the outgoing glass sets the common curvature. This is a free-expansion approximation.
Specify `gaps` only for finite non-glass distances, using the default datum.
Other distances and unassigned free surfaces stay fixed.

## Material models and provenance

Each case has a `models` list with target, role, material, source, valid range,
expansion law and scale. Optical entries include the index law and resolved nominal
indices by wavelength. Use the JSON for numerical review. HTML and CSV summarize
the material choices and case results.

| Material ID | Source and model | Supported temperature | Change per 100 mm from 293.15 K to 77 K |
|---|---|---|---|
| `aluminum_6061_t6` | [NIST 6061-T6](https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm), integrated strain, 4% fit error | 4–300 K | −389.03 µm |
| `stainless_304` | [NIST 304](https://trc.nist.gov/cryogenics/materials/304Stainless/304Stainless_rev.htm), integrated strain, 5% fit error | 4–300 K | −280.19 µm |
| `invar_36` | [NIST Fe-36Ni](https://trc.nist.gov/cryogenics/materials/Invar%28Fe-36Ni%29/Invar_rev.htm), integrated strain, 5% fit error | 4–300 K | −40.02 µm |
| `titanium_grade_2` | [NBS Monograph 29, Table 2.1](https://nvlpubs.nist.gov/nistpubs/Legacy/MONO/nbsmonograph29.pdf#page=12), **ungraded pure titanium proxy** | 4–300 K | ≈ −143 µm |
| `titanium_grade_5` | [NIST Ti-6Al-4V, UNS R56400](https://trc.nist.gov/cryogenics/materials/Ti6Al4V/Ti6Al4V_rev.htm), integrated strain, 1.5% fit error | 4–300 K | −162.44 µm |
| `inconel_718` | [NIST Inconel 718](https://trc.nist.gov/cryogenics/materials/Iconel%20718/Inconel718_rev.htm), integrated strain, 1.1% fit error | 4–300 K | −223.75 µm |
| `beryllium_copper` | [NIST beryllium copper](https://trc.nist.gov/cryogenics/materials/Beryllium%20Copper/BerylliumCopper_rev.htm), unspecified grade, 1.5% fit error | 4–300 K | −296.25 µm |
| `stainless_316` | [NIST 316](https://trc.nist.gov/cryogenics/materials/316Stainless/316Stainless_rev.htm), integrated strain, 5% fit error | 4–300 K | −280.19 µm |
| `aluminum_5083` | [NIST 5083](https://trc.nist.gov/cryogenics/materials/5083%20Aluminum/5083Aluminum_rev.htm), integrated strain, 4% fit error | 4–300 K | −389.03 µm |
| `N-BK7` | [SCHOTT glass data](https://shop.schott.com/medias/schott-datasheet-n-bk7-eng.pdf?context=bWFzdGVyfHJvb3R8NjkxODAwfGFwcGxpY2F0aW9uL3BkZnxoZTUvaDM4Lzg4MTAzMTYxMDM3MTAucGRmfGJjNmI4ZjFmY2Q1NjMxMTE0MjkzMTUwOGRmMTUzOTg2NWJjZTgzMjA0OTc2NTNiMThjN2RhMjI4NGZmMWM4MWU), mean CTE 7.1 ppm/K and [TIE-19](https://media.schott.com/api/public/content/63b62a0d73a640efa8c6fde92f2ad5c2), dry normal air | 243.15–343.15 K, reference 293.15 K, 365–2000 nm | Outside model |
| `fixed` | Explicit invariant assumption | No material data | 0 by assumption |

NIST gives strain relative to 293 K. The length ratio is
`(1 + strain(T)) / (1 + strain(reference))`, including the low-temperature plateaus.
The quoted fit errors are relative to the underlying data. They do not define a
probability distribution for a particular batch. Verify the alloy and heat treatment.
For N-BK7 the solver converts relative catalog index to absolute, applies the SCHOTT
temperature polynomial, then divides by the dry-air index at the new temperature.
The wavelength range is a conservative implementation limit.

Unknown glasses and out-of-range temperatures fail validation. A custom model can
override a material by name or be assigned to one lens via `optics`. For example,
the following **synthetic** linear model applies to the front singlet only.

```yaml
  optics: {front: measured_sample}
  materials:
    measured_sample:
      source: Synthetic regression example
      range_k: [250, 310]
      cte_ppm_per_k: 8
      dn_dt_per_k: 0.000003
```

Custom optical coefficients are relative to the surrounding medium, independent
of wavelength, and add to the existing dispersion. Mechanical materials only need
the expansion coefficient, range and source. Custom definitions take precedence
over the built-ins. A range declaration is the author's responsibility.

The built-in SCHOTT N-BK7 model requires an N-BK7 prescription. It cannot be
substituted for another glass or a numeric index. For a measured thermal response,
give the custom model its own name. Optical reports retain both the original
`dispersion` and the selected thermal `material`, including for `fixed` overrides.

### Choosing a titanium model

Use `material: titanium_grade_5` or `material: titanium_grade_2` on a support or gap.
For Grade 2, the built-in model uses ungraded titanium data. The model linearly
interpolates tabulated contraction from 293 K, then divides the resulting lengths
at the operating and reference temperatures. This gives about 143 µm of contraction
per 100 mm at 77 K, consistent with [NASA's pure titanium example](https://ntrs.nasa.gov/api/citations/20150000199/downloads/20150000199.pdf#page=37).
JSON marks this estimate with `proxy: true`. HTML and CSV identify the proxy
in the expansion law. Stock form and grain orientation can affect the result.
For tight fits, verify against the actual stock and orientation. A measured
mean CTE can override the ID in `thermal.materials` for its measured interval.

NIST uses the same expansion coefficients for 316 and 304 stainless, and for
5083 and 6061-T6 aluminum. Those pairs therefore predict identical changes in
length. Their other mechanical properties can differ.


## Assembly acceptance

Declare 1–128 named cases. Include the reference case explicitly to require
optical performance there. The solver checks whether the assembly fits at the
reference temperature even if the case list omits it. A negative as-built gap
cannot be rescued by cooling. Such assemblies remain in the yield denominator,
fail every case and count toward `factory_invalid_geometry`. The broader
`invalid_geometry` count includes assemblies with an invalid unadjusted
operating case, some of which a shared setting can recover.

The standalone sweep uses declared requirements when present. Without
a tolerancing block it returns throughput, geometric RMS radius and centroid
displacement. Displacement uses the nominal reference-temperature centroid.
If the reference detector is dark, an unconstrained sweep reports null displacement
at every temperature and preserves throughput, coverage and available RMS readings.
An explicit displacement requirement still needs a lit reference.

Each trial draws one set of manufacturing errors, applies it before expansion and
evaluates every declared case. The top-level yield counts assemblies that pass
every requirement across every case. Per-case yields share that same population.
Wilson intervals cover sampling uncertainty. They exclude material model error.
A finite case list makes no guarantee about intermediate temperatures.

With `--compensate`, `thermal.compensation` defaults to `reference_only`. The solver
adjusts at the reference temperature and reuses the achieved setting, including
repeatability error, across all cases. Search status then describes the factory
adjustment. Use `shared` to find a single setting against the combined requirements.
The command is treated as an additive displacement in operating millimetres.
The solver checks clearance at the commanded and achieved settings, including
the wedge rim and the factory image gap. A shared command can move the detector
before cooling to avoid an operating collision. Without `--compensate` there is
no adjustment.

`lost_after_setting` counts passing commands that fail after applying repeatability
error on the original alignment targets. For `reference_only` those are the factory
targets. Temperature drift alone does not increment this count. For `shared` the
targets span all operating cases.

The model covers scalar geometric benches with circular singlets, mirrors and
detectors, and sequential prescriptions. Manual supports translate rigid blockers.
It does not solve thermal gradients, contact forces, stress, mount distortion, changes in
actuator travel or CAD clearances. Recheck fits separately. Active per-temperature
refocus, thermal robust search, cost allocation, ghosts, polarization and wave optics
are outside this implementation.
