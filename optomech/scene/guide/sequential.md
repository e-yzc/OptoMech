## Sequential prescriptions

Use `sequential` to compare wavelengths at a fixed image plane. The rays pass through
the lens faces in prescription order. The trace includes Fresnel transmission at each face.

```sh
uv run optomech sequential examples/sequential/singlet.yaml
uv run optomech irradiance examples/sequential/singlet.yaml image --sequential --size-mm 0.5 0.5 --bins 64 64
```

In the singlet example, all 200 rays at 486.1 nm reach the image plane. Look under
`by_source.source_1` for the geometric RMS radius of about 0.031 mm. Check `clipped`,
`missed` and `tir` before comparing spots. Total internal reflection ends an ordered path.
Use a bench trace for reflected branches and hardware obstructions.

Set `--rays` per wavelength and `--batch-size` to limit the number of pupil samples
in flight. The engine balances the last batch across workers within this limit.
To reuse a prescription in Python, prepare it once.

```python
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

lens = PreparedPrescription(load_prescription("examples/sequential/singlet.yaml"), rays=10000)
report = lens.trace(batch_size=2048)
image = lens.irradiance(bins=(64, 64), size_mm=(0.5, 0.5))
```

Use `trace(detailed=True)` to retain individual rays. This takes memory proportional
to the ray count. The geometric image excludes diffraction.

For a custom search based on ray positions, use `--geometry-only` or
`trace(geometry_only=True)`. Geometric summaries weight all surviving rays
equally. They retain clipping, misses and total internal reflection. Power
and mean optical path are null. Trace the chosen geometry again with the
default settings to check the Fresnel-weighted spot. Geometry-only mode
requires a fixed trace without imaging, detailed rays or built-in optimization.

For a detector image, workers find each ray's pixel and calculate statistics
in groups of 64 rays. The engine adds pixel power in launch order and merges
the groups in a fixed order. Changing the batch size or worker count preserves
the order of floating-point additions. At the default batch size of 65,536,
the pixel indices, powers and group statistics use about 1.1 MiB on a 64-bit
system. The detector grid is shared regardless of the worker count.

### Choose the focus and check the image

The default active-set solver enforces the bounds while solving each step.
It tests a weakly damped first step and can refine later proposals with
additional ray traces. To compare against a solver that clips each proposed
step to the bounds, use `--strategy projected` with `--optimize`,
`pair.optimize(strategy="projected")` in Python or `strategy="projected"`
with `optimize=true` in MCP.

For a large generated pupil, try a smaller solve first with
`--rays 32768 --draft-rays 512 --optimize solved.yaml` or
`prepared.optimize(draft_rays=512)`. MCP accepts `draft_rays` with
`optimize=true`. Choose at least two rays and fewer than the final count.
The option requires a variable plan. It cannot resample explicit pupil
points or seed a separate focus-gap sweep.

The draft uses the same fields, pupil shape, bounds and loss limits.
A draft that reaches its iteration limit can still supply a seed. The solver
scores its proposed design and the original on the full pupil, then starts
from the proposal only if valid and strictly better. Inspect
`optimization.draft.used`, the two full-grid merits when available, and
`reason` on fallback. The final solve retains its full iteration budget.
Its initial merit describes the chosen start. History, callbacks and
optional pupil verification apply to this final solve.

The extra traces can cost more than they save on easy problems. A lower
starting merit can also lead to a different local minimum. Compare final
merits and check transmission and convergence on the requested pupil.

For spherical lens lists, the solver differentiates radii, thicknesses
and air gaps for zero-target RMS spots, effective focal length and back
focus. These objectives can be combined. Native forward-mode derivatives
follow a dependent radius through each wavelength and field. Spot derivatives
include refraction, Fresnel power and the weighted centroid. The solver falls
back to finite differences for aspheric lens lists, OPD, nonzero spot targets,
near-singular rays and pupils larger than the 131,072-ray launch cache.

For an experimental alternative, use `--strategy trust-region` or
`strategy="trust-region"` in Python and MCP. When numerical derivatives
are needed, eligible solves start with one-sided differences and switch
to central differences as the steps shrink or the model loses accuracy.
Focal constraints and physical tolerances disable one-sided differences.
The solver checks weakly determined directions and tests recovery steps
against the traced objective.

Check `optimization.stop` with this strategy. A `local` stop is provisional
and leaves `converged` false. A wider trial found no useful improvement,
but moving several variables together might still lower the merit.
A `stalled` result also leaves convergence unconfirmed. Compare the result
with the default solver from the same starting prescription and verify
the final design at higher sampling.

All strategies can reuse the rays reaching unchanged upstream surfaces
while calculating derivatives. The cache is private to one field, wavelength
and derivative evaluation. It stores up to 16 MiB of ray states. Larger
traces can use fewer checkpoints or retrace from the entrance pupil.

The pair example lets the first radius and the air gap to the sensor vary.
To see how well the three colours share a focus, solve for the smallest RMS
spots, then compare the modulation transfer at the sensor and 0.05 mm either side.

```sh
uv run optomech sequential examples/sequential/pair.yaml --optimize solved.yaml --imaging --samples 256 --defocus-mm -0.05 0 0.05 --png pair.png
```

Check `optimization.converged`, the final variables and each objective. The command
writes the chosen prescription even if the iteration limit stops the search.
The standalone native CLI supports bounded prescription optimization and
on-axis and off-axis diffraction including spectral weights and through-focus scans.
It uses a guarded Cholesky solve for damped normal equations. The complete
package delegates rank-sensitive cases and PNG plots to
its bundled runtime. The Python API uses NumPy's least-squares factorization.
Floating-point differences can change individual trial positions.
In Python, prepare the pair with its bounded variables. The optimizer leaves
the input unchanged. To inspect the complex field and optical path difference
across the exit pupil, select a wavelength from the prescription.

```python
pair = PreparedPrescription(load_prescription("examples/sequential/pair.yaml"))
solved, report = pair.optimize()
chosen = PreparedPrescription(solved)
pupil = chosen.exit_pupil(587.6)
image = chosen.imaging(samples=256, defocus_mm=[-0.05, 0, 0.05])
```

With MCP, set `optimize=true` and `imaging=true` in `sequential_design`
and read `prescription_yaml` and `imaging`.

Each entry in `optimize.variables` names a lens with `of`, a parameter with `vary`
and two finite `bounds`. Use mm for `r1`, `r2`, `thickness` and `gap_after`.
For `conic1`, `conic2` and even asphere coefficients, see the shape parameters
below. Keep each radius on one side of zero. The solver rejects intersecting lenses. By default
it targets zero geometric RMS spot radius at every wavelength. To specify
`optimize.objectives`, give each entry a `measure`, a `target` in mm and a positive
`weight`. Add `wavelength_nm` to select one colour. Choose `rms_radius_mm`,
`opd_rms_mm`, `focal_position_mm` (paraxial back focal distance from the last
vertex) or `effective_focal_length_mm`.

### Sequential optimizer memory

On 64-bit desktops, the solver chooses two per-solve budgets when a problem
is created. Set these environment variables to override the defaults in MiB.

| Variable | Default | Accepted range |
|---|---|---|
| `OPTOMECH_WORKSPACE_MIB` | 1/32 of physical memory, from 8 to 512 MiB | 8–8192 |
| `OPTOMECH_JACOBIAN_MIB` | 1/8 of physical memory, from 1 to 2048 MiB | 1–8192 |

For example, on a 32 GiB machine the defaults are 512 MiB and 2 GiB.
The solver allocates only the arrays needed by the problem. The workspace
budget covers analytical spot scratch across simultaneous spectra. The
solver can reduce concurrency and replay the same rays for smaller groups
of variable columns, retaining analytical derivatives. Surface tables also
limit the size of their tangent windows and retain a separate native
per-call limit.

The second budget bounds one dense residual and Jacobian, including space
for a possible numerical fallback. A lens list with R residual rows and V
variables needs 8 × R × (V + 1) bytes. Each zero-target spot contributes
two rows per ray. For example, 100 variables, three fields, three wavelengths
and 32,768 rays need 454.5 MiB for the dense model.

For spherical lens lists with 24–256 variables and a cached pupil (up to
131,072 rays), the active-set solver can split an oversized analytical model
into groups of fields and wavelengths. Each field and wavelength pair must
fit individually, and the complete residual must fit. The solver combines
the groups in the usual summation order and can retrace them during step
correction. Lowering the budget can therefore increase runtime. Numerical
differences, explicit Jacobian requests and the projected and trust-region
solvers still require the dense model to fit. Other arrays, cached rays,
solver copies and concurrent solves require additional memory.

Workers share strips of rays across fields and wavelengths. For at least
24 variables, when workspace permits, the analytical spot calculation
propagates sensitivities of detector coordinates and transmitted power
backwards through the lens train. Smaller models use forward derivatives.

WebAssembly and 32-bit builds keep fixed limits of 16 MiB and 32 million
double values. These are also the defaults if RAM detection fails.

### Hold the focal length and stop at a specified spot size

For the pair, suppose the effective focal length must be 50 mm at 587.6 nm.
Add the following entries inside its `optimize` block, alongside `variables`.

```yaml
  focal_constraint:
    measure: effective_focal_length_mm
    target: 50
    wavelength_nm: 587.6
    of: rear
    vary: r1
    bounds: [40, 65]
  objectives:
    - {measure: rms_radius_mm, tolerance_mm: 0.020}
```

The solver sets the front radius of the rear singlet at each trial, including
the initial evaluation and the perturbations used for derivatives. Choose one
dependent radius (`r1` or `r2`) and leave it out of `variables`. Its bounds must
stay on one side of zero. For a specified back focal distance, use
`focal_position_mm`. Check `optimization.feasible`, the solved `radius_mm` and
`error_mm` under `optimization.focal_constraint`. If the initial prescription
has no valid solution within bounds, the command returns an error. A focal
length in `objectives` alone allows a trade-off with the other objectives.

Here `target_met` means every colour has a geometric RMS radius of at most
20 µm. The search can stop at the initial evaluation, so `iterations` can be
zero and `converged` can be false. For two fields, `tolerance_mm: [0.015, 0.020]`
sets separate limits in the order you supplied the fields. Each limit is a
positive absolute deviation from the objective target, checked before weighting.
Supply tolerances on every objective or omit them all for the default numerical
search. Retrace the result with more rays to check sampling near a limit.

In Python, pass `FocalConstraint` to `Optimization(focal_constraint=...)` and
set `Objective("rms_radius_mm", tolerance_mm=0.020)`. These classes are in
`optomech.sequential.model`.

### Check the on-axis image

The scalar on-axis image uses the transmitted exit pupil and a reference sphere.
The focal transform assumes small angles. `--weights` sets relative incident powers
in wavelength order for imaging. The calculation adds intensities on a common
grid after accounting for clipping and Fresnel transmission. Integrating
`psf_per_mm2` over the pixels gives the transmitted power. Read the MTF against
`frequency_lp_mm`. Compare the Strehl ratio and encircled energy as you increase
`--samples` and check that the PSF fits in the grid. Increasing `--rays` changes
the geometric sampling only.

### Trace and optimize several field angles

```sh
uv run optomech sequential examples/sequential/pair.yaml --trace-field-deg 0 0 --trace-field-deg 2 0 --optimize solved.yaml
```

Repeat `--trace-field-deg X Y` for each field. The incident slopes along
detector x and y are the tangents of the two angles in degrees. Each
field uses the same entrance disk centred at the first vertex and the
same rays per wavelength. The optimizer divides each objective's weight
equally among the requested fields. Each spot uses its own centroid.
OPD targets reference the chief image point of each colour and field.
Optimization requires an unvignetted pupil at every sampled field.

In Python, use `pair.trace_fields([(0, 0), (2, 0)])` and
`pair.optimize(fields_deg=[(0, 0), (2, 0)])`. For MCP, pass
`fields_deg=[[0, 0], [2, 0]]`. The report gives the fields in request order.
Saved singlet and surface solutions retain the evaluated `fields_deg` and
`field_weights`. A fresh geometric trace or optimization uses that grid.
Explicit runtime pairs replace the entire grid with equally weighted fields,
even when the angles match. To optimize with unequal weights, put both lists
in YAML and omit the runtime override. For example, use
`fields_deg: [[1, -3], [-2, 1]]` and `field_weights: [0.25, 2]`. Objective
weights are shared in proportion to these weights. All sampled fields
still need to pass the pupil checks. Imaging uses its own single field.
A legacy singlet file without a grid remains axial. Earlier readers may
reject the new keys. Bench export describes only the axial setup.

For each field, look under `by_source` for each colour's `aberrations`.

- `chief_height_mm` is the signed chief intercept along the field direction.
  `distortion_percent` compares it to effective focal length times incident
  slope. This sensor-plane estimate includes the effect of any defocus.
- `tangential_curvature_mm` and `sagittal_curvature_mm` give axial focal shifts
  from that colour's paraxial back focal plane. The solver traces two small
  symmetric ray fans around the chief at two spacings. Positive shifts move
  away from the lens.
- `lateral_color_mm` and `longitudinal_color_mm` give differences in chief height
  and paraxial back focal length relative to the middle wavelength in list
  order (index `len(wavelengths_nm) // 2`).

An undefined or unresolved value is null. Examples include distortion on
axis, focal lengths of an afocal system, or a blocked differential ray.

### Image a field point

For the singlet, a 2° field moves the chief ray about 1.72 mm from the
axis at 587.6 nm. To inspect the image around that point, run

```sh
uv run optomech sequential examples/sequential/singlet.yaml --field-deg 2 0 --samples 256
```

Use `field_deg=[2, 0]` with `imaging()` or `sequential_design`. The two
angles give the incident slopes by their tangents in detector x and y.
The imaging angle is independent of the geometric fields. The field image uses
a circular entrance pupil in the first vertex plane and a two-dimensional
ray mesh through the curved surfaces.

The PSF columns follow `tangential_axis` and the rows follow `sagittal_axis`.
The common origin `reference_image_mm` is the chief intercept of the middle
active wavelength in list order. Compare `chief_image_mm` across colours.
Read the tangential response in `mtf` and the perpendicular response in
`sagittal_mtf`. Each colour reports peak-to-valley and power-weighted RMS
optical path difference in waves relative to the common reference sphere.
The RMS removes piston and retains tilt. Off-axis Strehl uses the brightest
sample relative to the ideal peak. Check `pupil_power_error`, the fractional
power mismatch before normalizing the PSF, and double `--samples` to check convergence.
The model requires a clear chief ray, a single-valued pupil and small angles.

### Convert to a bench

Choose a new filename. Omit `--export-only` to also trace the prescription.

```sh
uv run optomech sequential examples/sequential/singlet.yaml --export-only --bench singlet_bench.yaml
uv run optomech trace singlet_bench.yaml
```

With MCP, `sequential_design` returns the ordered report and `bench_yaml` for `trace_scene`.
Set `export_only=true` to skip the ordered trace.

A `kind: sequential` file describes centred, air-spaced singlets. Each lens has
`name`, `r1`, `r2`, `thickness`, `diameter`, `material` and `gap_after`. The last gap runs
from the rear vertex to the image plane. Conversion respects `flip` and uses the specified
dimensions unless you also request `--optimize`.

For a conic or even asphere, set `conic1` and `asphere1` on the first face or
`conic2` and `asphere2` on the second. The coefficient list starts at A4 and
continues with A6, A8 and higher even powers of radial height in mm. To vary
A4, include its starting value in the lens, for example `asphere1: [0.0]`,
and use `vary: asphere1.A4` with bounds in mm⁻³. Conic constants are
dimensionless. Shape bounds may straddle zero. Check that the faces stay
separated across the clear aperture.

The first vertex is at the origin and the optical axis runs along +x. Each lens position
is the midpoint between its vertices. The converter creates one collimated source per entry
in `wavelengths_nm`, each with diameter `entrance_pupil_mm` and an equal share of the power.
Compare geometric spots at the fixed image plane under `detectors.image.by_source`.
The lenses have no mounts or catalog part numbers.

### Exchange a fixed optical system

Use the full CLI (Tools or CAD), or run from source. Output filenames must be new.

```sh
uv run optomech sequential-convert examples/sequential/singlet.yaml -o lens.zmx
uv run optomech sequential-convert lens.zmx -o lens.seq --strict
uv run optomech sequential-convert lens.seq -o lens.json
uv run optomech sequential-convert lens.json -o surfaces.yaml
uv run optomech sequential-convert surfaces.yaml -o native.yaml --native
uv run optomech sequential native.yaml
```

The extension selects the format. Zemax sequential text (.zmx), CODE V sequence
text (.seq), Optiland 0.7.1 Optic JSON (.json) and YAML work in either direction.
A .zar archive is input only and must contain a readable sequential text member.
Optiland uses Infinity for flat radii and infinite conjugates. Its Python API can
exchange dictionaries directly via `from_optiland(optic.to_dict())` and
`Optic.from_dict(to_optiland(system))`. Import the adapters from
`optomech.sequential.exchange`.

Optiland JSON accepts `EPD` or `imageFNO`. For a centered rotationally
symmetric system, `image_fno` in surface YAML fixes the image-space F-number.
The entrance pupil diameter is the magnitude of the image-space effective
focal length at the primary wavelength divided by that F-number. It is
recomputed on configuration and optimization changes. An afocal system
needs an explicit diameter. Surface YAML and JSON retain the definition.
ZMX, SEQ and singlet exports freeze the diameter and issue a warning.

Optiland can omit its aiming strategy when saving JSON. A field at least
30° from the axis triggers an import warning if no mode is recorded or
supplied. Confirm the original mode, especially for wide-angle objectives.
The JSON extension `optomech_aiming` preserves the mode and reference on
an OptoMech round trip. Optiland itself may ignore or drop that extension.

```sh
uv run optomech sequential-convert wide.json -o wide.yaml --aiming iterative --material SF1=SCHOTT-SF1
uv run optomech sequential objective.json --material CAF2=CaF2-Daimon-20
```

Python `from_optiland` and `convert`, and MCP `convert_sequential` and
`sequential_design`, accept `aiming="iterative"` and
`material_overrides={"CAF2": "CaF2-Daimon-20"}`. Overrides apply to all
occurrences of the input name. The importer checks catalog and reference
selectors and reports unresolved glasses together. Unqualified legacy F5,
LF5, SF1, SF4 and SF15 select SCHOTT with a warning. Select e.g.
`HIKARI-SF4` for the HIKARI record. Unqualified CaF2 uses Malitson with a
warning. Strict material matching rejects these ambiguous selections.
Inspect `dispersion` in conversion and surface trace reports for each model,
source, valid range and indices in wavelength order.

YAML output defaults to `kind: sequential-surfaces`. The first row is the
object and the last is the image. Each surface specifies the signed radius,
distance to the next vertex (`thickness`), medium after refraction (`material`,
null for air), optional circular semi-diameter, stop flag, conic constant and
even asphere coefficients from A4 upward. The optional `a2` term can pass
between Zemax, Optiland and surface YAML. Dimensions are mm. The primary
wavelength index starts at one. Wavelengths are nm and fields are x,y angles
in degrees. Both tables have relative weights. See
[the doublet example](../../../examples/sequential/doublet.yaml).

## Trace a surface table

Use the full CLI (`dist/cli-cad`) or run from source. The same command reads
surface YAML, ZMX, SEQ and Optiland JSON. Review JSON `import_warnings`
in the trace report. Review ZMX or SEQ conversion warnings with
`sequential-convert` before tracing. The native ordered
kernel traces each interface directly, including the glass-to-glass boundary
inside a cemented group. Use `--native` on conversion only when you need
air-spaced singlet YAML for bench conversion.

```sh
uv run optomech sequential examples/sequential/doublet.yaml --rays 1000
uv run optomech sequential examples/sequential/doublet.yaml --focus-gap-mm 10 200 --optimize focused.yaml
uv run optomech irradiance focused.yaml image --sequential --size-mm 16 16 --bins 128 128
```

Give one explicit stop and a pupil diameter. A first-face stop can supply the
diameter from its clear aperture. By default each wavelength uses the
paraxial entrance pupil imaged through the surfaces before the stop.
The first vertex is at z = 0. An object
distance of infinity launches a plane wave with its phase referenced to the
chief ray on the plane at `launch_z_mm`. A positive finite distance launches
from a point whose chief ray aims at the pupil centre. Fields specify independent
x and y slopes via the tangent of each angle. The object and image must be planes.

The report includes a `by_source` table per field. Wavelength weights divide
unit incident power. Field weights mix the fields for irradiance and focus.
Use repeated `--trace-field-deg X Y` for an equally weighted override.
In Python, call `PreparedPrescription(system).trace(detailed=True)` from
`optomech.sequential.design`. Each ray gives local x, y, three direction
cosines, power, optical path, physical row index and status (0 detected,
1 clipped, 2 missed, 3 total internal reflection, 4 aiming failed). Look up the row in
`surface_numbers` to recover the file surface number, counting the object as 0.

* Use signed gaps after a `mirror: true` surface. Reflection retains the
  incident medium. Power uses unpolarized Fresnel transmission or perfect
  reflection by default. `transmittance` or `reflectance` supplies a scalar
  power fraction for the selected path. A named coating needs a coefficient.
* A numeric material sets a constant index. Adding `abbe` specifies a d-line
  index and Abbe number for the Buchdahl dispersion approximation. A polynomial
  asphere needs a finite circular semi-diameter.
* Set `radius_y` for an Optiland 0.7.1 biconic. The x meridian uses `radius`
  and `conic`, and the y meridian uses `radius_y` and `conic_y`. The two conic
  sags add independently. Use an explicit entrance pupil diameter. A biconic
  ahead of the stop gives separate pupil positions in `entrance_pupil_z_xy_mm`
  and the x position in `entrance_pupil_z_mm`.
* An annulus transmits rays from `inner_radius` to `semi_diameter`, including
  both rims. A spider uses `spider_vanes` equally spaced opaque arms starting
  along local +x. Set their full `spider_width` and optional
  `spider_offset_mm: [x, y]`. A spider alone has no outer edge. To export a
  circular opening and a spider to Optiland, use two consecutive plane rows
  with zero separation in the same medium.
* `decenter_mm: [x, y]` and `tilt_deg: [rx, ry, rz]` transform
  a single face. Changes up to and including the stop require iterative aiming.
  A `coordinate_break: true` row changes the frame for
  subsequent surfaces. Rotations apply about x, then y, then z. CODE V
  and Optiland export can fold these rows into physical surface placements.

For a fixed set of alternatives pass `--configurations cases.yaml`. Each case
starts from the original prescription. For example, this changes only the
last gap of the doublet in the second case.

```yaml
nominal: {}
extended: {4: {thickness: 50}}
```

The bounded focus solver minimizes the field-weighted mean of squared spot
radii about each field's polychromatic centroid. It retraces at the selected
gap. Bounds must contain the starting gap and keep its sign. This requires
an axial system, an unrestricted sensor and all weighted rays reaching it.
MCP `sequential_design` accepts `configurations` or `optimize=true` with
`focus_gap_mm=[10, 200]`.

Surface YAML and Optiland JSON support biconics, annuli and spiders for
geometric tracing and irradiance. Singlet, ZMX and SEQ export, surface
optimization, tolerancing and diffraction do not support these rows.
The Python and CAD drivers retain tolerancing studies when saving
optimized prescriptions in the same schema. The standalone core CLI
rejects a combined study and optimization save before creating output.
Iterative focus of a singlet changes to a surface table, so it rejects a
save with lens-based tolerancing targets. Use a surface study for iterative
focus. Singlet studies inherit the saved grid unless `tolerancing.fields_deg`
overrides it. Recheck study limits against the new nominal geometry.
Surface YAML retains warnings from unrecognized vendor commands. Strict
export rejects a subsequent conversion that would discard these warnings.

A tolerancing study survives YAML conversion within the same schema
(use `--native` for a singlet input). Changing schemas can change the
identifiers used by study variables. Cross-schema and vendor conversions
warn about omitted studies. Recreate errors, compensators and requirements.
Conversion reports include `diagnostics` with the property, disposition,
source and exported values, reason and required action alongside `warnings`.
Use `--strict` to reject conversion warnings before writing a file.
See [reference packets](../../../docs/validation/exchange-verification.md) for a repeatable comparison. Vendor macros, solves,
configuration tables, arbitrary coating stacks, other noncircular apertures
and non-sequential objects remain outside this exchange. CODE V export
supports even terms from A4 through A20. Check glass names, apertures and
ray results in the destination program before relying on a conversion.

Zemax import checks named catalog glasses against `GCAT`. If multiple
catalogs match a glass such as SF4, narrow the list to the intended catalog.
Zemax export also rejects ambiguous glass names. CODE V qualifies each
catalog glass separately, for example `SF4_HIKARI` and `SF4_SCHOTT`.
Import rejects ambiguous bare CODE V names and unavailable catalog
qualifiers. Use the catalog that supplied the actual glass.

Optiland JSON identifies fused silica by the Malitson SiO2 data and BGG
by the Zelmon data in the misc catalog. CODE V and Optiland fold coordinate
breaks into physical placements. If a break carries a comment, strict
conversion refuses to write. Otherwise the conversion diagnostics list
each omitted comment with its original surface number. Surface YAML and
ZMX keep the annotated breaks.

## Aim at the physical stop

Set `aiming: iterative` on the surface table or pass `--aiming iterative`
to `sequential`. The default is `paraxial`. Iterative aiming samples the
stop disk uniformly in area. With `aiming_reference: stop` the physical
`semi_diameter` sets the target radius. With `aiming_reference: marginal`
the on-axis primary ray at the positive y edge of the entrance pupil
sets `aiming_radius_mm` at the stop for every wavelength. Optiland imports
use this reference for implicit stops and explicit iterative imports.
Surface YAML and Optiland metadata keep the reference even with paraxial
aiming. Singlet YAML, ZMX and SEQ omit a marginal reference with a warning.
Use strict conversion to reject that loss.
This calculation leaves physical clipping apertures unchanged.
Native tolerancing requires a fixed pupil and physical stop reference.
The native solver starts at the paraxial pupil, traces to the stop in its
local frame and adjusts each launch by damped Newton iteration. For a finite
object, this changes ray direction. At infinity it changes the launch point.
The nominal paraxial pupil must be finite. At wide fields the initial
chief ray can miss an interface or undergo total internal reflection.
If the direct solve fails, the solver follows the chief ray from smaller
field angles in adaptive steps. It uses that solution to retry failed
pupil samples independently, so sample order and batch size do not
affect the result.

Inspect `by_source.source_1.aiming` for counts, maximum iteration count and
maximum residual among successful rays. The `recovered` count includes
converged rays that needed a retry. Each Newton solve allows 16 iterations.
Iteration counts include retries and, for the chief ray, intermediate fields.
The target residual in mm is at most 1e-12 times the larger of one and
the stop radius in mm. Failed rays count as missed. All clear apertures
apply on the final trace, so a converged ray can still clip.

In Python, `prepared.surface_trace.aim(0, [0, 6], [[0, 0], [0, 1]])`
reports the real chief and marginal launch offsets, stop hits, iteration
counts, residuals and convergence for the first wavelength at 6° vertical
field. Use `sample` with the same arguments for detailed ray rows in the
configured aiming mode. Pupil coordinates lie in the unit disk.

Compare `initial_status` with `status` to see how each ray fared before
and after retries. A successful solve reports `success`. Failures can be
an invalid starting projection (`invalid_launch`), an invalid derivative
sample (`probe_failed`), a singular Jacobian (`singular`), no improving
step (`stalled`) or an exhausted iteration budget (`iteration_limit`).
For a failed initial solve, `first_failed_surface` identifies the first
surface that rejected a trial projection. Zero means no such rejection.

## Optimize and image a surface table

The [optimization example](../../../examples/sequential/optimize_doublet.yaml)
varies the first glass radius and sensor gap of a cemented objective. It
requires at least 85% transmitted power in each active field and wavelength.
The merit combines both angular fields and all three wavelengths.

```sh
uv run optomech sequential examples/sequential/optimize_doublet.yaml --rays 1000 --optimize solved.yaml --imaging --samples 256 --png spot.png
uv run optomech sequential solved.yaml --field-deg 1 -2 --samples 256 --defocus-mm -0.1 0 0.1
```

With an `optimize` block, `--optimize` applies the
[bounded surface solver](../../../docs/reference/surface-optimization.md).
Inspect the stop reason, convergence, selected values and active bounds.
Keep the saved YAML to retain the plan and aiming choice. Conversion to
vendor formats exports fixed geometry and warns about omitted settings.
Use `--focus-gap-mm` only on a prescription without an optimization plan.
For either singlets or surface tables, make a separate copy without the
`optimize` block before running a focus-only sweep.

Imaging uses a scalar reference sphere and an FFT of the complex pupil.
The PSF is computed before sensor cropping. The first field supplies the
default image. Use `--field-deg X Y` to select another. The wavelengths mix
incoherently using their incident weights and transmitted power.
`--defocus-mm` offsets the plane along local sensor z. Compare the tangential
and sagittal MTF, wavelength centroids, pupil power errors and Strehl at
increasing sample counts. Large focus errors may undersample the phase.
Bring the sensor near focus or increase `--samples` before using these results.
In Python, `prepared.exit_pupil(wavelength_nm)` returns the two-dimensional
complex field, OPD, validity mask and local coordinates at the first field.

MCP `sequential_design` accepts the same YAML plus `aiming`, `optimize`,
`imaging`, `samples`, `field_deg`, `weights` and `defocus_mm`.
