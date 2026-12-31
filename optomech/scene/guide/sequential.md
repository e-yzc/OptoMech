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

Spherical prescriptions targeting zero RMS spot radius use an analytical
Jacobian for radii, thicknesses and air gaps. It
accounts for the changes in refraction, Fresnel power and spot centroid
at each field and wavelength. The solver falls back to finite differences
for dependent radii, aspheres, other objectives, near-singular rays or
when the derivative workspace would exceed its memory budget.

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
The bench export describes the axial setup.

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
