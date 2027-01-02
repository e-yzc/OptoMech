# Optimize a surface prescription

Run [the cemented doublet](../../examples/sequential/optimize_doublet.yaml) with
its bounded design variables and retrace the solution using a denser pupil.

```sh
uv run optomech sequential examples/sequential/optimize_doublet.yaml --rays 200 --optimize solved.yaml
uv run optomech sequential solved.yaml --rays 2000
```

Its top-level settings request iterative aiming and specify the search.

```yaml
aiming: iterative
optimize:
  variables:
    - {surface: 2, vary: radius, bounds: [35, 65]}
    - {surface: 4, vary: thickness, bounds: [10, 200]}
  max_iterations: 60
  min_power_fraction: 0.85
```

The object is surface 0 and coordinate breaks count as rows. The example varies
the first glass radius and the image gap. Use signed millimetres for `radius`
and `thickness`, including gaps along a reflected path. Bounds are absolute,
increasing and must contain the initial value. A radius must stay on one side
of zero. Use `curvature` in inverse mm to vary a plane or change the sign.

Other choices for `vary` are `conic`, even terms `a2` through `a98`, numeric
`material` (index), `abbe` for an existing model glass, `decenter_x_mm`,
`decenter_y_mm`, `tilt_x_deg`, `tilt_y_deg` and `tilt_z_deg`. A missing
polynomial term starts at zero. An order *m* coefficient has units mm^(1−*m*).
Use iterative aiming for coordinate changes on or before the stop.

## Merit and constraints

The default `polychromatic_rms_mm` objective computes each field's centroid
from all its transmitted rays, including the wavelength weights and Fresnel
losses. The merit is the field-weighted mean squared distance to those centroids.
`optimization.rms_mm` reports the square root even if custom objectives replace
this merit. Check it alongside the per-colour trace to see lateral colour.

For example, these optional entries go under `optimize` alongside `variables`.

```yaml
  objectives:
    - {measure: rms_radius_mm, tolerance_mm: [0.015, 0.020]}
    - {measure: opd_rms_mm, wavelength_nm: 587.6, weight: 10, tolerance_mm: 0.0001}
```

Each objective contributes its positive `weight` times the squared error
from `target` (default zero). For zero spread targets the solver differentiates
individual signed ray deviations. `rms_radius_mm` uses separate centroids per
wavelength. `opd_rms_mm` removes piston from the optical path on the image
reference sphere. Other measures are `centroid_x_mm`, `centroid_y_mm`,
`effective_focal_length_mm` and `focal_position_mm` (signed paraxial back focus).
A zero-based `field_index` selects one field. Without a wavelength selection
the monochromatic measures use normalized spectral weights. Field weights
are normalized over the entire field list. Zero-weight channels are skipped.
Supply a positive `tolerance_mm` on every objective or none. A list specifies
one tolerance per traced field. The solver can stop when all absolute errors
meet tolerance before weighting.

For centered systems, an optional `focal_constraint` solves one dependent
`radius` or `curvature` analytically at every evaluation. Omit that parameter
from `variables`. Specify `surface`, `vary`, `bounds`, `measure` (either focal
measure), `wavelength_nm` and `target`. The constraint uses a collimated
paraxial unit-height ray, including A2 and the signed gaps after mirrors.
Its solution must lie inside the given bounds even on the first evaluation.

## Clearance and curvature bounds

Every optimization trial checks glass thickness and the air between centered
lens elements over their common declared semi-diameter, even outside the
sampled pupil. The native check uses center and edge sag for spheres and
interval bounds for polynomial and conic profiles. It rejects contact,
crossings and unresolved intervals. To reserve extra axial air space, add
`min_clearance_mm: 0.1` under `optimize`. This setting applies to air gaps,
not the glass thickness. Leave a little room above the specified minimum.

`optimization.clearance.limiting` identifies the pair with the smallest
certified lower bound in mm. For aspheres this can be conservative. The
`unchecked_surfaces` list identifies missing apertures, transformed pairs,
mirrors and coordinate breaks where the centered check cannot establish
clearance. A positive requested margin fails if these checks are incomplete.
Verify physical outer diameters, mounts and folded paths separately.

For a curvature exactly on a bound, the solver accepts a one-representable-step
round-trip difference from converting the radius back to curvature. It snaps
that value to the bound before scaling.

## Adaptive clear apertures

To keep the entrance pupil fixed and size selected faces on every trial,
add this block alongside `variables` under `optimize`.

```yaml
  adaptive_apertures:
    surfaces: [1, 2, 3]
    margin_mm: 0.05
    link_groups: true
```

With `link_groups: true`, each lens or cemented group shares the largest
required radius among its faces, plus one margin. A material after a surface
links it to the next surface. Air separates groups. Include every surface
of each adaptive group in `surfaces`. Omitted groups remain fixed. Leave
`link_groups` out for independent sizing.

Surface numbers start at one after the object. The solver traces the full
launch disk and 256 extra rim points per field and wavelength, including
zero-weight channels. Each listed face takes its largest intercepted
radius plus the radial margin (zero by default). For example, 0.05 mm
adds 0.10 mm to the clear diameter. Unlisted apertures stay fixed. A
fixed aperture that clips the disk, a missed surface, total internal
reflection or a failed clearance check invalidates the trial.

Use this with centered refractive planes, spheres, conics and even aspheres, an object
at infinity, an explicit entrance pupil, paraxial aiming and an unrestricted
image plane. Leave out custom pupil sampling and clipping allowances.
For polynomial surfaces, the fitter starts with a finite radial search region
and expands it as needed. It repeats the disk and rim trace at the fitted
diameters, including any linked group and margin. A2 contributes to the
entrance pupil calculation as well as the surface sag.
The solved prescription contains the resulting semi-diameters. Verification
keeps them fixed. Use denser verification sampling to check for losses
between probes and specify mechanical edge allowances separately.

## Pupil and transmission

The default uses a full disk and requires all active rays to arrive with
positive power. For an annular pupil with a 35% central obscuration by
radius, put the following settings alongside `variables` under `optimize`.

```yaml
  pupil: {obscuration_ratio: 0.35}
  min_ray_fraction: 0.90
  min_power_fraction: 0.75
  vignetting_penalty_mm: 0.1
  verification_rays: 4096
```

Use fewer than 4,096 rays for the search in this example. The solver holds
normalized pupil coordinates fixed across trials. The annular sampler
spaces launches evenly in squared radius with a golden-angle rotation.
The input power is distributed over the illuminated annulus. The obscuration
does not count as clipping. This controls geometric sampling only. The FFT
imaging and bench export paths do not acquire a physical obstruction.

For an explicit equal-weight set, replace `pupil` with
`pupil: {samples: [[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]]}`
and use `--rays 4`. Supply one normalized pair per ray inside the unit disk.
Omit `verification_rays` with custom points. The geometric trace of the
saved surface prescription reuses its pupil plan. For OPD with a custom
pupil or allowed clipping, the image reference uses the detected centroid
because the first launch need not be the chief ray.

A `min_ray_fraction` below one permits only aperture clipping and requires
a positive `min_power_fraction`. Both limits apply separately to every
active field and wavelength. At least two rays per channel must reach the
image. Aiming failures, missed surfaces and total internal reflection
invalidate the trial. Each clipped launch retains its residual slots at
zero. The solver avoids differencing across changes to the survivor mask.
The merit adds the field- and wavelength-weighted clipped fraction times
`vignetting_penalty_mm` squared (default 1 mm). Inspect
`optimization.throughput` for counts and power fractions.

For generated pupils, `verification_rays` checks the final prescription on
two denser grids at that count. The first uses the same samples as a fresh
trace of the saved prescription. The second rotates the pupil and samples
equal-area radial bins. Read `optimization.verification.requested` for the
first grid and `optimization.verification` for the rotated grid's merit,
RMS, objectives and throughput. Both grids must pass the power and clipping
limits. The combined `target_met` requires every tolerance to pass on both
grids and during the search.

When clipping is forbidden, verification also traces 32 points around the
outer rim and another 32 around the inner rim of an annulus. These checks
do not contribute to merit or power estimates. Finite samples can still
miss small obstructions between probes.

If the search stops at a stationary point, verification rechecks the
projected gradient on the requested grid. A failure sets `converged` to
false and `stop` to `verification_not_stationary`. If that grid exceeds
the Jacobian size limit, the scores remain available and the stop reason
is `verification_stationarity_unchecked`. Verification does not refine
the design.

## Surface Jacobians and ray reuse

The default `jacobian: auto` differentiates a surface table in the
same native pass that traces each field and wavelength. The supported goals
are polychromatic and monochromatic spot RMS, x or y centroid, effective
focal length, signed back focus and OPD RMS. Supported variables include signed
inter-surface thicknesses, radius or curvature, conic, even sag coefficients
from A2 through A98, numeric material index and model-glass Abbe number. The derivatives include the
surface intersection, changes in the unit normal, refraction or reflection,
Fresnel power, the weighted centroid and normalization of ray weights.

Native forward-mode differentiation propagates changes in model-glass Nd
and Vd through the dispersion formula at each wavelength. Changes in index
affect refraction and Fresnel weights at both glass boundaries. A focal
constraint determines one curvature at the specified wavelength. Its
derivative applies to that surface at every wavelength, including when
the surface affects the entrance pupil. A solve with only paraxial goals
still traces the physical rays for throughput checks.

If a variable moves the pupil, the solver differentiates the paraxial
entrance position or solves for the launch correction that holds the
iteratively aimed stop coordinates fixed. When the launch and upstream
optics are constant, the solver instead saves the ray positions, directions,
power and optical path before the first affected face. It reuses this
state only within that solve, separately for each active field and wavelength.
The optional cache is limited to 96 MiB. Independent pupil verification
always traces from the source.

Tilt and decenter derivatives follow each face in world coordinates. A
coordinate break moves the downstream vertices as well. For OPD the solver
differentiates optical path, the reference sphere, normalized power and piston.
When varying poses it uses the last optical vertex for the sphere even at zero
tilt and decenter, so the reference stays continuous.

When clipping is allowed, each linearization holds the current set of
surviving rays fixed. Lost rays keep zero derivatives, including for the
lost-area penalty. Each proposed step recomputes the mask, penalty and
throughput limits. A ray crossing the aperture edge can cause a jump in
merit that the local model cannot predict.

Set `jacobian: finite-difference` under `optimize` to force full retraces.
Changing object distance, singular derivatives, more than 256 variables
or more than one million ray-variable combinations with OPD goals trigger
numerical differences. Poses, OPD and clipping disable prefix reuse.

For analytical solves, the native trace processes up to 64 variable directions
at once. All groups start at the earliest affected surface. Each field shares
one power normalization and centroid across the contributing wavelengths of
a polychromatic spot. The solver accumulates the normal equations in strips
of 128 rays, including products between groups, without storing a full residual
Jacobian. If one field exceeds four million ray-variable combinations, it
retraces bounded windows of the same launch samples to compute the centroid
derivatives and then the normal equations. Those windows bypass the prefix
cache. Pose and clipping derivatives use smaller windows to accommodate direction
and path derivatives. OPD uses a dense block per wavelength. The overall problem size limits still apply.

All paths retain clearance and throughput checks. The report counts
`optimization.jacobians.analytical`, `optimization.jacobians.numerical`
and `optimization.cached_bundles`. One cache reuse covers one field and
wavelength in one evaluation.

## Observe a solve

```python
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

prepared = PreparedPrescription(load_prescription("examples/sequential/optimize_doublet.yaml"), rays=512)

def progress(event):
    if event["event"] in ("accepted", "stop"):
        print(event["iteration"], event["merit"], event["active_bounds"])

solved, report = prepared.optimize(callback=progress, history=True)
```

Both surface tables and air-spaced lens lists support these optional Python
arguments. The callback receives plain snapshots, including initial and stop
events. Values are in variable order. Active bounds use zero-based variable
indices. Depending on strategy, events also carry trial scores, damping,
predicted reduction, model agreement or a rejection reason. Omit
`history=True` to stream events without retaining them in the report.

Surface tables emit a `linearization` event at each point where the solver
checks stationarity. `column_norms` gives each residual derivative's
Euclidean norm in variable order, with variables scaled to their bound
intervals. A zero norm signals no first-order information about that
variable here. Compare `projected_gradient_norm` with
`stationarity_threshold` to see how close the local model is to stopping.

For example, an extended asphere may allow appreciable sag changes at the
rim while the rays sample only a small central region. High powers then
have much weaker derivatives than focus. The surface solver scales each
local step by its column sensitivity and transforms the step bounds with
it. This keeps weak derivatives in the solve. It cannot recover information
about an unilluminated region. Check the full aperture separately.

## Check the result

The default active-set solver enforces bounds inside each damped least-squares
step. `--strategy projected` clips steps and `--strategy trust-region` adapts
a local box using predicted versus observed improvement. These are local
searches. Inspect `optimization.stop`, `converged`, `target_met` when supplied,
the variables, objective values and transmitted power. Meeting tolerance can
end a search before stationarity. A stalled, unobservable or iteration-limited
run returns the best accepted prescription with convergence unconfirmed.
Recheck that prescription with denser pupil sampling before relying on it.
