# Optimize a surface prescription

Run [the cemented doublet](../examples/sequential/optimize_doublet.yaml) with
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

## Check the result

Every trial retraces all active fields and colours through the native kernel.
Every weighted ray must arrive with positive power. `min_power_fraction`
sets a floor on transmitted power relative to incident power in each channel.
The solver also checks conic domains and samples 65 radial positions in
squared radius for crossings between adjacent coaxial glass faces with
finite clear apertures. Check actual mechanical clearance separately, especially
for tilted surfaces and narrow features between samples.

The default active-set solver enforces bounds inside each damped least-squares
step. `--strategy projected` clips steps and `--strategy trust-region` adapts
a local box using predicted versus observed improvement. These are local
searches. Inspect `optimization.stop`, `converged`, `target_met` when supplied,
the variables, objective values and transmitted power. Meeting tolerance can
end a search before stationarity. A stalled, unobservable or iteration-limited
run returns the best accepted prescription with convergence unconfirmed.
Recheck that prescription with denser pupil sampling before relying on it.
