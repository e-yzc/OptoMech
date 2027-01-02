# Trace and optimize an ordered lens

Use `sequential` when the prescription specifies which surface a ray meets next. Start with two air-spaced singlets, solve for focus and check the saved design at higher sampling. Then try a cemented doublet with a finite object and an explicit stop.

Run from the repository root. Use the full CLI for diffraction and format conversion, or substitute `uv run optomech` in a development checkout. Choose fresh output names when repeating the examples.

## Focus a pair of singlets

In [pair.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/pair.yaml), a 4 mm collimated beam enters two N-BK7 singlets separated by 8 mm. The final `gap_after` measures from the last lens vertex to the sensor. The starting gap is 42 mm.

```sh
optomech sequential examples/sequential/pair.yaml --rays 1000 > initial.json
optomech sequential examples/sequential/pair.yaml --rays 1000 --optimize solved.yaml > fit.json
optomech sequential solved.yaml --rays 10000 > check.json
```

The first and last commands hold the prescription fixed. An `optimize` block in the YAML describes the available changes. Only the middle command asks the solver to make them.

Read `optimization.variables` in `fit.json`. The front radius moves from 50 mm to **46 mm**, its lower bound. The image gap falls to **41.4054 mm**. The mean of the three squared RMS radii drops from 0.002176 to 0.00007366 mm². The solver converges within the allowed range. Check why the radius was bounded before accepting a design at its limit.

In `check.json` look under `by_source`. Match each result by `wavelength_nm` and check the hit count before comparing spots.

| Wavelength (nm) | Hits out of 10,000 | Geometric RMS radius (µm) |
| ---: | ---: | ---: |
| 486.1 | 10,000 | 11.52 |
| 587.6 | 10,000 | 2.69 |
| 656.3 | 10,000 | 9.00 |

The report gives radii in mm. The 587.6 nm spot alone would give an optimistic impression of image quality across the band.

## Check diffraction separately

```sh
optomech sequential solved.yaml --rays 10000 --imaging --samples 128 > image.json
```

`--rays` sets the geometric sampling per wavelength. `--samples` controls the diffraction calculation. The `imaging` block includes the point spread function, encircled energy, MTF and Strehl ratio. The scalar reference-sphere calculation gives `imaging.strehl` of about 0.500 with equal wavelength weights. Check the [Lens analysis plots](lens_analysis.md) to see where contrast falls with spatial frequency.

## Repeat the solve in Python

Run this block with `uv run python` from the checkout. Prepare a new calculation from the returned prescription so that both pupil samplings use the same solved geometry.

```python
from optomech.scene import load_prescription
from optomech.sequential.design import PreparedPrescription

spec = load_prescription("examples/sequential/pair.yaml")
pair = PreparedPrescription(spec, rays=1000)
solved, run = pair.optimize()
print(run["converged"], run["variables"])

dense = PreparedPrescription(solved, rays=10000)
for row in dense.trace()["by_source"].values():
    print(row["wavelength_nm"], row["hits"], 1000 * row["rms_radius_mm"])
for samples in (128, 256):
    print(samples, dense.imaging(samples=samples)["strehl"])
```

Both pupil samplings give 0.49999 to five decimal places here. Repeat the comparison for the quantity you will specify, especially if a design clips the outer pupil.

## Exchange a cemented objective

Use `kind: sequential-surfaces` when two glasses meet at a shared interface. In [doublet.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/doublet.yaml) surface 0 is the object, 200 mm before the stop. Surface 1 has a semi-diameter of 2 mm. Surface 3 takes the ray directly from N-BK7 into N-SF5. Surface 4 is aspheric and its thickness gives the air gap to the image.

```sh
optomech sequential examples/sequential/doublet.yaml --rays 257 > before.json
optomech sequential-convert examples/sequential/doublet.yaml -o doublet.zmx
optomech sequential-convert doublet.zmx -o back.yaml
optomech sequential back.yaml --rays 257 > after.json
```

The destination extension selects the format. Both conversions here give empty `warnings` lists. Use `--strict` to reject conversion warnings in a batch. Compare the stop, object distance, glass assignments, asphere coefficients and field weights. Then compare `fields[].by_source` for both [0°, 0°] and [1°, −2°]. The hit counts, powers and spot radii agree in this round trip.

Keep the original optimization settings separately when exchanging a fixed system. The [exchange guide](https://github.com/e-yzc/OptoMech/blob/main/optomech/scene/guide/sequential.md#exchange-a-fixed-optical-system) covers ZMX, SEQ, Optiland JSON and material overrides. When moving to [Lens Design](lens.md), check the supported object and aiming modes. The editor displays full clear diameters, twice the YAML semi-diameters.

## Fit the doublet across two fields

[optimize_doublet.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/optimize_doublet.yaml) adds iterative aiming, two bounded variables and a minimum power fraction of 0.85. The off-axis field carries half the weight of the axial field.

```sh
optomech sequential examples/sequential/optimize_doublet.yaml --rays 257 --optimize objective.yaml > objective.json
optomech sequential objective.yaml --rays 4096 > verify.json
```

In `objective.json` the active-set solver reports `valid`, `feasible` and `converged` under `optimization`. The minimum power fraction is about 0.892. Surface 2 reaches its 35 mm lower radius bound and the gap after surface 4 grows to 81.295 mm. Check that the instrument can accommodate that distance.

In `verify.json` all six field and wavelength combinations retain 4,096 hits each. The 587.6 nm RMS radius grows from about 0.72 µm on axis to 4.08 µm off axis. Review the outer field independently if it has its own limit. See [Lens optimization](lens_optimize.md) for the editor controls.
