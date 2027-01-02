# Sequential lens design with the CLI and Python API

`optomech sequential` traces surfaces in prescription order. The air-spaced singlet example uses a collimated input and a variable image gap. The cemented doublet example specifies a finite object, a separate stop and a shared glass interface.

Run the commands from the repository root. For diffraction and format conversion use the Tools or CAD package, or run `uv run optomech` from a checkout. Use distinct filenames to retain earlier results.

## Optimize the front radius and image gap

In [pair.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/pair.yaml), a 4 mm collimated beam enters two N-BK7 singlets separated by 8 mm. The final `gap_after` measures from the last lens vertex to the sensor. The starting gap is 42 mm.

```sh
optomech sequential examples/sequential/pair.yaml --rays 1000 > initial.json
optomech sequential examples/sequential/pair.yaml --rays 1000 --optimize solved.yaml > fit.json
optomech sequential solved.yaml --rays 10000 > check.json
```

The YAML `optimize` block defines the variables and bounds. `--optimize solved.yaml` runs the solver and saves its result. The other two commands trace the original and optimized prescriptions at fixed geometry.

In `fit.json`, `optimization.variables` reports a change in front radius from 50 mm to the lower bound of **46 mm**. The image gap decreases to **41.4054 mm**. The mean squared RMS radius across the three wavelengths decreases from 0.002176 to 0.00007366 mm².

In `check.json` look under `by_source`. Match each result by `wavelength_nm` and check the hit count before comparing spots.

| Wavelength (nm) | Hits out of 10,000 | Geometric RMS radius (µm) |
| ---: | ---: | ---: |
| 486.1 | 10,000 | 11.52 |
| 587.6 | 10,000 | 2.69 |
| 656.3 | 10,000 | 9.00 |

The report gives radii in mm. At 486.1 nm the RMS radius is more than four times the value at 587.6 nm. Apply the spot size requirement at each specified wavelength.

## Diffraction and Strehl ratio

```sh
optomech sequential solved.yaml --rays 10000 --imaging --samples 128 > image.json
```

`--rays` sets the geometric sampling per wavelength. `--samples` controls the diffraction calculation. The `imaging` block includes the point spread function, encircled energy, MTF and Strehl ratio. The scalar reference-sphere calculation gives `imaging.strehl` of about 0.500 with equal wavelength weights. Check the [Lens analysis plots](lens_analysis.md) to see where contrast falls with spatial frequency.

## Verify pupil sampling in Python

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

Both pupil grids give a Strehl ratio of 0.49999 to five decimal places. For a vignetted pupil, check convergence separately for each reported metric.

## Convert a cemented doublet to ZMX and back

Use `kind: sequential-surfaces` when two glasses meet at a shared interface. In [doublet.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/doublet.yaml) surface 0 is the object, 200 mm before the stop. Surface 1 has a semi-diameter of 2 mm. Surface 3 takes the ray directly from N-BK7 into N-SF5. Surface 4 is aspheric and its thickness gives the air gap to the image.

```sh
optomech sequential examples/sequential/doublet.yaml --rays 257 > before.json
optomech sequential-convert examples/sequential/doublet.yaml -o doublet.zmx
optomech sequential-convert doublet.zmx -o back.yaml
optomech sequential back.yaml --rays 257 > after.json
```

The destination extension selects the format. Both conversions here give empty `warnings` lists. Use `--strict` to reject conversion warnings in a batch. Compare the stop, object distance, glass assignments, asphere coefficients and field weights. Then compare `fields[].by_source` for both [0°, 0°] and [1°, −2°]. The hit counts, powers and spot radii agree in this round trip.

Keep the original optimization settings separately when exchanging a fixed system. The [exchange guide](https://github.com/e-yzc/OptoMech/blob/main/optomech/scene/guide/sequential.md#exchange-a-fixed-optical-system) covers ZMX, SEQ, Optiland JSON and material overrides. When moving to [Lens Design](lens.md), check the supported object and aiming modes. The editor displays full clear diameters, twice the YAML semi-diameters.

## Optimize the doublet with a transmission constraint

[optimize_doublet.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/sequential/optimize_doublet.yaml) adds iterative aiming, two bounded variables and a minimum power fraction of 0.85. The off-axis field carries half the weight of the axial field.

```sh
optomech sequential examples/sequential/optimize_doublet.yaml --rays 257 --optimize objective.yaml > objective.json
optomech sequential objective.yaml --rays 4096 > verify.json
```

In `objective.json` the active-set solver reports `valid`, `feasible` and `converged` under `optimization`. The minimum power fraction is about 0.892. Surface 2 reaches its 35 mm lower radius bound and the gap after surface 4 grows to 81.295 mm. Check that the instrument can accommodate that distance.

In `verify.json` all six field and wavelength combinations retain 4,096 hits each. The 587.6 nm RMS radius grows from about 0.72 µm on axis to 4.08 µm off axis. Review the outer field independently if it has its own limit. See [Lens optimization](lens_optimize.md) for the editor controls.
