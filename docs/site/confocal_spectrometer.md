# Where do five lines fall on a confocal spectrometer?

The 50 µm pinhole in this confocal microscope doubles as the entrance aperture of a Czerny–Turner spectrometer. We set the grating angle to put 637 nm at the centre of the camera. How much of the 14.13 mm sensor width do we need to record the emission from 575 to 698 nm?

The two outer centroids span **7.59 mm**. Their midpoint falls about 23 µm to the left of the sensor centre. The wavelength intervals on either side of 637 nm differ by 1 nm, and the dispersion varies slightly across the sensor.

## Read the spectrum

Open the [scene](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/confocal_spectrometer.yaml) in [Bench Builder](bench.md) and choose `spectrum` in [Beam Profile](bench_analysis.md).

<figure>
<a href="../../examples/showcase/images/confocal_workspace.png"><img src="../../examples/showcase/images/confocal_workspace.png" alt="Confocal microscope and spectrometer in Bench Builder with five spots on the sensor" /></a>
<figcaption><span>Five emission lines in Beam Profile</span><a href="../../examples/showcase/images/confocal_workspace.png">Full-size screenshot ↗</a></figcaption>
</figure>

For the numerical readings, run this from the [repository root](index.md#run-a-scene).

```sh
uv run optomech trace examples/showcase/confocal_spectrometer.yaml
```

There are two cameras. `camera` images the sample. For the spectral lines, look under `detectors.spectrum.by_source`. The first number in each `centroid_mm` pair is the horizontal displacement from the centre of that sensor. For example, `NV0 575` lands 3.82 mm to the left.

| Source | Traced x (mm) | Grating estimate (mm) |
| --- | ---: | ---: |
| `NV0 575` | −3.8195 | −3.8165 |
| `NV- 637` | −0.0007 | 0.0000 |
| `sideband 659` | +1.3582 | +1.3594 |
| `sideband 680` | +2.6575 | +2.6599 |
| `sideband 698` | +3.7728 | +3.7770 |

The scene supplies five point sources at the sample. The 532 nm laser illuminates the sample separately. The weak `laser` entry is residual light transmitted by the long-pass filter. The model assumes unpolarized light, omits weak branches below a 1% power threshold and takes the emission powers as inputs. You can't infer the fluorescence yield from these readings.

## Check the red edge by hand

The GR25-0305 grating has 300 lines/mm. The line from the grating centre to the focusing mirror runs at −2.310° in the table plane. The grating normal is at +14.592°, so the central ray leaves at **β₀ = 16.902°** to the normal.

Measure β from the normal towards the focusing mirror, clockwise in the top view. For the scene's order −1, subtracting the grating equation at 637 nm cancels the incidence angle. With λ in nanometres,

**sin β = sin β₀ + 0.0003 (λ − 637)**.

At 698 nm this gives β = 18.001°. The CM508-200-E02 mirror works 10.155° off axis. Its tangential focal length is approximately 200 cos(10.155°) = 196.87 mm. The predicted offset is therefore

**x = 196.87 mm × tan(18.001° − 16.902°) ≈ 3.78 mm**.

The table uses unrounded angles. The largest difference from the trace is 4.3 µm at the red edge. The estimate uses a single focal length and a ray through the grating centre. The trace averages the rays that reach the sensor through the full optical train.

Append `--rays 1000` to the command and compare the centroids again. This increases each emission source from 300 to 1,000 rays and reduces the laser from 3,600 to 1,000. Each emission centroid moved by less than 0.05 µm in this check. Finer sampling alone won't bring the two calculations into agreement.

The layout uses an achromat in place of the microscope objective. The grating holder is a placeholder and the fibre ferrule has no mount. The default trace skips overlap checks. Append `--collisions` for an approximate check or `--cad` for solids. Choose the hardware and check the fits with solid models before building.
