# Spectral line positions in a confocal spectrometer

The 50 µm pinhole in the confocal microscope serves as the entrance aperture of a Czerny–Turner spectrometer. A 300 lines/mm grating disperses five simulated emission lines from 575 to 698 nm across the 14.13 mm wide sensor. The grating angle centres the 637 nm line.

The 575 and 698 nm centroids span **7.59 mm**. Their midpoint lies 23 µm to the left of the sensor centre because the two wavelength intervals differ by 1 nm and the dispersion varies across the sensor.

## Detector coordinates

Open the [scene](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/confocal_spectrometer.yaml) in [Bench Builder](bench.md) and choose `spectrum` in [Beam Profile](bench_analysis.md).

<figure>
<a href="../../examples/showcase/images/confocal_workspace.png"><img src="../../examples/showcase/images/confocal_workspace.png" alt="Confocal microscope and spectrometer in Bench Builder with five spots on the sensor" /></a>
<figcaption><span>Five emission lines in Beam Profile</span><a href="../../examples/showcase/images/confocal_workspace.png">Full-size screenshot ↗</a></figcaption>
</figure>

For the numerical readings, run this from the [repository root](index.md#run-a-scene).

```sh
uv run optomech trace examples/showcase/confocal_spectrometer.yaml
```

`camera` records the sample image. `detectors.spectrum.by_source` reports each source on the spectrometer sensor. `centroid_mm[0]` gives the horizontal coordinate relative to the sensor centre. Negative values indicate positions to the left.

| Source | Traced x (mm) | Grating estimate (mm) |
| --- | ---: | ---: |
| `NV0 575` | −3.8195 | −3.8165 |
| `NV- 637` | −0.0007 | 0.0000 |
| `sideband 659` | +1.3582 | +1.3594 |
| `sideband 680` | +2.6575 | +2.6599 |
| `sideband 698` | +3.7728 | +3.7770 |

Five point sources at the sample specify the emission wavelengths and powers independently of the 532 nm excitation laser. The trace assumes unpolarized light and a 1% branch power threshold. The `laser` entry records residual light transmitted by the long-pass filter. The model takes emission powers as inputs and cannot predict fluorescence yield.

## Grating equation at 698 nm

The GR25-0305 grating has 300 lines/mm. The line from the grating centre to the focusing mirror runs at −2.310° in the table plane. The grating normal is at +14.592°, so the central ray leaves at **β₀ = 16.902°** to the normal.

Measure β from the normal towards the focusing mirror, clockwise in the top view. For the scene's order −1, subtracting the grating equation at 637 nm cancels the incidence angle. With λ in nanometres,

**sin β = sin β₀ + 0.0003 (λ − 637)**.

At 698 nm this gives β = 18.001°. The CM508-200-E02 mirror works 10.155° off axis. Its tangential focal length is approximately 200 cos(10.155°) = 196.87 mm. The predicted offset is therefore

**x = 196.87 mm × tan(18.001° − 16.902°) ≈ 3.78 mm**.

The table uses unrounded angles. The largest difference from the trace is 4.3 µm at the red edge. The estimate uses a single focal length and a ray through the grating centre. The trace averages the rays that reach the sensor through the full optical train.

## Sampling and hardware assumptions

Appending `--rays 1000` increases the sample count for each emission line from 300 to 1,000 and reduces the laser count from 3,600 to 1,000. Each emission centroid changes by less than 0.05 µm, well below the 4.3 µm difference at 698 nm.

The layout uses an achromat in place of the microscope objective. The grating holder is a placeholder and the fibre ferrule has no mount. The default trace skips overlap checks. Append `--collisions` for an approximate check or `--cad` for solids. Choose the hardware and check the fits with solid models before building.
