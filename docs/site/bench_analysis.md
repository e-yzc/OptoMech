# Measure a bench and compare outputs

A detector ends a ray path at its sensor. A monitor records a crossing and lets the light continue. Use a monitor to compare the beam before and after an optic without moving the camera.

## See the five emission lines

Open **Confocal microscope** in [Bench Builder](bench.md). Select `spectrum` and open **Beam Profile**.

1. In **Profile settings**, choose **Ray irradiance** and **All sources**. The scene uses point sources for the emission. Selecting only a wave source would leave those lines out.
2. Switch **Source** between `NV0 575` and `sideband 698`. Move the pointer over each spot to read the detector coordinates in mm and the intensity relative to peak.
3. Compare the positions with the geometric centroids from the [example scene](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/confocal_spectrometer.yaml). The five emission lines span about 7.59 mm along the sensor's X axis. A pixel peak and a centroid can differ.

| Emission wavelength (nm) | Centroid X (mm) |
| --- | --- |
| 575 | −3.820 |
| 637 | −0.001 |
| 659 | +1.358 |
| 680 | +2.658 |
| 698 | +3.773 |

The trace also records residual 532 nm excitation near −6.46 mm. To reproduce these values, run `optomech trace examples/showcase/confocal_spectrometer.yaml` and read `detectors.spectrum.by_source`. The RMS radius of all the lines together includes their separation. Select a single line to judge its width.

## Add a monitor

Choose **Monitor** on the toolbar. To sample a particular segment, click the ray, inspect its path in **Properties** and choose **Place monitor at picked point**. Leave a small gap between the plane and the nearest optical surface so the two intersections are distinct.

Choose a circular or rectangular aperture large enough to cover the beam. Set the plane normal and **Record crossings**.

| Setting | What the monitor records |
| --- | --- |
| **Forward along normal** | Rays travelling towards the positive side of the plane |
| **Backward against normal** | Rays coming back through the plane |
| **Both directions** | Both passes, which you can separate later with **Crossings** |

If the profile is empty, check the chosen source, the normal, the aperture and where the ray actually crosses the plane. A monitor that recorded only the forward pass needs a new trace to show the return pass.

## Read a beam profile

Choose the plane in **Beam Profile**. **Pin profile** keeps it in view when you select another detector. Float the panel to compare it with the optical path and dock it again to recover canvas space.

| Model | What the map shows |
| --- | --- |
| **Ray irradiance** | Weighted geometric hits from all sources or one selected source. Choose this to see clipping and spot positions. |
| **Field intensity** | Interference between paths of the selected wave source. Use a Gaussian source or enable **Trace diffraction and interference** for a collimated source with at least 200 rays. |
| **Physical optics** | Propagation for an eligible single-wavelength Gaussian or collimated source and forward crossings. Read the solver note below the map. Mesh coordinates follow the detector axes. Other solvers can follow the beam through folds. |

For field calculations, use **Fast** while aligning, **Progressive** to refine a preview or **Full** for the final map. Use **Calculate full** when available. Wait for **Updating…** to clear and check whether the result refers to **Saved**, **Live draft** or **Optimizer trial**.

**Fit beam** zooms to pixels at or above 1% of peak. Return to **Full map** to look for weak satellites and aperture edges. **Export PNG** saves the displayed map. Open **Measurement details** for the numerical results. Display pixels may be averaged even when the metrics use the full grid.

Distinguish a geometric RMS radius from a wave beam diameter. The former describes the ray distribution and can fall below the diffraction limit. **D4σ diameter** gives four times the standard deviation along each reported axis. For a fibre, compare **Fibre coupling** and **Coupled power** together. Record the [coupling model and ray count](fiber_to_fiber.md) when quoting a result.

## Compare power at two planes

In **Analysis**, open **Compare outputs**. To measure transmission through one optic, place a monitor on each side and use the upstream monitor as **Reference**. Select the same source and propagation direction for both.

- **Geometric rays** counts ray power and omits interference and ghosts. Start here to locate losses.
- **Coherent field** uses one wave source. Select one direction on a two-way monitor. In an [interferometer](michelson.md), use port power (`wave.port_power` in the report) to identify a dark output. Geometric rays can reach both ports even when the fields cancel at one.
- **Launched power** measures throughput relative to the source. With a plane as reference, throughput is output power divided by the power at that plane. A zero reference leaves the ratio undefined.
- **Export CSV** includes the model, source, reference, direction and readings. Changes in throughput are in percentage points.

A folded beam can cross a monitor more than once. Counting both passes can give a reading above 100% of launched power. Separate the directions before interpreting a loss. Adding readings from consecutive monitors also counts the same light repeatedly.

### Diagnose a change

1. Open **Detector comparison** and **Choose measurements**. Compare centroid, RMS radius and power. This table combines all sources and recorded crossings, uses port power when available and refers throughput to launch. The filters in **Compare outputs** apply to that panel alone.
2. Move an optic. Check the trace label before reading changes from the saved design. Allow a reduced preview to finish. A smaller spot with falling throughput can mean the outer rays were lost.
3. Inspect **Power distribution & loss**. Save the placement you want to investigate before using **Ray hits & clipping** and **Advanced measurements**, which use the saved trace. The latter includes quantities such as focus, divergence, M² and polarization when available.
4. Click a suspect ray to inspect successive segments. In the [clipped beam example](clipped_beam.md), a mirror above the beam loses light at its post. Hiding the support leaves the obstruction in place.

## Measure distances and angles

Open **Measure** or use a shortcut. Follow the prompt for each pick. Press **Esc** to exit the tool. Schematic picks use the 3D coordinates of component or source centres even when the view looks flat.

In 3D, press **S** to toggle snapping. When snapping is on, hold **Alt** to pick a surface instead of the centre. Hold **Ctrl** (**⌘** on macOS) to keep a point fixed in world coordinates.

| Tool | Picks | Result |
| --- | --- | --- |
| **Distance** (**D**) | Two endpoints | 3D length, ΔX, ΔY, ΔZ, XY projection and bearing from +X |
| **Angle** (**A**) | Three points, vertex second | Angle between the two arms in 3D |
| **Height** (**H**) | One point | Height above the tabletop, or world Z without a table |

Open **Measure → Measurements** to see what each endpoint follows. A centre or surface can move with its component. If a trace changes and a path can no longer be located, the reading becomes **Stale**. Pick the endpoints again. Use **×** beside a reading to remove it or choose **Clear all measurements** in the same menu.

To work on focus, choose **Use as goal** in **Beam Profile**. This sends the plane to the [Optimizer](bench_optimize.md) with an RMS radius goal.
