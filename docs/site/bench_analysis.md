# Bench detector readings, beam profiles and dimensions

A detector terminates a ray at the sensor. A monitor records the crossing and allows the ray to propagate to the next component. Place monitors on either side of an optic to compare incident and transmitted beams in the same trace.

## Resolve individual sources on the spectrometer camera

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

<figure class="capture-panel">
<a href="figures/confocal_spectrometer-plot.png"><img src="figures/confocal_spectrometer-plot.png" alt="Floating Beam Profile window showing five emission lines on the spectrum detector" /></a>
<figcaption><span>Ray irradiance from all sources</span><a href="figures/confocal_spectrometer-plot.png">Full-size screenshot ↗</a></figcaption>
</figure>

The trace also records residual 532 nm excitation near −6.46 mm. To reproduce these values, run `optomech trace examples/showcase/confocal_spectrometer.yaml` and read `detectors.spectrum.by_source`. The RMS radius of all the lines together includes their separation. Select a single line to judge its width.

## Add a monitor

Choose **Monitor** on the toolbar. To sample a particular segment, click the ray, inspect its path in **Properties** and choose **Place monitor at picked point**. Leave a small gap between the plane and the nearest optical surface so the two intersections are distinct.

Choose a circular or rectangular aperture large enough to cover the beam. Set the plane normal and **Record crossings**.

| Setting | Recorded crossings |
| --- | --- |
| **Forward along normal** | Rays travelling towards the positive side of the plane |
| **Backward against normal** | Rays coming back through the plane |
| **Both directions** | Both passes, which you can separate later with **Crossings** |

For an empty profile, check the source selection, plane normal, aperture and intersection point. Changing a forward-only monitor to include the return path requires a new trace.

## Beam profile models and display settings

Choose the plane in **Beam Profile**. **Pin profile** keeps it in view when you select another detector. Float the panel to compare it with the optical path and dock it again to recover canvas space.

| Model | Calculation and source requirements |
| --- | --- |
| **Ray irradiance** | Weighted geometric hits from all sources or one selected source. Choose this to see clipping and spot positions. |
| **Field intensity** | Interference between paths of the selected wave source. Use a Gaussian source or enable **Trace diffraction and interference** for a collimated source with at least 200 rays. |
| **Physical optics** | Propagation for an eligible single-wavelength Gaussian or collimated source and forward crossings. Read the solver note below the map. Mesh coordinates follow the detector axes. Other solvers can follow the beam through folds. |

For field calculations, use **Fast** while aligning, **Progressive** to refine a preview or **Full** for the final map. Use **Calculate full** when available. Wait for **Updating…** to clear and check whether the result refers to **Saved**, **Live draft** or **Optimizer trial**.

**Fit beam** zooms to pixels at or above 1% of peak. Return to **Full map** to look for weak satellites and aperture edges. **Export PNG** saves the displayed map. Open **Measurement details** for the numerical results. Display pixels may be averaged even when the metrics use the full grid.

The geometric RMS radius describes the spread of ray hits around their centroid. It can fall below the diffraction limit. **D4σ diameter** is four times the standard deviation along each reported axis. For a fibre, **Fibre coupling** gives the fraction of incident power entering the guided mode and **Coupled power** gives the corresponding power. Include the [coupling model and ray count](fiber_to_fiber.md) with the result.

## Compare power at two planes

In **Analysis**, open **Compare outputs**. To measure transmission through one optic, place a monitor on each side and use the upstream monitor as **Reference**. Select the same source and propagation direction for both.

- **Geometric rays** sums ray powers, excluding interference and ghost paths.
- **Coherent field** uses one wave source. Select one direction on a two-way monitor. In an [interferometer](michelson.md), use port power (`wave.port_power` in the report) to identify a dark output. Geometric rays can reach both ports even when the fields cancel at one.
- **Launched power** measures throughput relative to the source. With a plane as reference, throughput is output power divided by the power at that plane. A zero reference leaves the ratio undefined.
- **Export CSV** includes the model, source, reference, direction and readings. Changes in throughput are in percentage points.

A folded path can cross the same monitor twice. Summing both directions can produce a reading above 100% of launched power. Select one direction for a transmission calculation. Consecutive monitors sample the same beam, so adding their readings double-counts the power.

### Compare a draft with the saved trace

1. Open **Detector comparison** and **Choose measurements**. Compare centroid, RMS radius and power. This table combines all sources and recorded crossings, uses port power when available and refers throughput to launch. The filters in **Compare outputs** apply to that panel alone.
2. After moving an optic, check the trace label and wait for the preview to finish. A simultaneous decrease in RMS radius and throughput may indicate clipping of the outer rays.
3. Inspect **Power distribution & loss**. **Ray hits & clipping** and **Advanced measurements** use the saved trace. Save the new placement to update these panels. Depending on the source, advanced results include focus, divergence, M² and polarization.
4. Click a suspect ray to inspect successive segments. In the [clipped beam example](clipped_beam.md), a mirror above the beam loses light at its post. Hiding the support leaves the obstruction in place.

## Measure distances and angles

Open **Measure** or use a shortcut. Follow the prompt for each pick. Press **Esc** to exit the tool. Schematic picks use the 3D coordinates of component or source centres even when the view looks flat.

In 3D, press **S** to toggle snapping. When snapping is on, hold **Alt** to pick a surface instead of the centre. Hold **Ctrl** (**⌘** on macOS) to keep a point fixed in world coordinates.

| Tool | Picks | Result |
| --- | --- | --- |
| **Distance** (**D**) | Two endpoints | 3D length, ΔX, ΔY, ΔZ, XY projection and bearing from +X |
| **Angle** (**A**) | Three points, vertex second | Angle between the two arms in 3D |
| **Height** (**H**) | One point | Height above the tabletop, or world Z without a table |

**Measure → Measurements** lists each endpoint and its reference. Endpoints attached to centres or surfaces move with the component. **Stale** indicates that the current trace no longer resolves a referenced path. Select the endpoints again to update the reading. Use **×** to remove one measurement or **Clear all measurements** to remove the entire list.

To work on focus, choose **Use as goal** in **Beam Profile**. This sends the plane to the [Optimizer](bench_optimize.md) with an RMS radius goal.
