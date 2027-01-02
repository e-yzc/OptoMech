# Lens image quality and focus analysis

The [plano-convex singlet](lens.md) has a 91 mm gap between the rear surface and the sensor. **First order** gives the paraxial focus at each wavelength. **Refocus** calculates a single image plane for both fields and all three wavelengths.

## First-order quantities

Open **First order** below the section. Select a wavelength in the first column to follow it in the drawing. The asterisk marks the primary wavelength.

| Quantity | How to read it |
| --- | --- |
| EFL | Effective focal length in mm, measured from the rear principal plane for a system in air. |
| BFL | Paraxial focus in mm from the last surface vertex. Compare this with the last thickness. |
| f/# | Magnitude of EFL divided by entrance pupil diameter. |
| Pupil Z | Entrance pupil location in mm from the first surface. |
| BFL − gap | Paraxial image shift in mm. A positive value calls for a longer gap. |
| Rear H′ | Rear principal plane position in mm from the last vertex. |

At 587.6 nm the singlet has an EFL of 96.75 mm and a BFL of 94.77 mm. The paraxial focus lies 3.77 mm beyond the sensor. The blue and red back focal lengths are 93.75 and 95.23 mm, a longitudinal separation of 1.48 mm.

## Ray coverage and spot diagrams

Set **Ray sampling → Preview** to 200 rays per field and wavelength. Two fields and three wavelengths give 1,200 launched rays. The section ray count and **All fields** or **Active only** affect only the drawing.

Open **Ray report**. Each row gives the hits on the image plane, rays clipped at an aperture, misses and total internal reflections (TIR). X and Y are the centroid in mm. RMS is the geometric root mean square radius about that centroid in µm. Fewer than two hits leave RMS undefined.

In **Analysis → Spots**, select the on-axis spot at 587.6 nm. At the original gap the geometric RMS radius is about 54.7 µm. All 200 rays reach the image plane. Fresnel reflections at the two glass surfaces reduce transmitted power to 91.6%.

- Each row compares wavelengths at one field. Each plot centres its own spot. Compare the reported centroid coordinates across wavelengths to measure lateral colour.
- Use a common width in µm when comparing designs. **View → Float / dock spots** keeps the diagrams visible while you edit the table.
- Compare **Plotted hits** with **Hits / launched**. The plot can show a subset of the points. The statistics use all traced hits.
- A decrease in both RMS radius and hit count can indicate clipping of highly aberrated rays at the pupil edge.

## Find a common focus

**Refocus** adjusts the final thickness using Preview rays at the assembly reference temperature. It minimizes the weighted polychromatic RMS radius across fields. All wavelengths in a field share a centroid, so lateral colour contributes to the result. With equal weights the singlet gap increases by about 3.47 mm to 94.47 mm, 0.30 mm short of the 587.6 nm paraxial focus.

For a through-focus comparison, restore the 91 mm gap and open **Analysis → Focus**.

1. Select RMS, enter a half range of 5 mm, choose 21 planes and select **Run sweep**. The sweep extends 5 mm on each side of the current gap.
2. Compare the dashed line with the **Best sample** for each field. The line marks the continuous weighted RMS optimum. The table gives the best sampled plane for each field separately.
3. For Strehl or tangential or sagittal MTF, the optimum is selected from the sampled planes. For MTF, specify the spatial frequency in line pairs per mm. Widen the sweep if the maximum occurs at an endpoint. Otherwise narrow the range around the maximum to refine its position.
4. Use **Apply shift** at the reference temperature to transfer the common shift to the prescription. Inspect the new gap and all six bundles.

<figure class="capture-panel">
<a href="figures/singlet-plot.png"><img src="figures/singlet-plot.png" alt="RMS radius versus image shift for the axial and 2° fields with a weighted minimum near +3.47 mm" /></a>
<figcaption><span>Through-focus sweep over ±5 mm</span><a href="figures/singlet-plot.png">Full-size screenshot ↗</a></figcaption>
</figure>

**Verify** retraces the prescription at **Full resolution** and checks pupil coverage. Select **Passed** or **Failed** for details. **Return to preview** restores the Preview ray count. To restrict the image gap to the available travel, use [bounded optimization](lens_optimize.md).

## Diffraction and pupil sampling

**PSF**, **MTF**, **Energy** and **OPD** evaluate image quality for a selected field and wavelength or a **Polychromatic** combination. **Pupil samples** sets the diffraction grid independently of geometric **Ray sampling**. Compare grids of 128, 256 and 512 samples to assess convergence.

| Panel | Reported quantities |
| --- | --- |
| PSF | The point spread function shows the image of a point source. The intensity map uses a logarithmic scale to reveal faint structure. Read the width in µm. Switch to **3D surface** to inspect the peak. |
| MTF | Compare tangential and sagittal contrast at a fixed spatial frequency. The table interpolates the curves at 10, 20, 40 and 80 lp/mm where available. **3D surface** shows transfer in both dimensions. |
| Energy | Read the radius in µm enclosing 50%, 80% or 90% of the energy. The table reports the first sampled radius reaching each fraction. Check the pixel pitch before interpreting small changes. |
| OPD | Inspect RMS and peak-to-valley wavefront error in waves for each wavelength. **Max / step** measures the largest change in waves between neighbouring samples. Large steps warrant a finer pupil grid. |

The displayed pixel pitch is the sampling interval of the calculated image. Compare it separately with the physical detector pitch. Report the grid size and any residual variation in Strehl or MTF at the specified spatial frequency.

## Interface reflectance

**Fresnel** uses the media on the two sides of the chosen interface at the selected wavelength. Move **Incidence** to read the s and p power reflectances, their unpolarized average and the Brewster angle. The angle is measured from the surface normal. The graph describes a single interface. Use the detector table for transmission through the whole prescription.

## Thermal focus shift (beta)

In **Thermal**, set the [operating conditions](lens_optimize.md) and choose **Trace conditions**. Compare lost rays and RMS across temperatures. The paraxial table gives EFL, BFL and Δz for the selected wavelength. A positive Δz places focus beyond the detector. Here Δz is in µm, while **First order** reports BFL − gap in mm.
