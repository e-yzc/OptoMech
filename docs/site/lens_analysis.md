# Inspect the image in Lens Design

Start with the [plano-convex singlet](lens.md) at its original image gap of 91 mm. The question is how far to move the detector when both fields and all three wavelengths must share one plane.

## Estimate the shift

Open **First order** below the section. Select a wavelength in the first column to follow it in the drawing. The asterisk marks the primary wavelength.

| Quantity | How to read it |
| --- | --- |
| EFL | Effective focal length in mm, measured from the rear principal plane for a system in air. |
| BFL | Paraxial focus in mm from the last surface vertex. Compare this with the last thickness. |
| f/# | Magnitude of EFL divided by entrance pupil diameter. |
| Pupil Z | Entrance pupil location in mm from the first surface. |
| BFL − gap | Paraxial image shift in mm. A positive value calls for a longer gap. |
| Rear H′ | Rear principal plane position in mm from the last vertex. |

At 587.6 nm the simulated singlet has an EFL of 96.75 mm and a BFL of 94.77 mm. That suggests moving the image plane 3.77 mm farther away. The blue and red paraxial foci are at 93.75 and 95.23 mm. Any one setting leaves some colour out of focus.

## Check the rays before judging the spot

In **Ray sampling**, start with **Preview** at 200 rays per field and wavelength. The two fields and three wavelengths give six bundles and 1,200 launched rays. The ray count in the section and the choice of **All fields** or **Active only** control the drawing.

Open **Ray report**. Each row gives the hits on the image plane, rays clipped at an aperture, misses and total internal reflections (TIR). X and Y are the centroid in mm. RMS is the geometric root mean square radius about that centroid in µm. Fewer than two hits leave RMS undefined.

Choose **Analysis → Spots** and select the on-axis spot at 587.6 nm. At the original gap expect about 54.7 µm RMS, 200 hits and 91.6% transmitted power. All rays reach the image in this simulation. Reflections at the two glass surfaces account for the power loss.

- Follow a row of spot diagrams to compare wavelengths at one field. Each diagram centres its own spot. Check the centroid coordinates to see lateral colour.
- Use a common width in µm when comparing designs. **View → Float / dock spots** keeps the diagrams visible while you edit the table.
- Compare **Plotted hits** with **Hits / launched**. The plot can show a subset of the points. The statistics use all traced hits.
- If RMS falls while the hit count falls, inspect clipping. Blocking the outer pupil can remove the most aberrated rays.

## Find a common focus

**Refocus** changes the last thickness using Preview rays at the assembly reference temperature. It minimizes the weighted polychromatic RMS across the fields. At each field the colours share a centroid, so separation between colour centroids contributes to blur. With the singlet and equal weights, expect a shift of about +3.47 mm and a final gap of 94.47 mm. This differs from the single-colour paraxial estimate.

To see how much the choice of focus matters, start again at 91 mm and open **Analysis → Focus**.

1. Select RMS, enter a half range of 5 mm, choose 21 planes and select **Run sweep**. The sweep extends 5 mm on each side of the current gap.
2. Compare the dashed line with the **Best sample** for each field. The line marks the continuous weighted RMS optimum. The table gives the best sampled plane for each field separately.
3. Repeat with Strehl or tangential or sagittal MTF. For MTF, enter the spatial frequency that matters to your application in line pairs per mm. These criteria select among the sampled planes. Narrow the range around the peak and repeat. If the peak lies at a limit, widen the range first.
4. Use **Apply shift** at the reference temperature to transfer the common shift to the prescription. Inspect the new gap and all six bundles.

Use **Verify** to check the pupil and retrace at **Full resolution**. Open **Passed** or **Failed** to inspect the check. Use **Return to preview** to resume lighter traces. For a bounded focus adjustment see [Optimize and verify a lens](lens_optimize.md).

## Check diffraction

A geometric spot can be smaller than the image formed by diffraction. Open **PSF**, **MTF**, **Energy** or **OPD**, select a field and choose one wavelength or **Polychromatic**. **Pupil samples** controls the diffraction grid independently of **Ray sampling**. Repeat at 128, 256 and 512 samples and compare the quantity you intend to report.

| Panel | What to inspect |
| --- | --- |
| PSF | The point spread function shows the image of a point source. The intensity map uses a logarithmic scale to reveal faint structure. Read the width in µm. Switch to **3D surface** to inspect the peak. |
| MTF | Compare tangential and sagittal contrast at a fixed spatial frequency. The table interpolates the curves at 10, 20, 40 and 80 lp/mm where available. **3D surface** shows transfer in both dimensions. |
| Energy | Read the radius in µm enclosing 50%, 80% or 90% of the energy. The table reports the first sampled radius reaching each fraction. Check the pixel pitch before interpreting small changes. |
| OPD | Inspect RMS and peak-to-valley wavefront error in waves for each wavelength. **Max / step** measures the largest change in waves between neighbouring samples. Large steps warrant a finer pupil grid. |

The displayed pixel pitch belongs to the calculated image. Compare it with the dimensions of your detector separately. Check that Strehl and MTF at your chosen frequency settle as you refine the grid. If they continue changing, record the sampling dependence.

## Inspect one interface or temperature

**Fresnel** uses the media on the two sides of the chosen interface at the selected wavelength. Move **Incidence** to read the s and p power reflectances, their unpolarized average and the Brewster angle. The angle is measured from the surface normal. The graph describes a single interface. Use the detector table for transmission through the whole prescription.

**Thermal** is in beta. Set the [operating conditions](lens_optimize.md) and choose **Trace conditions**. Compare lost rays and RMS across temperatures. The paraxial table gives EFL, BFL and Δz for the selected wavelength. A positive Δz places focus beyond the detector. Here Δz is in µm, while **First order** reports BFL − gap in mm.
