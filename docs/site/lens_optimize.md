# Optimize and verify a lens

Use **Optimize** to vary a prescription within bounds, inspect the trial and compare it with the saved starting geometry. Use **Tolerance** to test how manufacturing errors affect the result. Thermal analysis and tolerancing are in beta.

## Solve for the image gap

Start with the [singlet](lens.md) at its original 91 mm image gap. Keep a single nominal condition at the assembly reference temperature. The task is to find one plane that serves both fields and all three wavelengths.

1. In **Prescription** select the thickness on S2 and press **V**. Alternatively, choose **Optimize → + Variables**, select the S2 thickness and choose **Apply variables**. Leave every other parameter fixed.
2. In **Optimize**, set the lower and upper limits to 88 and 101 mm. Select **Weighted operands**. Keep one operand, **Polychromatic RMS**, with **All fields**, **All colours**, a target of 0 mm and weight 1.
3. Choose **Active-set** and **Quick**. In **Ray sampling**, use 2,000 rays per bundle for Quick and 20,000 for Full resolution. Choose **Check rays** and inspect pupil coverage before proceeding.
4. Select **Run optimization**. Expect a trial gap near 94.47 mm. Compare it with the independent [through-focus calculation](lens_analysis.md). The target of zero expresses the direction of improvement. Residual blur remains.
5. Choose **Verify** and inspect **Review changes**. In this simulation the trial transmits about 91.6% of the power even in the weakest channel and loses no rays to clipping. Check the RMS changes for each field and wavelength before choosing **Keep changes** or **Discard**.

## Choose variables and bounds

The V markers in the table identify free parameters. Start with the fewest adjustments the assembly permits. If the detector cannot move, fix the final thickness and vary a spacer that can move. Radius and thickness are in mm. Conic constants are dimensionless. Check coefficient units when varying an asphere.

Bounds must contain the starting value. A radius interval must stay on one side of zero and thicknesses must stay nonnegative. Use the reset control beside a bound to restore its automatic value. A parameter ending on a limit deserves a check against the mechanical drawing before widening its interval.

## Choose a merit function

**Weighted operands** combines up to 12 targets. Enter target lengths in mm, even when a plot reports µm. For example, 10 µm is 0.010 mm. A weighted target penalizes deviation on either side. To minimize blur, target zero and test the allowable maximum separately.

| Operand | Use |
| --- | --- |
| RMS radius | Reduce geometric spread around each channel's centroid. |
| Polychromatic RMS | Include colour separation at each field by measuring the colours about a shared centroid. |
| RMS OPD | Reduce optical path difference. Convert a wave allowance to length at the wavelength of interest. |
| Centroid X or Y | Hold a field at a specified image coordinate. |
| Effective focal length or Back focal length | Preserve paraxial image scale or focus location while changing shape. |

Select the field and wavelength appropriate to each operand. For example, add an effective focal length target at the primary wavelength when a radius change could improve the spot simply by shortening the lens.

**Custom expression** accepts arithmetic, `min()`, `max()` and `abs()`. To favour the largest monochromatic spot while also reducing the average, enter `worst + 0.2 * mean`.

- Spot variables `S1`, `S2` and so on follow **Ray report** order, wavelength varying fastest. Here `S1` means the first spot. `A` through `Z` alias the first 26 spots.
- Spot radii are in µm. The expression uses unit-power spots and includes zero-weight channels in the aggregates. `power` and `coverage` give the minimum transmitted fraction and minimum hit fraction.
- `R1`, `T1` and `track` are in mm. `K1` is the first conic constant and `A4_1` is the fourth-order coefficient on the first surface. Convert lengths to a common unit before combining them with spot radii.

## Check apertures and sampling

With fixed apertures start with **Allow aperture clipping** off. If the design deliberately vignettes, enable it and specify **Min hits (%)** and **Min power (%)**. A bundle can meet the hit requirement and still lose too much power through reflections. **Clipping penalty (mm)** adds a cost to the weighted solve. Misses and total internal reflections still fail the pupil check.

Adaptive apertures require full coverage. Review the diameter changes alongside radii and thicknesses. If the glass must fit a stock barrel, set the actual fixed diameters and verify again.

**Active-set** solves each damped step inside the bounds. **Projected** clips a proposed step at the bounds. **Native poll** tests nearby points without derivatives and can help when the worst field changes abruptly.

| Mode | Computation |
| --- | --- |
| Quick | Solve at the Quick ray count. |
| Full resolution | Solve at the Full resolution count. |
| Progressive | Solve at Quick, then refine at Full resolution using the same bounds. Keeping the Quick result during refinement ends the wait for the second solve. |

**Verify** is a separate action even after a Full resolution solve. It compares draft and trial at the same Full resolution count, checks an independent pupil sample and tests the rim for strict coverage. Read the stop reason, convergence, pupil status, lost rays and largest increases in RMS separately. A solver can converge while an outer field gets worse.

The editor allows an unverified trial to be kept. Once verification is requested, **Keep changes** waits for a pass. Discard a failed trial to revise its bounds, pupil or merit. A passing trace establishes that the ray checks passed. Test the optical requirements separately.

## Compare temperatures (beta)

Open **Environment** and set the assembly reference in °C. Use **Cold / Nominal / Hot** as a starting set or **+ Condition** to enter named temperatures. Choose **Optimize** for conditions that influence the search and **Verify** for those to check independently. A temperature reserved for verification can expose a weakness away from the design points.

The editor uses a linear model with one set of illustrative coefficients for each class of material. Enter glass, spacer and detector support expansion coefficients in ppm/K and glass dn/dT in units of 10⁻⁶/K. The detector support scales the final air gap. All cases derive from the same reference prescription with no automatic refocus. Replace the defaults with applicable data and check whether a single glass coefficient is adequate for a mixed-glass system.

**Weighted mean** applies the condition weights to the complete merit at each temperature. **Worst case** minimizes the largest case score and ignores weight magnitudes. After applying the settings, use **Analysis → Thermal → Trace conditions** to compare the verification temperatures. During trial review, inspect the worst RMS at each temperature and identify the field and wavelength behind any increase.

## Test manufacturing errors (beta)

Keep or discard the trial first. Open **Tolerance** and check which temperatures are marked for verification. Start with one measurable error, for example ±0.05 mm on the singlet's image gap.

1. In **Manufacturing errors** select the parameter and choose **Add**. Enter the positive half-width. Lengths are in mm, tilt in degrees and index error in Δn. The aperture error applies to the **semi-diameter**. Decentre and tilt are available after the stop.
2. Set **Max RMS (µm)** and **Min transmission (%)** to the actual acceptance limits. Check the nominal design first. Every field and wavelength must satisfy both limits at every verification temperature.
3. Choose **Sensitivity** and **Run study**. Each error is applied alone at each extreme. Use the limiting channel to decide which drawing tolerances need attention. The count of passing extremes is a sensitivity result.
4. Choose **Monte Carlo**, set **Trials** and **Seed** and run again. Each assembly receives independent uniform errors within the specified intervals. The same assembly is traced at every verification temperature. Repeat at Full resolution to check sensitivity to pupil sampling.
5. If focus can be adjusted during assembly, enable **Allow shared image refocus**. Enter the available travel in either direction, the adjustment step in mm and the maximum evaluation count. One adjustment must serve every temperature for that assembly.

Compare **As built** with **After shared refocus**. Check how many assemblies were recovered, how often travel reached the limit and how many geometries were invalid. Use **All conditions** for the fraction passing across the full temperature range. Averaging the individual temperature yields can hide failures on different assemblies.

Report the trial count, seed, error distributions, acceptance limits and permitted focus adjustment with the yield estimate. The 95% Wilson interval describes finite Monte Carlo sampling. Correlated machining errors, uncertain material data and departures from the thermal model require separate assessment.
