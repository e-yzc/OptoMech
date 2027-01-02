# Lens optimization and verification

**Optimize** varies selected prescription parameters within bounds. **Verify** compares the trial and starting prescriptions at full resolution. **Tolerance** evaluates manufacturing errors across specified temperatures. Thermal analysis and tolerancing are in beta.

## Solve for the image gap

The [singlet](lens.md) starts with a 91 mm image gap. Vary only this gap to minimize the polychromatic RMS radius across two fields and three wavelengths at the assembly reference temperature.

1. In **Prescription** select the thickness on S2 and press **V**. Alternatively, choose **Optimize → + Variables**, select the S2 thickness and choose **Apply variables**. Leave every other parameter fixed.
2. In **Optimize**, set the lower and upper limits to 88 and 101 mm. Select **Weighted operands**. Keep one operand, **Polychromatic RMS**, with **All fields**, **All colours**, a target of 0 mm and weight 1.
3. Choose **Active-set** and **Quick**. In **Ray sampling**, use 2,000 rays per bundle for Quick and 20,000 for Full resolution. Choose **Check rays** and inspect pupil coverage before proceeding.
4. Select **Run optimization**. The trial gap is approximately 94.47 mm, consistent with the [through-focus calculation](lens_analysis.md). A zero target minimizes the radius without requiring a zero-radius spot.
5. Choose **Verify** and inspect **Review changes**. The minimum transmission across the six bundles is about 91.6%, with no aperture clipping. Compare RMS radii by field and wavelength before selecting **Keep changes** or **Discard**.

<figure>
<a href="figures/singlet-config.png"><img src="figures/singlet-config.png" alt="S2 image gap selected in the prescription with bounds of 88 and 101 mm and a polychromatic RMS objective" /></a>
<figcaption><span>Active-set optimization of the S2 image gap</span><a href="figures/singlet-config.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Choose variables and bounds

**V** marks a free parameter in the prescription. Enable only adjustments available in the assembly. For example, with a fixed detector, vary an adjustable spacer and hold the final thickness constant. Radii and thicknesses are in mm. Conic constants are dimensionless. Asphere coefficient units depend on the polynomial order.

Each interval must contain its starting value. Radius bounds must have the same sign, and thickness bounds must be nonnegative. The reset control beside a bound restores its automatic value. If a variable reaches a bound, check the mechanical drawing before extending the interval.

## Choose a merit function

**Weighted operands** combines up to 12 targets. Enter target lengths in mm, even when a plot reports µm. For example, 10 µm is 0.010 mm. A weighted target penalizes deviation on either side. To minimize blur, target zero and test the allowable maximum separately.

| Operand | Use |
| --- | --- |
| RMS radius | Reduce geometric spread around each channel's centroid. |
| Polychromatic RMS | Include colour separation at each field by measuring the colours about a shared centroid. |
| RMS OPD | Reduce optical path difference. Convert a wave allowance to length at the wavelength of interest. |
| Centroid X or Y | Hold a field at a specified image coordinate. |
| Effective focal length or Back focal length | Preserve paraxial image scale or focus location while changing shape. |

Specify the field and wavelength for each operand. To preserve image scale while varying surface radii, add an effective focal length target at the primary wavelength.

**Custom expression** accepts arithmetic, `min()`, `max()` and `abs()`. For example, `worst + 0.2 * mean` minimizes the largest monochromatic spot radius plus 20% of the mean radius.

- Spot variables `S1`, `S2` and so on follow **Ray report** order, wavelength varying fastest. Here `S1` means the first spot. `A` through `Z` alias the first 26 spots.
- Spot radii are in µm. The expression uses unit-power spots and includes zero-weight channels in the aggregates. `power` and `coverage` give the minimum transmitted fraction and minimum hit fraction.
- `R1`, `T1` and `track` are in mm. `K1` is the first conic constant and `A4_1` is the fourth-order coefficient on the first surface. Convert lengths to a common unit before combining them with spot radii.

## Check apertures and sampling

For fixed apertures, leave **Allow aperture clipping** off unless the design permits vignetting. When enabled, specify **Min hits (%)** and **Min power (%)** separately. Fresnel losses reduce power without reducing the hit count. **Clipping penalty (mm)** adds a cost to the weighted objective. Missed surfaces and total internal reflections fail the pupil check.

Adaptive apertures require full coverage. Review the diameter changes alongside radii and thicknesses. If the glass must fit a stock barrel, set the actual fixed diameters and verify again.

### Solver and resolution settings

**Active-set** solves each damped step inside the bounds. **Projected** clips a proposed step at the bounds. **Native poll** tests nearby points without derivatives and can help when the worst field changes abruptly.

| Mode | Computation |
| --- | --- |
| Quick | Solve at the Quick ray count. |
| Full resolution | Solve at the Full resolution count. |
| Progressive | Solve at Quick, then refine at Full resolution using the same bounds. Accepting the Quick result during refinement stops the second solve. |

### Trial verification

Run **Verify** even after a Full resolution solve. It compares both prescriptions at the same ray count, checks an independent pupil sample and tests rim rays for strict coverage. Review the stop reason, convergence status, pupil coverage, lost rays and the largest increase in RMS radius. Minimizing an aggregate objective can increase blur at an individual field.

<figure class="capture-dialog">
<a href="figures/singlet-trial.png"><img src="figures/singlet-trial.png" alt="Review changes dialog comparing the 91 mm starting gap with a 94.4686 mm trial gap before verification" /></a>
<figcaption><span>Quick solution before verification</span><a href="figures/singlet-trial.png">Full-size screenshot ↗</a></figcaption>
</figure>

An unverified trial can be accepted directly. Once verification starts, **Keep changes** requires a pass. Discard a failed trial before revising the bounds, pupil or merit function. Compare the verified spot radii and transmission against the design specifications separately.

## Compare temperatures (beta)

Set the assembly reference temperature in °C under **Environment**. Select **Cold / Nominal / Hot** or enter named temperatures with **+ Condition**. Enable **Optimize** to include a condition in the objective and **Verify** to evaluate it during verification. A verification-only condition tests the prescription at a temperature excluded from the objective.

The editor uses a linear model with one set of illustrative coefficients for each class of material. Enter glass, spacer and detector support expansion coefficients in ppm/K and glass dn/dT in units of 10⁻⁶/K. The detector support scales the final air gap. All cases derive from the same reference prescription with no automatic refocus. Replace the defaults with applicable data and check whether a single glass coefficient is adequate for a mixed-glass system.

**Weighted mean** applies the condition weights to the complete merit at each temperature. **Worst case** minimizes the largest case score and ignores weight magnitudes. After applying the settings, use **Analysis → Thermal → Trace conditions** to compare the verification temperatures. During trial review, inspect the worst RMS at each temperature and identify the field and wavelength behind any increase.

## Test manufacturing errors (beta)

Accept or discard the optimization trial before opening **Tolerance**. Review the verification temperatures. For the singlet, use an image gap error of ±0.05 mm.

1. In **Manufacturing errors** select the parameter and choose **Add**. Enter the positive half-width. Lengths are in mm, tilt in degrees and index error in Δn. The aperture error applies to the **semi-diameter**. Decentre and tilt are available after the stop.
2. Set **Max RMS (µm)** and **Min transmission (%)** to the actual acceptance limits. Check the nominal design first. Every field and wavelength must satisfy both limits at every verification temperature.
3. Choose **Sensitivity** and **Run study**. Each trial applies one error at its positive or negative limit. The limiting field and wavelength identify the affected channel. The pass count refers to tested extremes and cannot estimate production yield.
4. Choose **Monte Carlo**, set **Trials** and **Seed** and run again. Each assembly receives independent uniform errors within the specified intervals. The same assembly is traced at every verification temperature. Repeat at Full resolution to check sensitivity to pupil sampling.
5. If focus can be adjusted during assembly, enable **Allow shared image refocus**. Enter the available travel in either direction, the adjustment step in mm and the maximum evaluation count. One adjustment must serve every temperature for that assembly.

Compare **As built** with **After shared refocus**. Check how many assemblies were recovered, how often travel reached the limit and how many geometries were invalid. Use **All conditions** for the fraction passing across the full temperature range. Averaging the individual temperature yields can hide failures on different assemblies.

Report the trial count, seed, error distributions, acceptance limits and permitted focus adjustment with the yield estimate. The 95% Wilson interval describes finite Monte Carlo sampling. Correlated machining errors, uncertain material data and departures from the thermal model require separate assessment.
