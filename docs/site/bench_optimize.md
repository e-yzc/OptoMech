# Bench alignment and tolerance studies

**Optimizer** varies component positions and mount adjustments to meet detector targets. It accepts a draft layout. **Tolerance** applies assembly errors to the saved bench with alignment fixed. Tolerancing and thermal analysis are in beta.

## Minimize the RMS radius at a camera

1. On **Home**, choose **Bench Builder** and **Focusing lens and camera**. The lens `L1` and `Camera` are 100 mm apart along X.
2. Inspect the camera in [Beam Profile](bench_analysis.md). Record the geometric RMS radius and power. Choose **Use as goal**, or open **Optimizer** and choose **Camera · Minimize RMS radius**.
3. Under **Motion**, choose **Move assemblies**. Select `Camera` and enable **X**. The camera position along the optical axis should be the only active variable.
4. In **Limits**, enter the available travel, for example ±5 mm. Select **Optimize**.
5. In **Analysis**, compare the trial radius, throughput and centroid with their saved values. The RMS radius is measured about the centroid and does not constrain its position on the sensor.
6. Inspect **Motion changes**. Choose **Keep changes** to make the trial one undoable draft edit, then **Save** to write the placement. **Discard** returns to your starting draft. Editing that draft while the trial is open also cancels the trial.

<figure>
<a href="figures/focus-controls.png"><img src="figures/focus-controls.png" alt="Camera X translation enabled with a travel limit of 5 mm in each direction" /></a>
<figcaption><span>Camera focus settings for ±5 mm travel</span><a href="figures/focus-controls.png">Full-size screenshot ↗</a></figcaption>
</figure>

The quick goal minimizes geometric spot size at the plane. If you need a minimum throughput, a specific centroid or fibre coupling, set those requirements in the scene's `optimize` block and choose **Scene targets**. The [fibre alignment example](fiber_to_fiber.md) keeps both lenses fixed and moves only the receiving fibre.

## Motion types and travel limits

| Motion | When to use it |
| --- | --- |
| **Move assemblies** | Find a layout by moving optics with their supports. Choose a world axis, **Along axis** for motion along the component axis, or an available rotation such as yaw or pitch. |
| **Adjust mounts** | Align hardware already on the bench. Available adjustments depend on the installed mount. They can include tip, tilt, post lift, post rotation, transverse, vertical, axial or roll adjustment. |

Select a component and enable each motion to include in the optimization. **Also active** lists motions retained from other components. Review the active count and any grouped variables. Components assigned to a single scene variable move together. Locked components must be unlocked in [Bench Builder](bench.md) before optimization.

**Limits** shows a symmetric range or separate **Min** and **Max** values. New layout variables usually start at ±10 mm or ±5°. Known post travel or tilt limits can change these defaults. Scene variables retain their configured limits. Verify that you can make the proposed adjustment with the available hardware.

**Clear active** removes all selected motions. **Advanced** contains **Reset settings** and **Max iterations**. The iteration limit defaults to 40 and accepts 1 to 200. If the solution reaches a travel limit, investigate that limit before increasing the iteration count.

## Solver status and constraint margins

| Status | Interpretation |
| --- | --- |
| **Valid** or **Trace valid** | The chosen placement produced a usable optical evaluation. Check the ray paths and detector coverage. |
| **Feasible** | The placement satisfied the specified constraints. Inspect the margin at each limit. |
| **Converged** | The solver met its stopping criterion. Another starting layout can give a different solution. |
| **Targets met** | The target readings fall within their stated tolerances. Inspect each start and end value. |

<figure>
<a href="figures/focus-merit.png"><img src="figures/focus-merit.png" alt="Trial preview with a converged RMS radius objective and camera X displacement of −0.59782 mm" /></a>
<figcaption><span>Camera displacement along X after optimization</span><a href="figures/focus-merit.png">Full-size screenshot ↗</a></figcaption>
</figure>

The editor rejects invalid or infeasible placements. A feasible placement can miss a target. Compare the initial and final objective values and inspect the trial history when available. A variable at its bound has no remaining travel in that direction.

If the Jacobian rank is below the number of variables, the readings cannot distinguish all motions locally. For example, translating both the lens and the camera along a collimated beam may preserve their separation. Fix one or add an independent measurement. Treat estimated travel within tolerance as a local guide. Check combinations of errors in a separate study.

After saving, retrace with more rays, inspect **Issues** and verify [mechanical clearances](cad_bom.md). For custom objectives and several configurations, see the [Python workflows](python.md).

## Test detector placement (beta)

Save or discard pending edits and close any optimizer trial. Open **Tolerance** on the focusing example.

1. Under **Errors**, choose **Detector shift** and select `Camera`.
2. Choose **Y** under **World shift**. This is transverse to the beam. Enter 0.05 for **± shift (mm)** and 0.1 for **Max centroid shift (mm)**. Leave **Environment** at **No thermal model**.
3. Choose **Sensitivity** and **Run study**. A sensor displacement of ±0.05 mm produces an equal and opposite centroid shift in sensor coordinates when the same rays reach the sensor. Both trials satisfy the 0.1 mm limit.
4. Set the centroid shift limit to 0.02 mm and repeat the study. Both extremes fail and the zero-error assembly passes. **Errors and requirement failures** lists the violated limit.

**Sensitivity** tests one error at a time in both directions. For a combined study choose **Monte Carlo**, set **Trials** and **Seed**, and rerun. Record the seed, sample count, error distributions and requirements alongside the result. This panel leaves the scene unchanged and resets its settings when the scene changes. To keep a study with the design, define `tolerancing` in YAML and choose **Saved YAML study**.

## Thermal expansion of supports (beta)

For a temporary detector shift on a bench without a thermal model, choose **Al 6061-T6 support**, **Invar 36 support** or **304 stainless support**. Enter the support length in mm and cold, reference and hot temperatures in °C. The support extends from a fixed datum along the positive world axis you chose. Check that the direction matches the physical support. A bench with a thermal model uses its saved temperatures.

For an example with several supports, import [housing.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/thermal/housing.yaml). Choose **Saved YAML study** and **Sensitivity**. The mirror sits 100 mm from the camera. The study tilts it by ±0.05° and limits centroid displacement to 0.1 mm.

| Condition | Extremes passed | Interpretation |
| --- | ---: | --- |
| Room, 293.15 K | 0 / 2 | Reflection doubles the tilt. The spot moves about 100 mm × tan(0.1°), or 0.175 mm. |
| Nitrogen, 77 K | 1 / 2 | Differential contraction nearly cancels one tilt and adds to the other. |
| All conditions | 0 / 2 | Neither tilt satisfies the requirement at both temperatures. |

Check **Zero-error assembly** separately. Even with no tilt error, cooling displaces the centroid by about 0.175 mm, enough to fail. Run `optomech tolerance examples/thermal/housing.yaml` to inspect the individual readings.

For Monte Carlo, each simulated assembly keeps the same errors across temperatures. **All conditions** counts an assembly only if it passes every condition. The reported yield estimates a passing fraction under those model assumptions and fixed alignment. Its relevance to production depends on measured error distributions, realistic supports and the actual alignment procedure.
