# Bench Builder

Use Bench Builder to place optics on a table and follow light through a free-space layout. A single scene can have several sources, split paths and detectors. Switch between **Schematic** and **3D** while you work. Both views edit the same geometry.

## Follow a beam through the confocal microscope

1. On **Home**, choose **Bench Builder** and **Browse examples**. Pick **Confocal microscope** and name your copy. You can also use **Import YAML** with [confocal_spectrometer.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/showcase/confocal_spectrometer.yaml).
2. Press **1** for **Schematic** and **F** to fit the scene. In **Layers**, expand **Sources**. Leave only the laser visible. Follow the 532 nm excitation beam to the sample.
3. Hide the laser and show the emission sources. Follow the return path to the two detectors. The camera images the sample. The grating spreads five wavelengths across the spectrum detector. The example supplies the emitted light as separate sources, so the trace cannot predict fluorescence yield.
4. Press **3** for **3D**. Orbit around the grating to see its orientation and supports. If a mount obscures an optic, turn off **Mounts and supports** in **Layers**.
5. Select `spectrum` in **Scene** and open **Beam Profile**. Use the [measurement guide](bench_analysis.md) to compare the spots. The [confocal walkthrough](confocal_spectrometer.md) explains the optical path and the assumptions behind the model.

For a smaller starting design, choose **Focusing lens and camera**. **Blank bench** starts with a laser. To open a file directly from a checkout, run `uv run optomech edit examples/beam_expander.yaml`. Make a copy first if you want to preserve the original.

## Find and select components

Use **Scene** to locate a component by name when several parts overlap. **Ctrl+F** focuses the filter. Use **⌘** in place of **Ctrl** on macOS.

| Action | Control |
| --- | --- |
| Select a component and inspect it | Click to select, double-click for **Properties** |
| Cycle through overlapping parts and rays | Shift-click |
| Add another component to the selection | Ctrl-click |
| Select an area | Drag empty space in Schematic or a plane view. Ctrl-drag adds to the selection |
| Orbit, pan and zoom in 3D | Drag, right-drag and scroll respectively |
| Look straight down an axis | Click a face of the view cube |
| Return to selection mode | Esc |
| Find commands and shortcuts | Press **?** or **Ctrl+Shift+P** |

Drag a dock tab onto another tab bar to join it. Drop it at an edge of a panel to split the space, or float the tab over the bench. For alignment work, keep **Properties** and **Analysis** visible side by side. Use **Reset layout** in the overflow menu to restore the panels.

### Simplify the view

- In **Schematic**, turn off **Real sizes** to give the symbols a common height. Use the aperture marks to judge where the clear opening lies. Check physical clearances in 3D.
- Use **Isolate selection** to inspect one assembly while keeping the rays visible. Hiding a source, optic or support changes the display only. The trace still includes obscuration by hardware.
- In **Ray display**, show chief rays to follow a crowded path or edge rays to check its extent. Compare **Arriving only** with **Stopped + clipped** to investigate losses. A ray that misses an unmounted optic can keep going.
- **Ghost rays** displays the scene's ghosts or traces up to two reflections for this view. To include reflections in a report, configure ghost tracing in the scene or use the [CLI](workflows.md).
- **Reset layers** restores visibility and keeps your source colours.

## Add a source or optic

Choose **Source** (**Ctrl+J**). Select **Collimated** for parallel input, **Point** for a diverging cone or **Gaussian** for a laser beam with a waist. Enter wavelengths in nm. **Rays per wavelength** applies to each wavelength separately. For diffraction from a collimated beam, enable **Trace diffraction and interference** and check the result again with more rays.

Choose **Component** (**Ctrl+I**) to open the catalog. Search by part number, or narrow the results by category, size and coating. **Band includes** takes a wavelength in nm. For lenses, use the EFL limits to restrict the effective focal length in mm. To change an existing optic, select it and choose **Replace…** in **Properties**. Recheck its aperture, focus and mounting afterwards.

Set the position in mm and orientation in degrees. The table lies in the XY plane with its top at Z = 0.

| Component | Position and direction |
| --- | --- |
| Lens | The position lies halfway between the two vertices. The axis runs through the lens. |
| Mirror or beamsplitter | The axis is the surface normal. Check the outgoing ray after rotating the optic. |
| Detector | The position is on the sensor plane. Point the axis along the arriving light. The body extends behind the plane. |

Use **Position from** and **Axial offset** to place a part relative to another. When placing a lens at a focal marker, choose whether its centre, front focus **F** or rear focus **F′** should coincide with the marker. **Add & trace** inserts the component. Use **Keep open** to place several parts.

## Move and align a layout

Drag a part in Schematic or a plane view. Use the axis handles for constrained motion. Press **S** to toggle snapping or **M** for **Move exactly**. To move along a ray, pick its segment before selecting the optic.

- **Arrange** lets you align centres or match heights to the first component you selected. Rotate about **Individual centres** to change pointing in place. A shared pivot at **Selection centre** or **First selected** rotates the positions as well as the axes.
- **Distribute** spaces centres evenly or lets you enter a spacing. Check the gaps between bodies separately.
- **Group** (**Ctrl+G**) keeps a selection together for later moves. **Ctrl+Shift+G** ungroups it. Use **Lock** (**L**) for components that must stay fixed, including during [optimization](bench_optimize.md).
- **Ctrl+D** duplicates the selection. **Ctrl+C** and **Ctrl+V** copy and paste. Check the new names in **Scene** before adding targets.

Try a small edit in the [beam expander](beam_expander.md). Select `M1` and change **Yaw** from 135° to 135.1° in **Properties**. Press Enter, then compare both camera centroids in **Analysis**. A single mirror turn moves the spots in opposite directions.

## Fit mounts to the bench

Select the optics and open **Mounts**, or use **Edit mount** in **Properties**. To find missing supports across the scene, choose **Unmounted components**.

1. Check **Breadboard** and **Preferred hardware vendor**. Set the optics at the intended beam height before choosing posts.
2. Compare the installed and recommended stacks. Inspect the mount, post, holder, base and any thread adapter. Leave a role automatic to let the planner choose it. Lock a part to keep it through a new search. **Omit and lock** leaves that role empty.
3. Check **Reach** and **Travel** against the required height and adjustment. Review the preview, removals, board changes and any pending edits before choosing **Apply**.
4. Inspect **Issues** and the **Parts list** for the saved design. Dismissing a warning only hides it. Use **Restore** to bring dismissed warnings back.

A stack can reach the optical centre and still collide with a neighbouring post. Check unmounted components, source supports and solid clearances before ordering. A priced subtotal covers only the priced items. Check missing prices, placeholder parts and critical dimensions with the vendor. See [CAD and parts lists](cad_bom.md).

In the confocal example, check **Issues** for `grating`. The model uses a 10 mm placeholder block under the GR25-0305. Choose a holder and check its clearance before treating the bench as buildable.

## Save and review changes

**Save** (**Ctrl+S**) writes pending edits and retraces the bench. **Undo** (**Ctrl+Z**) can reverse a draft edit or restore the previous saved state immediately after a save. Hover over **Undo** and **Redo** (**Ctrl+Shift+Z**) to see what will change.

Use **Note** (**N**) to mark a question on the bench. You can also pin a note from a component or ray in **Properties**. In **Notes**, use **Selected only** to review a single assembly and switch between open and resolved notes.

The desktop workspace defaults to `~/OptoMech`. In the offline browser edition, **Save** uses browser storage when available. Use **Export YAML** to keep a file outside the browser and **Import YAML** to reopen it.
