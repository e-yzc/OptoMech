# Enter a prescription in Lens Design

Use **Lens Design** for a centred system with an object at infinity. Light travels from **OBJ** through the numbered surfaces in order to a flat image plane at **IMG**. Each row describes an interface and the space following it. For a folded path with separate sources, mounts and detectors, use [Bench Builder](bench.md).

To explore an existing prescription, open the [Cooke triplet](triplet.md). To learn the table, start with a singlet whose image plane is a few millimetres out of focus.

## Enter a plano-convex singlet

From Home choose **Lens Design**, give the design a name and choose **Create lens**. In an open lens workspace use **Design → New lens…**.

Open **Prescription → Insert rows…** and paste these two tab-separated rows into the first radius cell. The three columns are radius in mm, thickness in mm and medium after the surface.

<pre><code>50&#9;3&#9;N-BK7
Plane&#9;91&#9;Air</code></pre>

1. Choose **Insert rows**. Check that S1 carries the stop marker `*`. To move it, select S1 and choose **Set stop**.
2. In **Fields & λ** set the entrance pupil diameter to 4 mm. Use fields (0°, 0°) and (2°, 0°), wavelengths 486.1, 587.6 and 656.3 nm, and equal weights. Make 587.6 nm primary.
3. In **Apertures…** choose **All fixed** and **Apply**. Enter 8 mm in **Diameter** on both surfaces. These are full clear diameters. The specified entrance pupil admits a 4 mm beam.
4. Check the section. The convex face meets the incoming light, the plane face sits at 3 mm and the image plane at 94 mm from the first vertex. Save with **Ctrl/Cmd+S**.

In [Lens analysis](lens_analysis.md) you can measure the defocus and move the image plane. For a comparison with a bounded solve, keep a copy with the original 91 mm gap.

## Read and edit the table

| Column | Meaning |
| --- | --- |
| Surf. | Number in trace order. An asterisk marks the aperture stop. |
| Interface | The media on either side of this surface. Change **Medium after** to edit the material. |
| Type | Plane, sphere, conic or even asphere. |
| Radius | Signed vertex radius in mm. Positive puts the centre of curvature downstream. In **Insert rows** use `Plane` or `∞` for a flat surface. Zero is invalid. |
| Thickness | Axial distance in mm to the next vertex. On the last surface this is the image gap. |
| Medium after | Glass name, Air or a positive constant refractive index. Use a glass with dispersion to study colour. |
| Diameter | Full clear diameter in mm. An A marks an adaptive aperture. |
| Conic | Dimensionless conic constant of the base surface. |
| Vertex X | Axial coordinate in mm, accumulated from the first vertex. |

Two consecutive glass entries give a cemented interface between the glasses. To separate them, enter a rear face with Air after it and set its thickness to the required air gap. A plane with air on both sides can carry a stop in that gap.

Select a cell and type to replace it. **Enter** or **F2** opens the editor, **Esc** cancels and **Tab** advances. Use **+ Surface** to insert after the selection or **Insert rows…** to choose the insertion point. In that dialog **Ctrl/Cmd+Enter** inserts the rows. **Duplicate** copies a surface. **Delete surface** removes its following thickness too, so check the downstream vertex positions. Use **Ctrl/Cmd+Z** to undo.

For an even asphere, open **Coefficients…** and enter the even powers A2 through A16 as needed. Each term adds Aₘ times the radial coordinate to power m to the base sag. With coordinates in mm, A4 has units of mm⁻³. Check units before copying coefficients from a prescription in another length system.

## Set the pupil, fields and wavelengths

**Fields & λ** sets the entrance pupil as seen from object space. The editor aims the incident bundles using the paraxial pupil. Moving the stop can change the beam footprint on every surface ahead of it. Check the outer fields again after a stop change.

Enter distinct X and Y angle pairs in degrees and wavelengths in nm. Each field is traced at each wavelength. Choose a **Primary** wavelength for the first-order reference. Weights are nonnegative and each set needs a positive total. A zero-weight channel still appears in the ray report. After deleting a field or wavelength, check any optimization operands that referred to it.

## Size the clear apertures

Use fixed diameters for known parts. To estimate the glass required around the traced beam, open **Apertures…** and choose **All adaptive** or select individual surfaces. The margin is radial. Adding 0.05 mm on each side increases the fitted diameter by 0.10 mm.

Link adaptive diameters to give each lens or cemented group a common size. Air gaps separate groups. The largest required footprint in the group sets the linked diameter. Matching A numbers identify linked surfaces in the table.

- **Apply** keeps adaptive sizing active through edits and optimization.
- **Fit once** sizes the adaptive apertures and freezes the result. The fit includes pupil rim probes and the selected thermal conditions.
- To type a diameter, change its mode to **Fixed** first.

Inspect edge thickness and the gap to the image plane at the full glass diameter. A narrow bundle can miss a region where two surfaces intersect.

## Navigate and save

Use **Fit** or **F** to recover the full section. Drag the dividers to give the table or analysis more space. Use **View** to hide rays or dimensions. On narrow screens choose **Table** to return to the prescription. **System** summarizes the design, **First order** shows the paraxial solution and **Ray report** lists each traced bundle.

**Design → Open design…** returns to saved workspace designs. **Import YAML…** creates a workspace copy. **Download YAML** exports the current draft. Keep that file when moving between browsers or computers. The editor stores additional settings in YAML comments, so a tool that strips comments can discard sampling, solver, tolerance and environment settings.

For interchange use a [sequential prescription](sequential.md) with one explicit stop and finite clear semi-diameters. Double each YAML semi-diameter to get the table diameter. The editor supports a subset of the sequential format. For a system outside that subset, use the CLI or Python workflow.
