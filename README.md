# OptoMech

**OptoMech is open-source, AI-native software for optical system design, simulation and optimization.**
It combines non-sequential 3D ray tracing, Gaussian beam propagation, PSF and MTF analysis,
polarization tracking and optomechanical CAD.

Describe a free-space optical system in YAML or Python. The C++ engine traces light through branching
paths and identifies the mount or post that clips a beam. You can track polarization with Jones vectors,
predict interference and fibre coupling, and optimize component positions against detector targets.

Use the Python API or command line, or [connect an AI agent to the MCP server](docs/commands.md#mcp)
to search the parts catalog, trace and optimize a design, and generate a bill of materials.
The CAD tools check mechanical clearances and export STEP assemblies.
[Thermal studies](docs/thermal.md) track how glass, housings and spacers change focus and pointing
across temperatures and estimate the fraction of assemblies that meet every requirement.

<p align="center">
  <img src="examples/showcase/images/confocal_spectrometer_schematic.png" width="49%" alt="Schematic of the excitation and collection paths through the confocal microscope and spectrometer">
  <img src="examples/showcase/images/confocal_spectrometer_iso.png" width="49%" alt="The same optical paths in 3D with the optics mounted on a breadboard">
</p>

*The [confocal microscope and spectrometer](examples/showcase/confocal_spectrometer.yaml) in schematic and 3D views.
The green beam illuminates the sample. The collection arm sends five wavelengths through a pinhole and onto a
grating.*

Use Thorlabs part numbers, Edmund Optics stock numbers, generated parts or custom prescriptions.
The [materials index](optomech/scene/guide/materials.md) lists glass names and wavelength limits.
Use [lens-library](docs/commands.md#lens-library) to review local Zemax and CODE V collections. In the same YAML file, you can tell the optimizer which components may move, how far and what reading to aim for at a detector. In the [fibre-to-fibre example](examples/fiber_to_fiber.yaml),
the optimizer keeps both lenses fixed and moves the receiving fibre by about 30 µm, raising the predicted
coupling from 41% to over 99% in the paraxial model.

## Developer's Note

When I started working on this project, my initial goal was to simulate my own optical setups including the mechanical constraints due to mounts and layout. Commercial solvers could already do what I wanted, but they were cumbersome to use for this purpose, especially when interfacing with AI agents. This is why I wanted to build a minimal tool. You can see that it grew beyond this scope and I believe this has potential to be useful for many people that can't justify investing in commercial tools but would nevertheless like to perform optomechanical simulations or prefer a more scriptable alternative that includes mechanical hardware as well as the optics. 

The initial release might have rough patches; I plan to polish the interface and user experience in later updates. Feedback, bug reports and suggestions are more than welcome and I would appreciate it a lot.

I'm also working on benchmarking AI models on optical design and designing RL environments around this project. If you're interested in either of those I would be happy to hear from you.

All the code was written by various AI agents including Claude, ChatGPT and Gemini. I directed the development, reviewed the implementation and am responsible for the resulting software. I've also tried to keep the codebase modular, maintainable and economical in its use of context when working with coding agents.

## Installation

### Command line for agents and scripts

Use **OptoMech CLI** for optical design. Extract the archive for your platform, keep
the folder together and put its `bin` directory on your PATH. Run `optomech.exe` on Windows.
The first command below traces a bench. The second solves a lens prescription.

```sh
optomech trace examples/clipped_beam.yaml
optomech sequential examples/sequential/pair.yaml --optimize solved.yaml
```

Hardware blocks light during tracing. Add `--collisions` for approximate overlaps.
For exact solid checks use `--cad` with the CAD package. Unchecked collisions appear as
`null`. Use `optomech detectors FILE` for compact readings or `optomech view FILE` to inspect the layout.

The [CLI packages](docs/native-backend.md#complete-standalone-cli) use the same command.
Choose **Tools** to add the editor, MCP, PNG and diffraction. Choose **CAD** to include
all of those plus solid checks and STEP export. No Python installation is required.

### Desktop editor with CAD

Open the **Download OptoMech** page. It selects a launcher for your platform
or asks you to choose if the browser hides the processor type. Extract the archive
on macOS or Linux and open **OptoMech**. On Windows open **OptoMech.exe**.

Keep the launcher. On first use it downloads and verifies the native ray tracer,
Python runtime and CAD tools. Subsequent launches use the installed copy offline
and check for updates in the background. When **Update ready** appears, save your
edits, quit OptoMech and reopen the same launcher to use the new build.
Your designs live in `~/OptoMech`. Use **Quit OptoMech** in the browser to stop
the workspace server.

The [release instructions](docs/native-launcher.md) include a local preview.
The public download page and signed releases are pending.

### One HTML file for all platforms

Double-click **OptoMech.html** in a modern browser. The same file runs offline on
macOS, Windows and Linux. It bundles the editor, catalog and ray tracer with a
WebAssembly runtime. No installation or local server is needed.

**Save** keeps designs in browser storage when available. Use **Export YAML** to
keep a durable copy before moving the HTML file, switching browsers or clearing
site data. Use **Import YAML** to reopen that copy. The browser runs the C++ tracing
kernels in a single WebAssembly worker. Large scenes are slower, hardware uses
approximate shapes, and solid CAD checks and PNG beam rendering require the desktop editor.

Developers can build the file with `uv run scripts/web/build.py`. The first build
downloads the runtime and cross-compilation tools. Share only `dist/OptoMech.html`.

### Install from source

The [OptoMech tutorials](https://e-yzc.github.io/OptoMech/) include downloadable scenes for
beam clipping, mirror tilt, fibre coupling and Michelson alignment.

Download or clone this repository and install [uv](https://docs.astral.sh/uv/).
A checkout also needs a C++17 compiler. Use Xcode Command Line Tools on macOS,
Visual Studio Build Tools with Desktop development with C++ on Windows, or GCC with OpenMP
on Linux. From the repository root, run

```bash
uv sync --locked
```

OptoMech uses Python 3.12 or newer. The standard installation includes CAD for checking clearances
and exporting STEP files. The [lighter installation](docs/commands.md#lightweight-installation-and-python)
supports approximate checks with `--collisions`.

### Open the design workspace

For development, open `Launch_OptoMech.py` with Python or double-click `OptoMech.command`
on macOS. From a terminal in the repository, run

```bash
uv run optomech gui
```

The workspace opens in your browser. Home has two starting points.

- **Bench Builder** starts with a laser. Choose **Focusing lens and camera** or **Browse examples** for a working setup.
- **Lens Design** opens a blank sequential prescription. Add a singlet, a cemented doublet or individual surfaces.
  Use **Fields & λ** for the field angles and wavelengths, then choose **Analysis**, **Optimize** or **Tolerance**.

Switch editors in the top bar to return to the last open design of that type. If none is open,
the switch starts a new design. Use the tabs for individual files and **Home** to open another.
An open tab keeps its edits, view and undo history. Switching editors does not convert a bench into a prescription.
Save writes the prescription, solver, weighted operands, custom expression, variable bounds, pupil limits
and ray counts to YAML. It also saves tolerance errors, limits, refocus settings, sampling and the Monte Carlo seed.
Recalculate study results after reopening. Download YAML includes the same settings. Keep the leading OptoMech comments
when editing the file externally. They carry the editor settings and leave the command-line solver unchanged.
Keep or discard a trial before saving.

**Environment** defines the assembly reference and operating temperatures in °C. The
**Cold / Nominal / Hot** preset optimizes the two extremes with equal weights and verifies
all three. Adjust the weights or choose worst case. Every candidate uses one reference
prescription and a shared set of clear apertures. The linear glass, spacer and detector
coefficients are illustrative. Enter values for your materials and operating range.
Glass dn/dT adds a uniform offset to the dispersive index. The detector gap expands
relative to the final face. This model assumes uniform temperature and fixed focus.

Select a temperature under **Condition** to inspect the section and results. The prescription
table stays at the reference temperature. **Thermal → Trace conditions** compares the
verification cases. **Tolerance** applies the same manufacturing errors to each case.
Combined yield counts assemblies that pass all selected verification cases. Optional
refocus uses one shared adjustment per assembly. Save retains the environment in editor
metadata. For native CLI thermal studies see [Thermal analysis](docs/thermal.md).

In **Bench Builder**, the **Tolerance** dock runs a saved YAML study or a temporary
detector displacement study against saved geometry. A saved thermal model supplies its
own conditions. The ordinary bench view shows the reference geometry. Temporary detector
settings are local to the dock and do not modify the scene.

Drop YAML on Home or choose **Import YAML** in either creation dialog to work on a copy.
The lens editor accepts its own centered, collimated `sequential-surfaces` files with one explicit stop.
Empty prescriptions use `lens-draft` until the first surface is saved.
Select a numeric or medium cell and type to replace its value. F2 edits the current value.
Enter, Tab and arrow keys commit and retrace. Escape cancels. **Medium after** suggests catalog
matches as you type. Click a match or use ↑/↓ and Enter. A numeric index or Air also works.
Delete clears the cell for editing. Use **Delete surface** to remove a row. **Keys** lists shortcuts.
**Hide section** gives the table more room. Drag the vertical divider to resize the desktop panel. Double-click to reset it.
Use **Refocus** to adjust only the last image gap for weighted RMS focus at the assembly reference.
**Verify** beside the ray count checks the pupil at verification sampling. Click the result for details.

The Type column offers Plane, Sphere, Conic and Even asphere. Sphere and Conic start at a positive
radius of at least 50 mm when switching from Plane. Conic starts at K = −1. Choosing Plane clears
the radius and conic variables. Even asphere adds A2 through A16 to the current base profile.
Use **…** beside its type to reopen coefficients. Adaptive apertures also work on even aspheres.
For a previously fixed design, choose **Apertures… → All adaptive → Apply**.
Use **Optimize → + Variables** to select parameters, including asphere coefficients, then set their limits.
Press **V** on a radius, thickness or conic cell to toggle it directly. In a custom merit function
`A4_1` denotes A4 on S1. After **Keep changes**, automatic limits move with the accepted value.
Each manually edited limit stays fixed. Click **Manual ↺** below a limit to restore its automatic range.

Choose **Quick**, **Progressive** or **Full resolution** above **Run optimization**.
Click the ray count beside Run or open **Ray sampling** to set the Quick and Full resolution
counts per field and wavelength. Full resolution is the default. Progressive starts with Quick
and refines that result at full resolution with the original bounds. You can keep the Quick
result while refinement runs. The reported solver time excludes preview and verification.

**Verify** is optional. It retraces the draft and trial at full resolution and checks the
trial pupil with independent samples at the reference and selected temperatures. Once requested,
these checks must pass before you can keep the trial. **Retry verification** repeats a failed request.

For weighted mean optimization across temperatures, Active-set and Projected combine the
residuals and derivatives from each condition using the specified weights. Hover over the joint
evaluation count to see individual condition evaluations and numerical derivative probes.
Custom expressions use analytical derivatives where available. Clipping, coverage and ambiguous
ties can require numerical differences. Poll and worst-case temperature searches compare scalar scores.

New clear apertures follow the beam footprint. **+ Surface** inherits the surrounding medium.
Use **Insert rows…** to type radius, thickness and medium columns. Pasting tab-separated cells
directly into the prescription opens the same sheet for review.
Blank cells default to a plane, 5 mm and Air. Consecutive glass rows form a cemented group.
Press Ctrl+Enter or Cmd+Enter to insert the block. Undo removes it in one step.
Each design’s **⋯** menu lets you rename, duplicate, export or delete it.

In **Bench Builder**, use **+ Add → Component** to place a catalog optic and **+ Add → Source** to add a beam.
Select an optic and choose **Mount & posts** to add its hardware. Drag or rotate a part to see
the beam follow it in the schematic and 3D. The trace refines when you pause. Open **Analysis → Beam profile**
on a monitor or detector to watch throughput and the beam change as you drag parts.
Press Ctrl/Cmd+S to save and trace. Press **?** for more commands.

Designs live in `~/OptoMech` as ordinary YAML files. To edit existing files directly, use
`uv run optomech gui --workspace PATH` with the folder containing them. Leave the launcher running
while you work. Ctrl+C stops the workspace.

### Working with an AI agent

If your agent can run commands in this directory, try asking it a question about the
[clipped beam example](examples/clipped_beam.yaml).

> Only about 42% of the light reaches the screen in `examples/clipped_beam.yaml`.
> The mirror is well above the beam. Why does it show up in the loss report?

You can check the answer with `uv run optomech trace examples/clipped_beam.yaml`.
Look up the part number under `blocked` for `high_mirror`. It belongs to the post.

For work outside this repository, you can copy the [OptoMech skill](skills/optomech)
into your agent's skills folder, including the example in `assets/`.
You can also [connect the agent to the MCP server](docs/commands.md#mcp).

## Try the beam expander

From **Home**, import [beam_expander.yaml](examples/beam_expander.yaml) and name the copy `bench`.
Alternatively, copy the file to `bench.yaml` and run `uv run optomech view bench.yaml` for the
single-file viewer at [localhost:8765](http://localhost:8765).

Start in **Schematic** view. Follow the beam through the
two lenses that double its diameter. Mirror `M1` turns the beam towards a beamsplitter, which sends
light to two cameras.

In the **Scene** tab, expand **Detector results**. Both spots should be near the centre.
Switch to **Iso** and enable **Component labels** in **Layers**. Select `M1` on the canvas
or under **Optics** in **Scene**. Open **Properties** and
scroll to **Detector measurements** in **Analysis** to see both camera readings alongside the mirror angle.

![Beam expander in Iso view with M1 at 135° yaw and both camera centroids visible](examples/showcase/images/beam_expander_3d.png)

In **Properties**, change **Yaw** from 135° to 135.1° and press Enter to finish typing.
Watch the spot centroids move in opposite directions under **Detector measurements** in **Analysis**.
Switch to **3D** to inspect the same mirror on the bench. Use **Fit** to see the entire bench again.

**Save** writes all pending component edits to `bench.yaml`. Before saving, **Undo** reverses the last
edit in the preview. Immediately after saving, **Undo** restores the previous file. Hover over **Undo**
or **Redo** to check what will change. You can also edit the YAML externally and the viewer will reload it.

To inspect a crowded assembly, select an optic and turn on **Isolate selection** in **Layers**.
Clear **Mounts and supports** to see the optic by itself. These display options leave the ray trace
and collision checks unchanged. To remove hardware from the design, use **Edit hardware** in
**Properties**. Review the proposed removals and any pending component edits before clicking **Apply**.

### Position and align components

An optic and its support move together. Shift-click to cycle through overlapping objects.
Drag components in **Top**, **Side** or **Schematic**. In **3D** and **Iso**, drag to orbit
and use the Move handle for axis-constrained motion. Press **M** for exact offsets. To move
along a ray, pick its segment before selecting the optic. With the bench focused, **R** turns
the selection 45° in the current plane. In 3D and Iso, **R** rotates yaw, **T** pitch and **Y**
roll where the optic has an editable axial setting. Each turn is one undoable draft edit.

The viewer opens in schematic view. While dragging, **F** and **F′** mark a lens's
front and rear paraxial foci at the first source wavelength. With **Snap** on,
bring a component center to a focus or bring two lens foci together. The matching
markers turn gold. Hold Alt to bypass snapping. For a telescope, align the lens
axes and bring the first lens's F′ to the second lens's F. Snapping preserves
the hidden coordinate and any axis constraints.

In **Add → Component**, click a focal marker or its label to place the new
component there. For a catalog lens, choose **Front focus (F)** or **Rear
focus (F′)** to align that focus with the clicked marker. The preview uses
the placement angles and the lens prescription at the first source wavelength.

Select a mounted optic and open **Fine tune**
in the viewer. Drag a slider or enter an exact reading. The base and holder
stay fixed while the post, plate or carriage moves within its available travel.
See [Adjusting installed optics](docs/installed-adjustments.md) for limits and assumptions.

In **Auto-target**, choose an incoming ray and a motion. Center an optic
on the beam, align its axis, or aim through a mirror, splitter, grating, prism or lens
at a component center or point. Choose the outgoing port for a splitter. Preview the
alignment and inspect the whole beam and clearances before saving.

In **Optimizer**, choose **Adjust mounts** to vary installed settings or **Move assemblies**
to change the layout. Select parts, tick the motions to vary and click
**Optimize**. Check the goal and use **Advanced** to adjust travel bounds. Review convergence
and target status before accepting the draft or reverting it. **Save** writes the accepted
placement along with other pending edits.

### Measure the shift

From the repository root, use your saved design's path. These examples assume the default workspace.
If you used the single-file viewer, substitute `bench.yaml` for the workspace path.
The command prints a report and saves top and side views to `bench.png`.

```bash
uv run optomech trace "$HOME/OptoMech/bench.yaml" --png bench.png
```

Under `detectors`, `centroid_mm` gives each spot's position relative to the centre of its camera.
To calculate the horizontal shift, run `uv run python` and paste the following code.

```python
from pathlib import Path
from optomech import load_scene, trace_report

before = trace_report(load_scene("examples/beam_expander.yaml"))["detectors"]
after = trace_report(load_scene(Path.home() / "OptoMech" / "bench.yaml"))["detectors"]

for camera in before:
    dx = after[camera]["centroid_mm"][0] - before[camera]["centroid_mm"][0]
    print(f"{camera}: {dx:+.1f} mm")
```

Turning the mirror by a tenth of a degree moves each spot by about **0.7 mm**. The extra reflection
in one arm reverses the horizontal shift on that camera. Type `exit()` to return to the terminal.

## Align an interferometer

How far would you have to move a mirror to turn a bright fringe dark? In the
[Michelson example](examples/michelson.yaml), the two beams return to the camera in phase.
The scene's [`optimize` block](optomech/scene/guide/optimize.md) lets the solver move one mirror
to minimise the power at the camera. The solver saves the adjusted bench as `dark.yaml`.

```bash
uv run optomech trace examples/michelson.yaml
uv run optomech optimize examples/michelson.yaml -o dark.yaml
uv run optomech trace dark.yaml
```

Compare `detectors.cam` in the two trace reports. Moving the mirror about **160 nm** changes the
round-trip distance by half a wavelength. The returning fields now nearly cancel.

| Fraction of input power | Equal arms | After alignment |
| --- | ---: | ---: |
| Camera port (`wave.port_power`) | 87% | Nearly zero |
| Sum of ray powers (`power`) | 44% | 44% |

Use `wave.port_power` for interference measurements. The geometric sum ignores the phase difference
between the arms.

## Design your own bench

Start with a similar [example](examples) and edit a copy. Run `uv run optomech catalog` to browse
optics and mounts by part number. In a [scene file](optomech/scene/SCENE.md), lengths are in
millimetres, wavelengths in nanometres and angles in degrees. The height above the breadboard is `z`.

| What would you like to try? | Starting point |
| --- | --- |
| Find the mount or post clipping a beam | [Clipped beam](examples/clipped_beam.yaml) |
| Calculate the power and beam diameter after a graded filter | [Gaussian soft aperture](examples/soft_aperture.yaml) |
| Maximise coupling into a single-mode fibre | [Fibre to fibre](examples/fiber_to_fiber.yaml) |
| Centre a spot and correct defocus together | [Fibre-coupled confocal](examples/fiber_confocal_draft.yaml) |
| See how laser linewidth affects fringe visibility | [Michelson with finite linewidth](examples/michelson_linewidth.yaml) |
| Separate emission lines on a camera | [Confocal spectrometer](examples/showcase/confocal_spectrometer.yaml) |
| Trace and exchange sequential surfaces with Zemax, CODE V or Optiland | [Cemented doublet](examples/sequential/doublet.yaml) · [Import and export](optomech/scene/guide/sequential.md#exchange-a-fixed-optical-system) |
| Aim, optimize and image a cemented objective | [Doublet with bounded variables](examples/sequential/optimize_doublet.yaml) · [Surface optimization](docs/surface-optimization.md) |
| Trace a lens prescription in surface order or convert it to a bench | [BK7 singlet](examples/sequential/singlet.yaml) · [Sequential tracing](optomech/scene/guide/sequential.md) |
| Process detector hits in batches | [Streaming geometric rays](docs/commands.md#stream) |

![Simulated point spread function at 588 nm and contrast transfer curves at 486, 588 and 656 nm](examples/showcase/images/singlet_imaging.png)

*The BK7 singlet spreads light from a single point into a spot surrounded by faint rings.
At the same image plane, the lens preserves much less contrast in fine detail under blue light than under yellow or red light.*

### Follow diffraction through a bench

All the rays at an ideal focus can fit through a pinhole that clips the diffraction spot.
Use [physical optics](docs/commands.md#physical) to calculate how much light gets through each
stop, how the fields combine at an interferometer port and how much power enters a single-mode
fibre. The standard installation includes this solver.

```sh
uv run optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --png spot.png
```

In this example a Gaussian filter transmits 60.31% of the incident power. The beam at the camera
is 1.585 mm across. Read `path` for the power at each optic and `d4sigma_mm` for the two beam diameters.
Repeat with `--samples 1024` to check the grid resolution.

For a fibre relay, the solver can sample the lens pupils and the receiving mode on separate grids.
In the viewer, select **Physical optics** in the monitor panel and check the full profile before
judging alignment. To run the [mounted asphere example](docs/validation.md#fibre-relay) from the shell, use

```sh
uv run optomech physical examples/fiber_to_fiber.yaml fiber_out --source fiber_in
```

### Check your results

Read the diagnostics in the trace report. Repeat the trace with more rays (for example,
`uv run optomech trace bench.yaml --rays 3000`) to see how sensitive your results are to sampling.

If an aperture clips a beam going into a fibre, compare the paraxial and field estimates of
[coupling efficiency](optomech/scene/guide/report.md). Check `fiber.model` first. The report can
switch to the field estimate when the paraxial approximation is poor, while the optimizer keeps
the model you chose.

### Check the hardware

Look under **Hardware review** in the viewer's **Scene** tab for unmounted optics and placeholder holders.
For more detailed geometry, [download the vendor STEP files](docs/commands.md#fetch) before exporting.
The exporter uses cached files automatically. To use them for collision checks in `trace`, add `--vendor-bodies`.

Use `bom` to list the parts you'll need and `step` to export the assembly for inspection in CAD.

```bash
uv run optomech bom bench.yaml
uv run optomech step bench.yaml -o bench.step
```

Open `bench.step` in your CAD software to check clearances. Before ordering, replace Generic parts
with real components and verify the dimensions and optical specifications against current vendor data.
Generic prices are illustrative.

## Further reading

- [Scene format](optomech/scene/SCENE.md) and [parts catalog](docs/catalog-schema.md)
- [Command reference](docs/commands.md) and [detector readings](optomech/scene/guide/report.md)
- [Model limits](docs/known-limits.md) and [known issues](docs/known-issues.md)
- [Numerical validation](docs/validation.md), [physics tests](tests/physics) and [comparisons with Optiland](tests/verification)
- [Building and testing the C++ engine](docs/native-backend.md)
- [Working with an agent](AGENTS.md) and [MCP setup](docs/commands.md#mcp)

Please report bugs and feature requests in the repository's issue tracker.
OptoMech is distributed under the [MIT licence](LICENSE).
