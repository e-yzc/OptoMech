# OptoMech wiki

To move a mirror and watch a spot cross a camera, open [Bench Builder](bench.md). To change the curvature of a lens and compare image quality across the field, open [Lens Design](lens.md).

## Run a scene

With Git, [uv](https://docs.astral.sh/uv/) and a [C++17 compiler](https://github.com/e-yzc/OptoMech/blob/main/docs/native-backend.md) installed, run these commands in a terminal.

```sh
git clone https://github.com/e-yzc/OptoMech.git
cd OptoMech
uv sync --locked
uv run optomech gui --workspace examples/showcase
```

The workspace opens in your browser. On **Home**, open either file below. This command opens the example directory directly, so make a copy before saving changes. For your own designs, run `uv run optomech gui` to use your saved home directory (initially `~/OptoMech`).

### Bench Builder

Open `confocal_spectrometer.yaml`. In **3D**, follow the green beam to the sample. Select **spectrum** in **Beam Profile** to see the five lines. The [confocal experiment](confocal_spectrometer.md) shows how to predict their spacing from the grating angle.

- [Place optics and supports](bench.md), switch views and measure distances.
- [Read detector results](bench_analysis.md) and check what blocks a beam.
- [Optimize alignment](bench_optimize.md) and test sensitivity to assembly errors.

### Lens Design

Open `cooke_triplet.yaml`. In **Analysis → Spots**, compare the three rows at 650 nm. In the [Cooke triplet experiment](triplet.md) you can check how far the best image plane lies from the paraxial focus.

- [Enter a prescription](lens.md) and set fields, wavelengths and apertures.
- [Compare focus and diffraction](lens_analysis.md) and inspect individual rays.
- [Optimize a lens](lens_optimize.md) and check tolerances. Thermal analysis and tolerancing are in beta.

Switch editors in the top bar to return to your last design of each kind. Each tab keeps its own view, edits and undo history. The two file formats describe different systems. Switching tabs leaves each file in its original format.

## Choose an installation

The checkout uses Python 3.12 or newer and includes CAD by default. In the articles, replace `optomech` with `uv run optomech` when running from source. Commands that use `examples/` assume the repository root.

- **Desktop**. Open the OptoMech launcher and keep it for future launches. The [launcher guide](https://github.com/e-yzc/OptoMech/blob/main/docs/native-launcher.md) covers installation and updates.
- **Offline HTML**. Open `OptoMech.html` in a browser. **Save** uses browser storage. Use **Export YAML** before moving the file or clearing data, then **Import YAML** to reopen the design. Hardware checks use approximate shapes. Use the desktop edition for solid checks.
- **Standalone CLI**. Extract the [package](https://github.com/e-yzc/OptoMech/blob/main/docs/native-backend.md#complete-standalone-cli) and keep its directory together. Run `bin/optomech` (`bin/optomech.exe` on Windows) or add the bin directory to your path. Use Tools for the editor, MCP, PNG, diffraction and surface prescriptions, or CAD for solid checks and STEP as well.

## Work from a script

Use the [bench CLI](workflows.md) to find missing light and check hardware. For a series of placements, [prepare the scene once in Python](python.md). For ordered lenses, [trace and refocus a prescription](sequential.md). An [agent with MCP](agents.md) can search the catalog and run a trace from the same bench file.

## Check a prediction

Try a [mirror tilt](beam_expander.md), identify a [clipping post](clipped_beam.md), maximize [fibre coupling](fiber_to_fiber.md), or find a [dark fringe](michelson.md). The [CAD experiment](cad_bom.md) accounts for each body in a STEP assembly. See [numerical validation](../validation.md) for comparisons with hand calculations and independent traces.
