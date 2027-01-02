# OptoMech wiki

OptoMech is open-source software for optical design, ray tracing and optimization. Use Bench Builder to assemble a free-space optical system with real optomechanical components, or use Lens Design to optimize a lens prescription.

Both editors save YAML files you can work with from Python or the command line. The [OptoMech repository on GitHub](https://github.com/e-yzc/OptoMech) includes the source code and the example designs used in this guide.

<figure>
<a href="figures/home.png"><img src="figures/home.png" alt="Home screen with Bench Builder on the left and Lens Design on the right" /></a>
<figcaption><span>Design editors on Home</span><a href="figures/home.png">Full-size screenshot ↗</a></figcaption>
</figure>

## Run a scene

Install Git, [uv](https://docs.astral.sh/uv/) and a [C++17 compiler](https://github.com/e-yzc/OptoMech/blob/main/docs/development/native-backend.md). Then clone the repository and open the example designs.

```sh
git clone https://github.com/e-yzc/OptoMech.git
cd OptoMech
uv sync --locked
uv run optomech gui --workspace examples/showcase
```

The workspace opens in a browser. Select a file on **Home**. **Save** writes directly to the example directory. To work in a separate directory, copy the YAML files there and pass its path to `--workspace`. Without this option, `uv run optomech gui` uses the saved home directory (initially `~/OptoMech`).

### Bench Builder

Open `confocal_spectrometer.yaml` in **3D** to inspect the excitation and collection paths. In **Beam Profile**, select `spectrum` to display the five emission lines. The [confocal spectrometer example](confocal_spectrometer.md) compares their positions with the grating equation.

- [Place optics and supports](bench.md), switch views and measure distances.
- [Compare detector readings](bench_analysis.md) and identify beam obstructions.
- [Optimize alignment](bench_optimize.md) and test sensitivity to assembly errors.

### Lens Design

Open `cooke_triplet.yaml` and select **Analysis → Spots**. Each row represents a field angle and each column a wavelength. The [Cooke triplet example](triplet.md) compares the paraxial focus with the image plane that minimizes polychromatic RMS spot radius.

- [Enter a prescription](lens.md) and set fields, wavelengths and apertures.
- [Compare focus and diffraction](lens_analysis.md) and inspect individual rays.
- [Optimize a lens](lens_optimize.md) and check tolerances. Thermal analysis and tolerancing are in beta.

The editor buttons in the top bar reopen the last bench or lens design. Each tab retains its view, edits and undo history. Switching editors leaves the file format unchanged.

## Installation options

[Download OptoMech or build a single edition](download/index.html)

The checkout uses Python 3.12 or newer and includes CAD by default. In the articles, replace `optomech` with `uv run optomech` when running from source. Commands that use `examples/` assume the repository root.

- **Desktop**. Build the app for your platform and open it from `dist/`. The [desktop guide](https://github.com/e-yzc/OptoMech/blob/main/docs/development/desktop.md) covers build options and workspace controls.
- **Offline HTML**. Open `OptoMech.html` in a browser. **Save** uses browser storage. Use **Export YAML** before moving the file or clearing data, then **Import YAML** to reopen the design. Hardware checks use approximate shapes. Use the desktop edition for solid checks.
- **Standalone CLI**. Extract the [package](https://github.com/e-yzc/OptoMech/blob/main/docs/development/native-backend.md#complete-standalone-cli) and keep its directory together. Run `bin/optomech` (`bin/optomech.exe` on Windows) or add the bin directory to your path. Use Tools for the editor, MCP, PNG, diffraction and surface prescriptions, or CAD for solid checks and STEP as well.

## Command line, Python and MCP

- [Bench CLI](workflows.md) — trace rays, identify obstructions, optimize focus and export a STEP assembly.
- [Python API](python.md) — reuse a prepared scene to compare placements and evaluate tolerances.
- [Sequential lenses](sequential.md) — optimize a prescription, calculate diffraction and convert lens files.
- [AI agents and MCP](agents.md) — configure a local server, search the parts catalog and trace a scene.

## Worked examples

| Example | Calculation |
| --- | --- |
| [Beam clipping](clipped_beam.md) | Power intercepted by a retaining ring and a mirror post |
| [Mirror tilt](beam_expander.md) | Centroid displacement in two camera coordinate systems |
| [Fibre coupling](fiber_to_fiber.md) | Mode overlap before and after alignment |
| [Michelson interferometer](michelson.md) | Camera port power as a function of mirror position |
| [Parts list and STEP](cad_bom.md) | Catalog quantities and corresponding CAD bodies |
| [Confocal spectrometer](confocal_spectrometer.md) | Spectral line positions on the sensor |
| [Cooke triplet](triplet.md) | Common focus for three fields and three wavelengths |

[Numerical validation](../validation/validation.md) lists reference calculations, independent traces and test tolerances.
