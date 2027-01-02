# OptoMech

OptoMech is open-source software for optical design, ray tracing and optimization. Design a lens assembly or build a free-space optical bench with real mounts, posts and detectors. Both editors save YAML files that you can use from Python, the command line or an AI agent.

[Open the wiki](https://e-yzc.github.io/OptoMech/) · [Get started](docs/site/index.md) · [Browse the examples](examples/)

## Downloads and builds

[Download the published v0.1.0 HTML editor](https://github.com/e-yzc/OptoMech/releases/download/v0.1.0/OptoMech.html)
or [compare editions](https://e-yzc.github.io/OptoMech/download/).

To build the current source, install [uv](https://docs.astral.sh/uv/) and a C++17 compiler.
From the repository root, run one command for the edition you want.

| Edition | Command | Output |
| --- | --- | --- |
| Desktop with CAD | `uv run build_dist.py desktop` | `dist/` |
| Desktop without CAD | `uv run build_dist.py desktop-lite` | `dist/optics/` |
| Offline editor | `uv run build_dist.py html` | `dist/OptoMech.html` |
| Offline optical inspector | `uv run build_dist.py html-lite` | `dist/OptoMech-Optics.html` |
| Standalone CLI | `uv run build_dist.py cli` | `dist/cli/` |
| CLI with editor, MCP and diffraction | `uv run build_dist.py cli-tools` | `dist/cli-tools/` |
| CLI with tools and CAD | `uv run build_dist.py cli-cad` | `dist/cli-cad/` |

Build native editions on the target OS and CPU. Windows desktop builds also need the .NET SDK
and .NET Framework 4.8 targeting pack. For HTML builds, activate the
[Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) (tested with 5.0.3).
The first build needs network access for dependencies. Use `uv run build_dist.py all --dry-run` to
preview the commands or `uv run build_dist.py all` to build all seven locally. Neither publishes releases.

## Bench Builder

Place sources, optics and detectors, then follow the rays through in 3D with real components from popular vendors.
In this confocal microscope example, a 532 nm laser excites the sample, NV-center in diamond. Five simulated emission lines pass through a 50 µm pinhole and disperse across the spectrometer camera.

[![Bench Builder showing the confocal microscope, mounted optics and five spectral lines in Beam Profile](examples/showcase/images/confocal_workspace.png)](docs/site/confocal_spectrometer.md)

[Confocal experiment](docs/site/confocal_spectrometer.md) · [Bench YAML](examples/showcase/confocal_spectrometer.yaml) · [Place components](docs/site/bench.md) · [Measure beams](docs/site/bench_analysis.md) · [Optimize alignment](docs/site/bench_optimize.md)

## Lens Design

Edit radii, spacings, glasses and apertures alongside the optical section and spot diagrams.
This example follows the historical Cooke triplet form. At 650 nm the spot is wider
at 14° than at 20°. Sampling only the axis and the edge would miss the worst field of the three.

[![Lens Design showing the Cooke triplet prescription, section and nine spot diagrams](examples/showcase/images/cooke_triplet.png)](docs/site/triplet.md)

[Cooke triplet experiment](docs/site/triplet.md) · [Lens YAML](examples/showcase/cooke_triplet.yaml) · [Edit a prescription](docs/site/lens.md) · [Inspect image quality](docs/site/lens_analysis.md) · [Optimize a lens](docs/site/lens_optimize.md)

## Optical engine

- C++ engine traces non-sequential rays along branching paths in 3D, accounts for Fresnel losses and identifies any hardware that [clips a beam](docs/site/clipped_beam.md). Sequential tracing follows surfaces in prescription order.
- Gaussian beam propagation, Jones polarization and coherent field calculations support [fibre coupling](docs/site/fiber_to_fiber.md) and [interference](docs/site/michelson.md). Diffraction analysis gives the point spread function and modulation transfer function.
- Optimize component positions against detector readings or vary lens parameters within bounds. [Thermal analysis](docs/reference/thermal.md) and [tolerancing](docs/reference/tolerancing.md) are in beta.
- Check mechanical clearances, generate a [parts list and STEP assembly](docs/site/cad_bom.md), and review the [model limits](docs/validation/known-limits.md) before building.

[Bench CLI](docs/site/workflows.md) · [Python API](docs/site/python.md) · [Sequential workflows](docs/site/sequential.md) · [AI agents and MCP](docs/site/agents.md) · [Numerical validation](docs/validation/validation.md)

OptoMech is distributed under the [MIT licence](LICENSE).

## Developer's Note

When I started working on this project, my initial goal was to simulate my own optical setups including the mechanical constraints due to mounts and layout. Commercial solvers could already do what I wanted, but they were sluggish and cumbersome to use for this purpose, especially when interfacing with AI agents. This is why I wanted to build a minimal tool. You can see that it grew quite a bit in scope and I believe this has potential to be useful for a large number of people involve in optical and optomechanical design.

As far as I'm aware, this is the engine is comfortably the fastest open source one.

Feedback, bug reports and suggestions are more than welcome and I would appreciate it a lot. It would make me happy to see people integrating this tool to their workflow

I'm also working on benchmarking AI models on optical design and designing RL environments around this project. If you're interested in either of those I would be happy to hear from you.