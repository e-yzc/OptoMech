# OptoMech

OptoMech is open-source, AI-native software for optical system design, simulation and optimization.
It combines non-sequential 3D ray tracing, Gaussian beam propagation, PSF and MTF analysis,
polarization tracking and optomechanical CAD.

Use the Python API, command line or MCP server to run the C++ ray tracer. Put a lens, its mount
and the post holding it up in the same YAML file. The trace report tells you which of those parts
the light actually hits. For image quality, the [sequential design tools](https://github.com/e-yzc/OptoMech/blob/main/optomech/scene/guide/sequential.md)
calculate on-axis PSF and MTF for centred spherical lens trains with the `design` extra.

## Try it with two cameras

Install OptoMech with Python 3.12 or newer and save the [beam expander example](https://raw.githubusercontent.com/e-yzc/OptoMech/v0.1.0/examples/beam_expander.yaml) as `beam_expander.yaml`. In the same directory, run

```sh
python -m pip install optomech
optomech view beam_expander.yaml
```

Open the address printed in the terminal. Follow the beam through the two lenses to mirror M1. Both cameras are downstream of this mirror. Turn it from 135° to 135.1° in yaw and save the change. You should see the two spots move about 0.7 mm in opposite directions in their camera frames.

Stop the viewer with Ctrl+C and run `optomech trace beam_expander.yaml`. The same spot positions are available in the JSON report under `detectors`, in millimetres from each sensor's centre.

The [examples](https://github.com/e-yzc/OptoMech/tree/main/examples) include single-mode fibre alignment, interferometers and a confocal spectrometer. You can specify Thorlabs part numbers or use synthetic components to sketch a layout. The base package checks collisions with simplified shapes. Install `optomech[cad]` for solid models and STEP export. Check the [model limits](https://github.com/e-yzc/OptoMech/blob/main/docs/known-limits.md) and current vendor dimensions before ordering parts.

The base package includes [physical optics](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md#physical)
for monochromatic sources. It propagates scalar fields through stops and centred lenses,
combines beams at a detector and calculates overlap with a Gaussian fibre mode.
For a centred fibre relay it follows the lens surfaces and samples the pupil and focus separately.

For an MCP client, launch `optomech mcp` over stdio. The [command reference](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md) pairs each command with its MCP tool.

<!-- mcp-name: io.github.e-yzc/optomech -->
