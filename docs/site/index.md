# Optical system design and simulation with OptoMech

Suppose you put a beamsplitter after a beam expander so you can monitor the beam on two cameras. You turn the last mirror a little to centre the spot on one camera. Which way does the spot move on the other?

![A two-lens beam expander followed by a fold mirror, beamsplitter and two cameras](figures/beam_expander.svg)

You can work this one out on paper. It's also a useful first experiment in OptoMech because you can follow each reflection in the drawing, then read off the displacement in each camera's own coordinates.

## Run a scene

OptoMech is open-source, AI-native software for optical system design, simulation and optimization.
You can use the Python API, the command line or an [AI agent connected to the MCP server](agents.html).
All three can trace the same YAML scene, including the light sources, optics and mounting hardware.

The example above comes with the repository. With Git, [uv](https://docs.astral.sh/uv/) and a [C++17 compiler](https://github.com/e-yzc/OptoMech/blob/main/docs/native-backend.md) installed, run

```sh
git clone https://github.com/e-yzc/OptoMech.git
cd OptoMech
uv sync --locked
uv run optomech view examples/beam_expander.yaml
```

Open [the viewer](http://localhost:8765) and switch to **Schematic**. Follow the beam from the two lenses to the fold mirror M1. Switch to **Iso** and turn on **Component labels** in **Layers** to identify the parts on the breadboard.

Select M1 and open **Properties**. In **Analysis**, scroll to **Detector measurements**. You can now watch both camera centroids while you change the mirror's yaw.

<figure>
<a href="../../examples/showcase/images/beam_expander_3d.png"><img src="../../examples/showcase/images/beam_expander_3d.png" alt="Beam expander in Iso view with the mirror properties and both camera readings below the bench" /></a>
<figcaption><span>M1 at 135° yaw, before the tilt</span><a href="../../examples/showcase/images/beam_expander_3d.png">Full-size screenshot ↗</a></figcaption>
</figure>

Stop the viewer with Ctrl+C when you're done. The [mirror tilt experiment](beam_expander.html) uses a copy of the file so you can compare the two alignments.

## Other experiments

- [Clipping by a mount and a post](clipped_beam.html). The mirror clears the beam by several centimetres. Its post intercepts more than a quarter of the light.
- [Coupling two single-mode fibres](fiber_to_fiber.html). Almost all the light reaches the second fibre, but less than half enters the guided mode.
- [Aligning a Michelson interferometer](michelson.html). Find the dark fringe and see why counting the rays at the camera gives the same answer before and after alignment.
- [A parts list and STEP assembly](cad_bom.html). The two-camera bench above has 31 catalog items. Why does the CAD assembly contain 35 bodies?
- [A confocal spectrometer](confocal_spectrometer.html). Predict where five emission lines land on the sensor and check the spacing against the grating equation.

To model your own setup, start with the closest example and edit the [scene file](https://github.com/e-yzc/OptoMech/blob/main/optomech/scene/SCENE.md). You can also run the same calculation from [Python](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md#lightweight-installation-and-python) or [ask an agent to run it](agents.html). The [validation examples](validation.html) show which predictions you can check independently.
