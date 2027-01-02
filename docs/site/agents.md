# Working with an AI agent on an optical bench

Open the [checkout](index.md#run-a-scene) with your agent. Locate [clipped_beam.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/clipped_beam.yaml) under `examples/`. Give the file to your agent and ask it to trace the beam.

> In `clipped_beam.yaml` only about 42% of the light reaches the screen. Can you account for the rest? Keep the layout as it is and tell me how you checked your answer.

An agent with shell access can run this from the repository root.

```sh
uv run optomech trace examples/clipped_beam.yaml
```

With the original 600 rays, `detectors.screen.power` should be about 0.422. The clear aperture of the lens mount alone leaves nearly a third of the launched power unaccounted for. Which other part shows up under `blocked`? The [worked example](clipped_beam.md) shows how to check the estimate by hand and locate the obstruction in the drawing.

## Connecting an agent

If your agent supports skills, extract the `optomech` directory from the [skill download](optomech-skill.zip) into its skills folder. The skill includes instructions for interpreting the report and a copy of the scene at `optomech/assets/clipped_beam.yaml`. The agent still needs shell access or an MCP connection.

For a local MCP server over stdio, set the command to `uv` and replace the directory below with the absolute path to your checkout.

```json
["run", "--directory", "/absolute/path/to/OptoMech", "optomech", "mcp"]
```

Pass the YAML text as `scene_yaml` or the absolute filename as `scene_path`. The agent can read the scene format with `scene_guide` and look up components with `list_parts`.

The trace includes hardware blocking. To check overlaps too, pass `collisions="primitives"` for approximate shapes or `collisions="cad"` for solids. See the [MCP settings](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md#mcp) for other installations.

## Asking for a design change

Tell the agent which components you can move and what you can measure. For instance, in the [fibre coupling example](fiber_to_fiber.md) both lenses are fixed. The only adjustment is the position of the receiving fibre. Ask for the original and optimized scenes, the coupling model and the readings at two ray counts. That way you can reproduce the improvement and judge whether the required motion is practical on your stage.

For a bench you intend to build, ask which holders and supports are still missing, which parts are synthetic and which solids were used to check clearances. The [hardware checks](https://github.com/e-yzc/OptoMech/blob/main/AGENTS.md) explain what remains to verify against the vendor drawings. Mechanical stress and full-wave modelling of nanostructures require separate solvers.
