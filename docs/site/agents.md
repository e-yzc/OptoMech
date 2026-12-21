# Working with an AI agent on an optical bench

A useful first job for an agent is to account for a loss you can see in the simulation. Give it the scene file and ask it to explain where the power went. That gives you something concrete to check together before you let it change the layout.

> In `examples/clipped_beam.yaml` only about 42% of the light reaches the screen. Can you account for the rest? Keep the layout as it is and tell me how you checked your answer.

An agent with shell access can run this from the [OptoMech directory](index.html#run-a-scene).

```sh
uv run optomech trace examples/clipped_beam.yaml
```

An explanation based on the clear aperture of the lens mount alone leaves nearly a third of the launched power unaccounted for. Look for a part number in the answer that explains the discrepancy. The [worked example](clipped_beam.html) shows how to check the estimate by hand and locate the obstruction in the drawing.

## Using the same tools outside the repository

If your agent supports skills, download the [OptoMech skill](optomech-skill.zip) and extract the `optomech` directory into its skills folder. The [source files](https://github.com/e-yzc/OptoMech/tree/main/skills/optomech) include the clipping example and instructions for interpreting the report. The agent also needs access to the OptoMech command or MCP server.

For a client that supports local MCP servers, set it up to launch the following command in the checkout over standard input and output.

```sh
uv run optomech mcp
```

The agent can read the scene format with `scene_guide`, look up components with `list_parts` and pass the YAML directly to `trace_scene`. See the [client settings](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md#mcp) if the client starts in another directory.

## Asking for a design change

Tell the agent which components you can move and what you can measure. For instance, in the [fibre coupling example](fiber_to_fiber.html) both lenses are fixed. The only adjustment is the position of the receiving fibre. Ask for the original and optimized scenes, the coupling model and the readings at two ray counts. That way you can reproduce the improvement and judge whether the required motion is practical on your stage.

For a bench you intend to build, ask which holders and supports are still missing, which parts are synthetic and which solids were used to check clearances. The [hardware checks](https://github.com/e-yzc/OptoMech/blob/main/AGENTS.md) explain what remains to verify against the vendor drawings. Mechanical stress and full-wave modelling of nanostructures require separate solvers.
