# AI agent setup and trace verification

An agent can run OptoMech commands in a [local checkout](index.md#run-a-scene) or call the MCP server. Both interfaces accept the same scene files.

## Verify a bench trace

Use [clipped_beam.yaml](https://github.com/e-yzc/OptoMech/blob/main/examples/clipped_beam.yaml) to test scene loading and power accounting. The following request specifies the outputs for comparison with a local trace.

> Trace `examples/clipped_beam.yaml` without changing the layout. Report the fraction of launched power at the screen, the fraction blocked by each component and the remaining optical losses. Include the command and ray count.

Run the same trace from the repository root.

```sh
uv run optomech trace examples/clipped_beam.yaml
```

At 600 rays, `detectors.screen.power` is approximately 0.422. The `blocked` entries for the LMR1/M retaining ring and TR75/M post account for 22.50% and 28.72% of launched power respectively. The [clipping calculation](clipped_beam.md) covers the remaining optical losses.

## Skill installation and MCP configuration

For clients that support skills, extract the `optomech` directory from the [skill archive](optomech-skill.zip) into the client's skills directory. The archive contains report interpretation instructions and `optomech/assets/clipped_beam.yaml`. Execution requires shell access or an MCP connection.

For a local MCP server over stdio, set the command to `uv` and replace the directory below with the absolute path to your checkout.

```json
["run", "--directory", "/absolute/path/to/OptoMech", "optomech", "mcp"]
```

Use `scene_guide` for the YAML format and `list_parts` for catalog searches. Pass the scene to `trace_scene` as YAML text in `scene_yaml` or as an absolute path in `scene_path`.

The trace includes hardware blocking. To check overlaps too, pass `collisions="primitives"` for approximate shapes or `collisions="cad"` for solids. See the [MCP settings](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/commands.md#mcp) for other installations.

## Specify optimization constraints

Specify the adjustable components, travel limits, objective and required detector readings. For [fibre alignment](fiber_to_fiber.md), the two lenses remain fixed while the receiving fibre translates along three axes. Request both YAML files, the final displacement, the coupling model and results at two ray counts. Compare each displacement with the available stage travel.

For a mechanical review, request a list of missing supports, placeholder parts and the geometry used for collision checks. Verify critical dimensions against current vendor drawings using the [hardware checklist](https://github.com/e-yzc/OptoMech/blob/main/AGENTS.md).
