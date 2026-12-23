# Working with an AI agent on an optical bench

Save [clipped_beam.yaml](clipped_beam.yaml) in your working directory. Give the file to your agent and ask it to trace the beam.

> In `clipped_beam.yaml` only about 42% of the light reaches the screen. Can you account for the rest? Keep the layout as it is and tell me how you checked your answer.

With [uv](https://docs.astral.sh/uv/) installed, an agent with shell access can run the published version from the directory containing the file.

```sh
uvx --python 3.12 --from optomech==0.1.0 optomech trace clipped_beam.yaml
```

The first trace can take a minute while the engine compiles. To try just this small example in Bash or zsh, put `NUMBA_DISABLE_JIT=1` before `uvx` on the same line. That skips compilation for this run. Omit it for repeated traces or optimization.

With the original 600 rays, `detectors.screen.power` should be about 0.422. The clear aperture of the lens mount alone leaves nearly a third of the launched power unaccounted for. Which other part shows up under `blocked`? The [worked example](clipped_beam.html) shows how to check the estimate by hand and locate the obstruction in the drawing.

## Connecting an agent

If your agent supports skills, extract the `optomech` directory from the [skill download](optomech-skill.zip) into its skills folder. The skill includes instructions for interpreting the report and a copy of the scene at `optomech/assets/clipped_beam.yaml`. The agent still needs shell access or an MCP connection.

For a local MCP server over stdio, set the command to `uvx` and use these arguments.

```json
["--python", "3.12", "--from", "optomech==0.1.0", "optomech", "mcp"]
```

Allow two minutes for the first `trace_scene` call. If your client times out sooner, run `uvx --python 3.12 --from optomech==0.1.0 optomech trace clipped_beam.yaml` in a terminal with compilation enabled. When the client uses the same Python environment and cache, it can reuse the compiled code.

Pass the YAML text as `scene_yaml` or the absolute filename as `scene_path`. The agent can read the scene format with `scene_guide` and look up components with `list_parts`.

The commands above use simplified shapes for collision checks. For solid models and STEP export, replace the package after `--from` with `"optomech[cad]==0.1.0"`.

If you already have a [checkout](index.html#run-a-scene), run `uv run optomech trace examples/clipped_beam.yaml` from its root. The [MCP settings](https://github.com/e-yzc/OptoMech/blob/main/docs/commands.md#mcp) cover both installations.

## Asking for a design change

Tell the agent which components you can move and what you can measure. For instance, in the [fibre coupling example](fiber_to_fiber.html) both lenses are fixed. The only adjustment is the position of the receiving fibre. Ask for the original and optimized scenes, the coupling model and the readings at two ray counts. That way you can reproduce the improvement and judge whether the required motion is practical on your stage.

For a bench you intend to build, ask which holders and supports are still missing, which parts are synthetic and which solids were used to check clearances. The [hardware checks](https://github.com/e-yzc/OptoMech/blob/main/AGENTS.md) explain what remains to verify against the vendor drawings. Mechanical stress and full-wave modelling of nanostructures require separate solvers.
