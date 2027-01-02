---
name: optomech
description: Design, simulate and optimize free-space optical systems with OptoMech. Use for non-sequential 3D ray tracing, Gaussian beams, polarization, single-mode fibre coupling, interferometers and optomechanical CAD. Full-wave electromagnetic, thermal and structural calculations need separate solvers.
---

# OptoMech

Use `optomech trace FILE` from the optical CLI for a full optical report. In a checkout with
current packages, run `dist/cli/OptoMech/bin/optomech` directly (`optomech.exe` on Windows).
Use the same command from `dist/cli-cad/OptoMech/bin/` for the editor, MCP, plotting and CAD.
For sequential lenses use `optomech sequential FILE --optimize solved.yaml` with the default
active-set strategy. An existing MCP server can also run these calculations.

Otherwise, with [uv](https://docs.astral.sh/uv/)
installed, copy [assets/clipped_beam.yaml](assets/clipped_beam.yaml) into your working directory and run

```sh
uvx --python 3.12 --from optomech==0.1.0 optomech trace clipped_beam.yaml
```

For every CLI command below, replace the leading `optomech` with
`uvx --python 3.12 --from optomech==0.1.0 optomech` if you use this method.
For example, run `uvx --python 3.12 --from optomech==0.1.0 optomech parts --vendor Thorlabs`.

For local MCP over stdio use command `uvx` with arguments
`["--python", "3.12", "--from", "optomech==0.1.0", "optomech", "mcp"]`.
Add `--collisions` for approximate overlap checks. For solid models and STEP export,
use `"optomech[cad]==0.1.0"` after `--from`. In a [checkout](https://github.com/e-yzc/OptoMech),
install a C++17 compiler, run `uv sync --locked` at the root and prefix CLI commands with `uv run`.

## Diagnose an existing bench

Trace the original scene before moving anything. Use `optomech trace clipped_beam.yaml` with the
installed CLI. For `trace_scene`, pass either the file contents as `scene_yaml` or an absolute path
as `scene_path`. The 600-ray example gives `detectors.screen.power` of about 0.422.

For a power loss, follow the beam from source to detector. In this example the mirror misses
the beam, but its post intercepts the chief ray. Look up the part and role in `blocked` for
both `high_mirror` and `L1`. Read `diagnostics` as well. The lens bezel can intercept light
that doesn't appear in the mount's entry.

## Design or adjust a scene

Read `scene_guide()` or the [scene format](https://github.com/e-yzc/OptoMech/blob/main/optomech/scene/SCENE.md).
Look up part numbers with `list_parts` and `get_part`, following `next_offset` until null,
or run `optomech parts --vendor Thorlabs`. Keep synthetic Generic components in separate designs.

Use mm for distances, nm for wavelengths and degrees for angles. With a table, z is the height
above its surface. A mirror's axis is its normal. A detector's axis points along the incident
beam. Place a lens midway between its vertices. Use a Gaussian source for laser fields and
specify polarization when it affects the result.

Put the allowed adjustments and measurable detector targets in `optimize`. Keep fixed components
out of the variable list. Use `optimize_scene` or `optomech optimize bench.yaml -o solved.yaml`
with a fresh output path. For a scalar objective, check `valid`, `feasible` and `converged` separately.
Verify that the required measurements were available, that all constraints were met and that the search
reached its step tolerance. A search can converge on a spot that still exceeds the allowed radius.
Trace the saved solution and compare the same readings before and after.

## Report what the calculation supports

Check diagnostics, detector targets and sensitivity to ray count. Give the scene and the readings
the user would need to reproduce your conclusion.

- For interference use `wave.port_power`. The geometric sum in `power` ignores phase.
- For fibre coupling give `fiber.model`. Distinguish the fraction coupled from the power in the
  guided mode. With clipping and mode mismatch, compare field estimates at increasing ray counts.
  For [remapped pupils](https://github.com/e-yzc/OptoMech/blob/main/docs/validation/validation.md#remapped-pupils), check convergence of port power and coupling together.
- For scalar diffraction and coherent recombination use `physical_optics` or `optomech physical`.
  Check convergence in window width, samples and padding. On a fibre, distinguish
  `physical.coupled_power` from the fraction `physical.coupling`. Check `coupling_error`.
- Hardware blocks rays during tracing. Check overlaps separately with `trace FILE --collisions`
  for approximate shapes or `trace FILE --cad` for solids. For MCP use `collisions="primitives"`
  or `collisions="cad"`. A null collision list means unchecked.
- For a clearance question report `mechanics.collision_bodies.mode`. Check hardware overlap in
  `collisions` separately from beam obstruction. Before recommending a build, inspect solid models,
  unmounted parts, assemblies, cages, source supports and clearances.
- For purchasing, use `parts_list` or `optomech bom bench.yaml`. Identify placeholder holders,
  missing and unorderable items, assumptions and missing prices. A null total means the cost is
  unknown. Label any priced subtotal as such. State what remains to be checked against the vendor's
  current drawings and optical specifications.
