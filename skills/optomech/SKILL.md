---
name: optomech
description: Design, trace and optimize free-space optical benches with OptoMech. Use for laser alignment, single-mode fibre coupling, interferometers or beam clipping by mounts and posts. Full-wave electromagnetic, thermal and structural calculations need separate solvers.
---

# OptoMech

Use the available MCP server or CLI. In a [checkout](https://github.com/e-yzc/OptoMech), run
`uv sync --locked` at the root and prefix CLI commands with `uv run`. Give the server absolute
paths for files outside its working directory, or pass the YAML directly.

## Diagnose an existing bench

Trace the original scene before moving anything. For example, copy the [clipping scene](assets/clipped_beam.yaml)
into your working directory and run `optomech trace clipped_beam.yaml`. The MCP equivalent is
`trace_scene(scene_yaml=...)` with the contents of the file.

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
  Check remapped pupils independently because of the [known coupling error](https://github.com/e-yzc/OptoMech/blob/main/docs/known-issues.md).
- For a clearance question report `mechanics.collision_bodies.mode`. Check hardware overlap in
  `collisions` separately from beam obstruction. Before recommending a build, inspect solid models,
  unmounted parts, assemblies, cages, source supports and clearances.
- For purchasing, use `parts_list` or `optomech bom bench.yaml`. Identify placeholder holders,
  missing and unorderable items, assumptions and missing prices. A null total means the cost is
  unknown. Label any priced subtotal as such. State what remains to be checked against the vendor's
  current drawings and optical specifications.
