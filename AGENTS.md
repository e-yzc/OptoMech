# Instructions for agents

This repository is an optical bench engine. A setup is one YAML scene file built from catalog parts; the engine
places the hardware, traces the light in 3D and returns a JSON report. You can drive it through its MCP server or,
with nothing set up, from a shell. Both give the same results.

## Designing a setup

1. Read the scene format once: `optomech/scene/SCENE.md`. Topics with more detail are in `optomech/scene/guide/`
   (optimize, polarization, gratings, prisms, acousto-optics, the report, sequential prescriptions, pupil diffraction,
   detector imaging, notes).
2. Find parts: `uv run optomech parts --vendor Thorlabs` lists them as JSON, and each record is a file in
   `optomech/parts/catalog/<vendor>/`. Use catalog parts. Never invent a part number.
3. Write the scene as YAML and trace it: `uv run optomech trace scene.yaml`. The report is JSON on stdout. A
   command that fails prints a JSON error and exits with status 2.
4. **Optical checks.** Review `diagnostics`, confirm detector targets and verify numerical convergence.
   For interference read `wave.port_power`. Detector `power` counts rays geometrically. Report the fibre model
   used for a target. With clipping and mode mismatch, check field coupling at increasing ray counts.
5. **Mechanical checks.** Before calling a bench buildable, inspect `mechanics.unmounted`, assemblies, cages,
   source supports, clearances, `collisions` and `mechanics.collision_bodies.mode`. Check fits with solid models.
   Choose real holders for placeholders. In the parts list, resolve `not_in_catalog`, `not_orderable`, `unpriced`
   and `assumptions`. A null `total_cost_usd` means unknown cost. Quote `priced_subtotal_usd` only as a subtotal.
   An empty diagnostics list does not establish buildability. Report outstanding work explicitly.
6. Do not tune distances and angles by hand. Give the scene an `optimize` block (what may move, what a detector
   should measure) and run `uv run optomech optimize scene.yaml -o solved.yaml`.
7. For the person you work with: `optomech view scene.yaml` opens a live 3D page, `optomech bom scene.yaml`
   gives the parts list, `optomech step scene.yaml -o out.step` a CAD assembly (needs the `cad` extra).

With MCP (`uv run optomech mcp`, registered in `.mcp.json`) the same steps are the tools `scene_guide`,
`list_parts`, `get_part`, `trace_scene`, `optimize_scene`, `view_scene`, `parts_list` and `export_step`.
Request a guide topic as needed. Search parts by number or description and follow `next_offset` until null.

## Conventions that are easy to get wrong

- Lengths in mm, wavelengths in nm, angles in degrees.
- The table is the xy plane and z is up. With a `table`, its top is z = 0 and a beam height is a z coordinate.
- An element's `axis` is its optical axis. For a mirror or beamsplitter it is the surface normal. A detector's axis
  is the way the light travels: its position is the sensor plane and its body lies behind it.
- A lens `position` is the midpoint between its two vertices. `flip: true` reverses it.
- Positions are where the optics are, not where the posts are. The engine places the mount stack and reports when
  it does not fit.
- Radii are positive when the centre of curvature lies along the element axis.

## Reading results honestly

- Ray spot sizes are geometric. A spot far below the diffraction limit means "diffraction limited", not that size.
  For a laser or a single-mode fibre use a `gaussian` source: its field is traced, and each detector's `wave` block
  estimates the beam size, waist, M² and fibre coupling.
- A scene that names no polarization is traced as unpolarized light. Say so when a result depends on polarization,
  or turn it on.
- Reflections at lens faces are traced as ghost rays and reported apart, per detector under `ghosts`. The optimizer
  and every other number ignore them.
- Parts of vendor Generic are generated and cannot be bought. Use Thorlabs parts for a setup someone will build, and
  do not mix the two vendors in one.
- The catalog is not guaranteed to be accurate. Tell the person to check critical numbers against the vendor's
  current specification. What the model leaves out is in `docs/known-limits.md`.

## Changing the code

- Use `uv` for everything. `uv sync --compile-bytecode` once, then `uv run pytest -q` before and after a change;
  `uv run ruff check optomech tests` and `uv run mypy` must stay clean.
- A physics feature gets a test against a closed-form result in `tests/physics/`.
- Never edit a record in `optomech/parts/catalog/generic` by hand: change `optomech/parts/generic.py` and run
  `uv run optomech generic --write`.
- Vendor files (STEP, Zemax) are the vendor's. Never commit them, and never fetch more than a scene needs.
