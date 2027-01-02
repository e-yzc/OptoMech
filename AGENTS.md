# Instructions for agents

Start with `optomech trace FILE.yaml`. The command places the hardware, traces light in 3D
and prints a JSON report. Run optical commands directly from the extracted CLI. In this
checkout prefer `dist/cli/OptoMech/bin/optomech` when current. On Windows use `optomech.exe`.
For the editor, MCP, PNG, diffraction or CAD use the same command from
`dist/cli-cad/OptoMech/bin/`. For development with pending changes, run `uv run optomech`
from the repository root. Rebuild packaged commands after changing their sources or catalog.

- `trace FILE` includes hardware blocking and skips overlap checks. Add `--collisions` for
  approximate checks or `--cad` for solid models. In MCP set `collisions="primitives"` or
  `collisions="cad"`. A null collision list means unchecked.
- `detectors FILE` gives a compact detector report. Add `--hits` for individual hits.
- For ordered lenses run `sequential FILE --optimize solved.yaml`. The default active-set
  solver respects bounds within each step. Use `--strategy projected` for comparison.

## Designing a setup

Use the command selected above in place of `optomech` below.

1. Read the scene format once: `optomech/scene/SCENE.md`. Topics with more detail are in `optomech/scene/guide/`
   (optimize, design, aiming, polarization, gratings, prisms, acousto-optics, the report, sequential prescriptions, pupil diffraction,
   detector imaging, notes).
2. Find parts: `optomech parts --vendor Thorlabs` lists them as JSON, and each record is a file in
   `optomech/parts/catalog/<vendor>/`. Use catalog parts. Never invent a part number.
3. Write the scene as YAML and trace it: `optomech trace scene.yaml`. The report is JSON on stdout. A
   command that fails prints a JSON error and exits with status 2.
4. **Optical checks.** Review `diagnostics`, confirm detector targets and verify numerical convergence.
   For interference read `wave.port_power`. Detector `power` counts rays geometrically. Report the fibre model
   used for a target. With clipping and mode mismatch, check field coupling at increasing ray counts.
5. **Mechanical checks.** Before calling a bench buildable, inspect `mechanics.unmounted`, assemblies, cages,
   source supports, clearances, `collisions` and `mechanics.collision_bodies.mode`. Check fits with solid models.
   Choose real holders for placeholders. In the parts list, resolve `not_in_catalog`, `not_orderable`, `unpriced`
   and `assumptions`. A null `total_cost_usd` means unknown cost. Quote `priced_subtotal_usd` only as a subtotal.
   An empty diagnostics list does not establish buildability. Report outstanding work explicitly.
6. Do not tune distances and angles by hand. Give the scene an `optimize` block and run
   `optomech optimize scene.yaml -o solved.yaml`. For a custom merit function use the Python optimizer
   below. Trace the selected placement again and check every required limit.
7. For the person you work with: `optomech view scene.yaml` opens a 3D inspection page, `optomech edit scene.yaml` opens the workspace, `optomech bom scene.yaml`
   gives the parts list, `optomech step scene.yaml -o out.step` a CAD assembly (needs the `cad` extra).

With MCP (`uv run optomech mcp`, registered in `.mcp.json`) the same steps are the tools `scene_guide`,
`list_parts`, `get_part`, `trace_scene`, `optimize_scene`, `view_scene`, `parts_list` and `export_step`.
Request a guide topic as needed. Search parts by number or description and follow `next_offset` until null.

## Choosing a focus or comparing placements

Start with [the two-field example](optomech/scene/guide/design.md) or `scene_guide(topic="design")`.
Both examples use the same six rays. Run them from the repository root.

- **Bench optimization** — `optomech optimize examples/worst_field.yaml -o solved.yaml`.
  Use `targets` for least-squares alignment. For worst-field blur use `objective` with `aggregation: max`
  and one-sided `constraints`. Check `valid`, `feasible` and `converged` separately. See `scene_guide(topic="optimize")`.
- **Custom optimization** — `uv run python examples/custom_focus.py`. Use [prepare_scene](docs/reference/repeated-design.md)
  and [optimize_design](docs/reference/design-optimization.md) for Python callbacks. Pass bounds and constraints explicitly.
  For an external search, call `evaluate` or `evaluate_many` and reuse the native trace. MCP does not execute callbacks.
- **Several configurations** — run `uv run python examples/folded_imaging.py` or request `scene_guide(topic="folded")`.
  Put each flex position or tolerance in a named `PreparedDesignGroup` case. Use `DesignCase` to map shared
  variables to absolute placements. Check `cases` and each constraint's `limiting_case`. Use `GroupMeasure`
  for quantities spanning cases. Hidden traces in a callback fall outside the optimizer's ray budget.
- **Moving mirrors** — use `aim` and `target_xy` for fixed pupil samples, or `direction` for fixed emission.
  In Python, `aimed_grid` takes field origins and pupil XY. Read `hits.direction_world` for incident vectors.
  Append [convex supports](docs/reference/convex-blockers.md) to `scene.extra_blockers` to keep automatic hardware.
  Use `convex_blocker` in Python or `obstacles` with `vertices` and `faces` for the same solid in tracing and STEP.
  See `scene_guide(topic="aiming")` for `audit_aim`, face frames, clear apertures, mirror footprints and blockers.
- **Missing rays** — use [RayBundle.from_grid and named queries](docs/reference/ray-bundles.md) to keep field, pupil
  and chief IDs. A camera hit can bypass a monitor. Check `trial.check_path` and `trial.hits` before scoring.
  Keep full history for loss diagnostics. Reject incomplete required paths in custom objectives.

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
- Fresnel losses always apply. Ghost tracing is off by default. Set `fresnel: {ghost_order: 2}` or pass
  `--ghosts 2` to follow reflections and read each detector's `ghosts`. The optimizer ignores ghost rays.
- Parts of vendor Generic are generated and cannot be bought. Use Thorlabs parts for a setup someone will build, and
  do not mix the two vendors in one.
- The catalog is not guaranteed to be accurate. Tell the person to check critical numbers against the vendor's
  current specification. What the model leaves out is in `docs/validation/known-limits.md`.

## Changing the code

- Use `uv` for everything. `uv sync --compile-bytecode` once, then `uv run pytest -q` before and after a change;
  `uv run ruff check optomech tests` and `uv run mypy` must stay clean.
- A physics feature gets a test against a closed-form result in `tests/physics/`.
- Never edit a record in `optomech/parts/catalog/generic` by hand: change the generators in `optomech/parts/generic/` and run
  `uv run optomech generic --write`.
- Vendor files (STEP, Zemax) are the vendor's. Never commit them, and never fetch more than a scene needs.

## Independent thermal review

For substantive changes to thermal models, support motion or thermal tolerancing,
ask a fresh `thermal_reviewer` subagent to review the implementation before handoff.
Give it the worktree, comparison base, intended behavior and the current executable.
Include untracked files and pending edits. The reviewer works independently and
does not edit the checkout or spawn other agents. Review-only tasks do not recurse.

If the named role is unavailable, give a fresh reviewer the instructions in
`.codex/agents/thermal_reviewer.toml`. If delegation is unavailable, disclose that
and run the checks locally. Reproduce consequential findings, add regression tests
for confirmed defects when implementing fixes, and have the reviewer recheck those
cases. Summarize unresolved risks and any checks that could not run.

## Updating local distributions

For a routine macOS `dist` update, keep only `OptoMech.app`, `OptoMech.html`, `OptoMech-Optics.html`,
`cli/` and `cli-cad/`. Keep the archive and extracted `OptoMech/` together in each CLI directory.
Build other variants only on explicit request or for release CI.

Run this in a clean staging copy of the current working sources under ignored `build/`, with the
Emscripten SDK activated. Include new source files and pending edits.

```sh
set -e
uv run --locked --with pyinstaller==6.22.3 scripts/packaging/desktop/build_portable.py
uv run --locked scripts/packaging/desktop/check_portable.py dist/OptoMech.app/Contents/MacOS/OptoMech
uv run --locked scripts/packaging/web/build.py
uv run scripts/packaging/web/build_inspector.py
uv run scripts/packaging/cli/build_cli.py
uv run --no-project --python 3.12 tests/distribution/cli_smoke.py
uv run scripts/packaging/cli/build_cli.py --with-cad
uv run --no-project --python 3.12 tests/distribution/cli_smoke.py --with-cad
for folder in dist/cli dist/cli-cad; do
    tar -xf "$folder"/OptoMech-CLI-*.tar.* -C "$folder"
done
```

Smoke-test both offline pages. After all checks pass, replace the five entries in the checkout's
`dist/` and discard the temporary build and superseded packages. Keep generated distributions out of Git.
