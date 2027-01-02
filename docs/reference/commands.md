# Commands

For worked examples see the [bench CLI](../site/workflows.md), [bench Python API](../site/python.md) and [sequential lens workflows](../site/sequential.md).

Start with the [optical CLI](../development/native-backend.md#complete-standalone-cli). Add its `bin`
directory to your PATH. Use the same command with the Tools or CAD package for additional capabilities.

```sh
optomech trace examples/beam_expander.yaml
optomech trace examples/beam_expander.yaml --collisions
optomech sequential examples/sequential/pair.yaml --optimize solved.yaml
```

Use the first command for the optical report, the second to check approximate overlaps
and the third to optimize a lens prescription. In a source checkout the Python command
uses the prefix `uv run`. With a packaged command omit that prefix and any `--extra`
options in the examples below.

Run `optomech tolerance examples/tolerancing/fold.yaml --monte-carlo 10000 --seed 73`
for an [installed bench tolerance study](tolerancing.md). Use
`optomech tolerance examples/tolerancing/prescription.yaml --sensitivity --compensate`
for [manufacturing errors and sequential refocus](tolerancing.md#manufacturing-errors). To measure alignment recovery,
run `optomech tolerance examples/tolerancing/recovery.yaml --monte-carlo 10000 --seed 73 --compensate`.
Use `optomech tolerance examples/tolerancing/robust.yaml` with `--worst-case`,
`--robust-design` or `--allocate` for [correlated errors and production yield](tolerancing.md#robust-design-and-tolerance-allocation).
Run `optomech tolerance examples/tolerancing/cost.yaml --allocate --seed 73`
to [maximize yield within a price limit](tolerancing.md#cost-and-yield-optimization).
Use `optomech tolerance examples/tolerancing/doublet.yaml --worst-case --compensate`
for [cemented interfaces and ordered surface errors](tolerancing.md#surface-table-tolerancing).
Add `--report cost.html` or `--report cost.csv` to [export a new report](tolerancing.md#reports-and-visualization).

## Lightweight installation and Python

A checkout requires a [C++17 compiler](../development/native-backend.md). For the core package, run `uv sync --locked --no-dev` and use
`uv run --no-dev optomech trace examples/beam_expander.yaml`. A wheel installed without extras
also omits CAD. A regular development sync includes CAD. Use `uv sync --locked --no-dev --extra cad`
and `uv run --no-dev --extra cad optomech ...` for solid collision checks and STEP export.

```python
from optomech import load_scene, trace_report

scene = load_scene("examples/beam_expander.yaml")
report = trace_report(scene, collisions="skipped")
```

`trace_report` uses the same memory guard and Fresnel settings as the trace command.
The Python API defaults to `collisions="auto"` for the best available check.
It honors `fresnel.ghost_order` and defaults to zero. Use `trace_report(scene, ghosts=2)`
to follow up to two reflections or `ghosts=0` to disable them for a run. For raw arrays,
pass `trace(scene, ghost_order=2)` explicitly. The lower-level function defaults to zero
even when the scene requests ghosts.

## Field quality

Use `--field-quality` with `trace`, `beam`, `view` or `gui`. In Python and MCP use
`field_quality`. The viewer starts in **Progressive** unless you have saved another
preference. Reports default to **Full**.

| Mode | Viewer field profile | Trace or beam report |
| --- | --- | --- |
| `progressive` | Shows a 91 × 91 preview, then refines to 181 × 181 after a pause | Sends the fast report first and returns the full report |
| `fast` | Keeps the 91 × 91 preview until you choose **Calculate full** | Returns a provisional report and defers beam fits |
| `full` | Requests the 181 × 181 profile directly | Returns the complete report |

For example, to see the power at a detector while the beam fit runs, use

```bash
uv run optomech beam examples/soft_aperture.yaml camera --field-quality progressive
```

The CLI writes the preview as one JSON line on stderr. The final JSON still goes to
stdout. Fast reports have `provisional: true` and `field_quality: fast`. Where
`wave.deferred_moments` is true, wait for the full result to read the beam diameter,
waist, Rayleigh range and M². Both reports use the configured rays. Requesting a beam
PNG still requires the full calculation for the plot.

In Python, a callback receives an independent preview. Both stages use one trace.

```python
from optomech import load_scene, trace_report

scene = load_scene("examples/soft_aperture.yaml")
report = trace_report(scene, field_quality="progressive",
                      on_preview=lambda p: print(p["detectors"]["camera"]["power"]))
print(report["detectors"]["camera"]["wave"]["m2"])
```

MCP clients that subscribe to progress receive the preview JSON in a progress
message. Without a progress subscription or Python callback, a progressive request
returns the full result.

## Rules for every command

- Define each YAML key once within a mapping. Errors identify the duplicate and original lines.
  A local value can override a default inherited with `<<`. For optimization put `sources` and
  `elements` directly at the top level and write variable values explicitly so they can be edited in place.

- Run a command as `uv run optomech COMMAND ...` from the repository root. `uv run optomech COMMAND --help`
  lists its flags.
- Units: lengths in mm, wavelengths in nm, angles in degrees. A flag that takes another unit says so in its name
  (`--mfd-um`). A `power` is in units of the source's `power` (default 1 per source).
- Coordinates: the table is the xy plane, z is up, and with a `table` its top is z = 0. A detector reports positions
  in its own plane (local x, y), not in table coordinates. The scene format and its conventions are in
  [SCENE.md](../../optomech/scene/SCENE.md).
- Output: one JSON object on stdout, and exit status 0.
- Errors:
  - A mistake the caller can fix (a bad scene, an unknown part, a missing file, a missing optional package) prints
    `{"error": "..."}` on stdout and exits with status 2. The message names what to change.
  - An unknown flag or a missing argument prints a plain-text usage message on stderr, not JSON, and exits with
    status 2.
  - Any other failure prints a Python traceback on stderr and exits with status 1. That is a bug in the engine.
- `view`, `catalog` and `mcp` are servers: they run until stopped and print no JSON.
- For `trace`, `beam` and `optimize`, give `--png` a filename ending in `.png`. With no extension the CLI
  appends `.png` and reports the resulting path. These plots can replace an existing regular file.
  The CLI refuses links, the input scene and paths shared by multiple outputs.
- `optimize -o` and `step -o` can replace existing files. `trace --irradiance`, `irradiance --png`, `physical --png`, `diffraction --png` and every file `sequential` writes refuse a path
  that exists. `lens-import -o` refuses one unless given `--force`.

## Commands and MCP tools

| Command | MCP tool | Purpose |
|---|---|---|
| `trace` | `trace_scene` | Trace a scene and return the full report |
| `detectors` | | Trace rays and beamlets, report detector spots, port power and obstructions |
| [`extinction`](jones.md) | | Compare orthogonal analyzer settings before and after single-mode fibre coupling |
| `converge` | `check_convergence` | Check a detector reading at increasing ray counts |
| `beam` | `beam_profile` | The traced field at one detector: beam size, waist, M², fibre coupling |
| `irradiance` | `detector_irradiance` | Geometric power per mm² on a detector or monitor |
| `optimize` | `optimize_scene` | Solve the scene's `optimize` block |
| `view` | `view_scene` | Live 3D page of a scene in the browser |
| `bom` | `parts_list` | Parts list with quantities |
| `step` | `export_step` | STEP assembly for CAD, with a solid collision check |
| `parts` | `list_parts` | List catalog parts |
| `fetch` | `fetch_vendor_files` | Download vendor STEP files into the local cache |
| `audit` | `audit_parts` | Compare records with their vendor STEP bodies |
| `audit-dimensions` | `audit_dimensions` | Check dimensions against measurements already recorded in the catalog |
| `lens-audit` | `audit_lens_file` | Compare a lens record with a Zemax or CODE V file |
| `lens-library` | none | Review local Zemax and CODE V directories |
| `lens-import` | `import_lens_file` | Draft a lens record from a Zemax or CODE V file |
| `stream` | none | Write geometric detector crossings in batches |
| `sequential-convert` | `convert_sequential` | Exchange fixed optical systems through YAML, ZMX, SEQ and Optiland JSON |
| `sequential` | `sequential_design` | Trace or optimize a prescription, calculate PSF and MTF or export a bench |
| `physical` | `physical_optics` | Propagate scalar fields, combine paths and measure fibre overlap |
| `diffraction` | `pupil_diffraction` | Propagate a sampled pupil field (`wave` extra) |
| `fiber-scan` | `fiber_scan` | Axial fibre coupling scan after one lens (`wave` extra) |
| `catalog` | none | Catalog page in the browser |
| `generic` | none | Check the generated catalog against its generator |
| `mcp` | none | Serve the MCP tools over stdin and stdout |
| none | `scene_guide` | Core scene format, a selected topic, or the full guide |
| none | `check_scene` | Check that a scene is well formed without tracing it |
| none | `get_part` | One part's full record |
| none | `save_scene` | Write scene YAML to a `.yaml` file, after checking it |

An MCP tool takes the scene as exactly one of `scene_yaml` (the YAML text) or `scene_path` (a file on the machine
that runs the server). It returns the same JSON as its command, except where a section below says otherwise. A
mistake the caller can fix comes back as a tool error with the same message the command would print.

## detectors

Which part of a mirror assembly intercepts the beam?

```sh
uv run optomech detectors examples/clipped_beam.yaml
```

Of 600 rays, the lens mount stops 135 and the mirror post stops 188. The `blocked` list gives the part
number and intercepted power for each. Look at `surfaces` for rays clipped by a clear aperture and
`detectors` for the centroid, RMS radius and best focus. Add `--hits` to inspect the local position,
direction, power and optical path of each detector crossing. In Python, call
`optomech.geometric_trace("examples/clipped_beam.yaml", hits=True)`.

Use explicit rays with directions, a point source, a collimated source or a Gaussian beam.
The command handles spherical, aspheric and cylindrical lenses, cemented stacks, ideal lenses,
mirrors, prisms, beamsplitters, filters, polarizers, waveplates and Faraday rotators.
It can trace through wedged plates and glass cubes and evaluate coating spectra at each ray's
angle of incidence. A monitor can record crossings in either direction or both.

For diffraction, specify grating orders and their efficiencies, a reflective Littrow blaze,
a phase ramp, an axicon or an acousto-optic modulator. The command traces the specified
placement, including supported post assemblies, tilted mounts and cage hardware. It leaves
any `optimize` block unevaluated.
The [standalone executable](../development/native-backend.md#complete-standalone-cli) reads the same scenes.

```sh
uv run optomech detectors examples/achromat.yaml --ghosts 2 --hits
uv run optomech detectors examples/polarization.yaml
uv run optomech detectors examples/michelson.yaml
uv run optomech detectors examples/michelson_fringes.yaml
uv run optomech detectors examples/fiber_to_fiber.yaml
uv run optomech detectors examples/shaped_apertures.yaml
uv run optomech detectors examples/showcase/confocal_spectrometer.yaml
```

In `shaped_apertures.yaml`, the polygonal pickoff sends 1,501 of 3,000 rays to `pickoff_cam`.
The other 1,499 cross the elliptical monitor after the lens. Of those, 1,115 reflect off the
annular mirror to `ring_cam` and 384 pass through its hole to `focus`. Adding the monitor
counts to the camera counts would count the same light twice.

`--ghosts N` overrides `fresnel.ghost_order` for this run. The default is zero reflections.
The detector's `ghosts.by_order` gives the power at each order separately from the signal.
With `--hits`, `ghost_hits` includes the first two reflecting surface indices in `via`
(`-1` for a missing reflection). Polarized hits carry the local Jones vector as two
`[real, imaginary]` pairs. The two `pol_copy` values of unpolarized light add in power.

At the bright port of the aligned Michelson, `power` counts 0.437382 of the launch power in rays.
The two returns interfere constructively, so `wave.port_power` is 0.874764. Tilt one mirror
as in `michelson_fringes.yaml` and the fringes largely cancel across the camera. The integrated
power is about 0.432. Read `wave.visibility` for the contrast of the integrated signal as you
scan the phase. A camera can resolve fringes even when this number is close to zero.

For a centred Gaussian incident normally on a single detector in free space,
`free_space_gaussian` integrates the beam over the active area. The `beamlets` model traces
four neighbouring rays for each sample to propagate its field. It accounts for clipping,
polarization and finite linewidth in the port power. Different sources add in power.
Use `by_source` to inspect their contributions.

In `fiber_to_fiber.yaml`, the detector intercepts 98% of the launch power. The field overlap
with the receiving mode gives `wave.coupling` of about 0.408. This is the coherent share
of the arriving field that couples into the fibre. Compare with `optomech trace` using
`coupling: {model: field}` in the scene. The native command reports field coupling only.
Check convergence with more rays when `missing_power` or `edge_share` is appreciable.

Use `optomech trace` for beam diameters and M², paraxial coupling, mechanical diagnostics,
phase plates with Zernike terms and gratings with wavelength-dependent order efficiencies.
To inspect just the rays of a supported scene, pass `--no-field`
or use `geometric_trace(path, no_field=True, ghosts=2)`. The report marks the omitted wave
calculation with `field_calculated: false`. Collision checks are skipped (`collisions: null`).
Unsupported features and YAML aliases give an error with exit status 2.

## trace

```
optomech trace SCENE [--rays N] [--png FILE] [--irradiance DETECTOR FILE] [--ghosts N]
                       [--min-child-power X] [--no-blocking] [--max-bounces N]
                       [--collisions | --cad | --vendor-bodies]
                       [--field-quality progressive|fast|full]
```

Traces every source of the scene and prints the report.

- `--rays N`: ray count of every source, in place of each source's `rays`.
- `--allow-large`: trace even where the rays are estimated to take more than 4 GB of memory (about 10 kB a ray,
  55 kB where the field is traced, up to twice that in a scene of more than 32 optical surfaces). Without it such a
  trace is refused with exit 2 and nothing is traced. `trace`,
  `beam`, `irradiance`, `fiber-scan`, `physical`, `diffraction`, `optimize` and `view` take it. The matching MCP tools take
  `allow_large: true`.
- `--png FILE`: also write a top view and a side view of the rays and parts.
- `--irradiance DETECTOR FILE`: also write a PNG of the geometric irradiance on a detector that has `pixel_um`, one
  image pixel per sensor pixel, and add an `irradiance` block to that detector.
- `--ghosts N` overrides the scene's `fresnel.ghost_order` for this trace (0 to 8, default 0).
  Fresnel losses still apply at zero. Use `--ghosts 2` to follow light reflected back and then forward again.
- `--min-child-power X`: trace a split's reflection, a ghost or a second diffraction order only where it carries more
  than the share X (0 <= X < 1) of its parent ray's power. The light dropped is lost. Default: the scene's
  `children: {min_power}`, else 0.
- `--no-blocking`: mounts, posts and other hardware stop no light. Use it to see what the optics alone do.
- By default hardware blocks light and final overlap checks are skipped. The report sets
  `collisions` to `null` and `mechanics.collision_bodies.mode` to `skipped`.
- `--collisions` checks approximate boxes and cylinders. Use `--cad` to check solids.
  In MCP, pass `collisions="primitives"` or `collisions="cad"` respectively.
- `--vendor-bodies`: check collisions against the vendor STEP bodies instead of the models built from the catalog
  records. Every body must be in the cache (`fetch`).
- `--max-bounces N`: most interactions a ray may have (default 64).
- `--device` and `--dtype` are accepted but change nothing: every trace runs on the CPU in float64. Asking for
  another device or float32 adds a line to `diagnostics` that says so. Leave both out.

Top-level keys of the report: `scene`, `device`, `dtype`, `rays_launched`, `rays_escaped`,
`rays_blocked`, `blocked`, `detectors`, `elements`, `chief_rays`, `mechanics`, `collisions`, `parts_list`,
`diagnostics`, and `png` when one was written.

- Review `diagnostics` for warnings, then verify optical targets and mechanical readiness separately.
  Check `mechanics.collision_bodies.mode` before comparing results across installations.
- With ghost tracing enabled, the report adds `ghost_order` and each detector adds `ghosts`.
- `detectors.NAME`: `rays`, `power`, `centroid_mm`, `rms_radius_mm`, `max_radius_mm`, `divergence_rms_mrad`,
  `tilt_mrad`, `wavefront_rms_waves`, `collimated`, `best_focus_shift_mm`, and more. A detector with
  `pixel_um` adds `centroid_px` and `rms_radius_px`. A `gaussian` source adds a `wave` block (field beam size,
  waist, M²), and a fibre face adds a `fiber` block (coupling).
- `power` counts rays geometrically. At an interferometer use `wave.port_power`. Read `fiber.model`
  alongside the reported coupling and check the target's model when optimizing.
- Review `mechanics.unmounted`, assemblies, custom cages, placeholder holders and the parts list before building.

Every key is explained in [the report guide](../../optomech/scene/guide/report.md).

```bash
uv run optomech trace examples/beam_expander.yaml --png out.png
```

MCP: `trace_scene(scene_yaml | scene_path, rays, blocking, vendor_bodies, ghosts, min_child_power, field_quality)`. `blocking=False`
is `--no-blocking`. Use `ghosts=2` to include reflected paths in the report. It writes no image.

### Checking ray power

Run `uv run optomech trace examples/spectrometer.yaml --power-balance` to check each
source separately. In Python use `summarize(scene, trace(scene, record_power="summary"))`.
The MCP option is `power_balance=True`.

`power_balance` includes all traced ghost orders. Subtract `terminal` (rays that ended,
including escapes), `net_loss` at interactions and `pruned` (untraced branches or unfinished
rays) from `launched` to get `residual`. Either an absolute residual or accumulated interaction
gain above one billionth of launch power triggers a diagnostic. A balanced trace can still
have substantial pruned power. For interference use the detector's `wave.port_power`.

## converge

```sh
uv run optomech converge examples/fiber_to_fiber.yaml fiber_out coupling --atol 0.001
uv run optomech converge examples/michelson.yaml cam port_power --rays 500 --max-rays 4000
```

Use `power` for geometric power, `port_power` for interference or `coupling` for **field**
coupling even if the optimizer uses the paraxial model. In Python call
`optomech.check_convergence(scene, "fiber_out", "coupling")`.

The count doubles from `--rays` (500) to at most `--max-rays` (32000) per sampled source.
Explicit ray lists stay fixed. Each trace uses the same placement and checks its memory
estimate unless you give `--allow-large`. The last three consecutive valid readings must
span at most `--atol` in absolute units (0.001 by default, or 0.1 percentage point for
coupling). Inspect `samples` when `status` is `max_rays` or the final reading is `unresolved`.
Missing illumination breaks the sequence. Sampling stability alone cannot establish model accuracy.

## beam

For a large coherent bundle, set `--batch-size` to trace the launches in groups
while retaining the information needed for interference across groups. In Python
use `optomech.trace_coherent(scene, batch_size=2048)`. The result normally omits
segment history. Replay supports mixed geometric and wave sources and selected
monitor crossings. For physical propagation the replay retains representative launch trees for the selected paths. Set `--memory-mb` to budget estimated numeric storage in MiB,
including retained crossings and neighbour indices. This disables full-trace
fallback. Process memory also includes the interpreter, libraries and report
arrays. In MCP the corresponding arguments are `batch_size` and `memory_mb`.

```
optomech beam SCENE DETECTOR [--source NAME] [--direction forward|backward|both] [--png FILE]
                               [--rays N] [--no-blocking] [--field-quality progressive|fast|full]
```

The traced field at one detector or monitor. It needs light from a `gaussian` source, or from a `collimated` source
with `diffraction: true`.

- `--source NAME` selects one source. Choose a source when more than one contributes positive ray power,
  even when only one has a traced field. A source that carries zero power does not require selection.
- `--direction`: on a monitor that light crosses both ways, keep one direction. Default `both`.
- `--png FILE`: also write the intensity in the detector plane with the fibre mode, the beam through its waist, and
  its profiles.

The report includes `detector`, `direction`, `power`, `wave` and `diagnostics`, plus `source` and `png` when requested
and `fiber` on a fibre face. The PNG title and `power` show the selected beam's power. At an interferometer,
`power` equals `wave.port_power` and `ray_power` gives the sum before interference, as in the `trace` command's
detector `power`. If the field exceeds the beamlet or path limits, `power` is null, `ray_power` gives the ray sum
and `wave.skipped` explains the limit. A PNG request then fails with the same explanation.

`wave` gives, per principal axis of the beam, `beam_diameter_mm` (4-sigma, ISO 11146) at the detector,
`waist_diameter_mm`, `waist_shift_mm`, `rayleigh_range_mm` and `m2`. The waist shift and longitudinal plot measure
distance along the detector or monitor axis. Positive values point along that axis even for a backward beam.
On a fibre face, `wave.coupling` is the share of the light at the detector that enters the fibre mode, and
`wave.coupled_power` is the power that enters it. `fiber` gives the coupling of the scene's coupling model
(default `paraxial`).

```bash
uv run optomech beam examples/fiber_to_fiber.yaml fiber_out --png beam.png
```

MCP: `beam_profile(detector, scene_yaml | scene_path, source, png_path, direction, rays, blocking, field_quality, batch_size, memory_mb)`, the same
arguments (`blocking=False` is `--no-blocking`).

## stream

Use `stream` when you need individual detector hits from a large geometric trace.
Choose a new output file. For a detector image alone, use [irradiance](#irradiance).

```sh
uv run optomech stream examples/beam_expander.yaml --rays 100000 --batch-size 16384 -o hits.jsonl
```

Each JSON line covers global launch IDs from `first` through `stop - 1`.
Read `detector_hits` and `ghost_hits` by detector name. Each entry contains columns
including `ray`, local `x` and `y` in mm, `dir`, `power`, `opl` in mm and `wavelength_nm`.
Complex columns have separate `real` and `imag` arrays. A split can send a launch to several detectors.
The CLI prints the total batches and crossing counts after the last batch.
Use `--ghosts` to override the scene's reflection order and `--no-blocking` to ignore hardware.
The usual whole-scene memory check applies unless you pass `--allow-large`.
The separate `--max-rays` limit counts active rays across all batches at a given bounce,
including polarization copies and splits. Increase it above the default 5,000,000
for larger populations.

In Python, process one batch at a time. Keeping every result in a list retains the hit arrays.

```python
from optomech import load_scene, trace_batches

scene = load_scene("examples/beam_expander.yaml")
for batch in trace_batches(scene, batch_size=128):
    for detector, hits in batch.result.detector_hits.items():
        print(batch.first, batch.stop, detector, len(hits["ray"]))
```

The iterator keeps split children and polarization copies with their launch.
Use `record_segments=True` for path histories within a batch. A custom aiming solver
receives its whole grid before batching. Only use totals after the iterator finishes
successfully. Use `trace` for wave sources, physical fields and global bounce ordering.

## irradiance

```
optomech irradiance SCENE DETECTOR [--bins NX NY | --pixel-roi LEFT BOTTOM NX NY] [--size-mm W H]
                                     [--center-mm X Y] [--source NAME] [--wavelength-nm NM]
                                     [--direction both|forward|backward] [--rays N] [--no-blocking] [--png FILE]
                                     [--batch-size N] [--sequential]
```

Bins geometric ray power per mm² on a detector or monitor. No diffraction, no fringes, no ghosts.

The engine accumulates crossings directly into pixels in batches of up to 65,536 launch
rays by default. Wave sources and angle-dependent coating tables use the full trace for
their launch and polarization calculations. In Python, pass `None` as the trace result to
`optomech.analysis.irradiance.irradiance(scene, None, detector, batch_size=16384)`.
For a fixed prescription, use `--sequential` or set `sequential=true` in `detector_irradiance`.

- `--bins NX NY`: columns and rows (default 64 by 64) over `--size-mm WIDTH HEIGHT` (default: the full aperture),
  centred at `--center-mm X Y` in the detector's local frame.
- `--pixel-roi LEFT BOTTOM NX NY`: use a rectangular camera's own pixels (it needs `pixel_um`), counted from 0 at
  the lower left.
- `--source`, `--wavelength-nm`: only that source's or that wavelength's light.

Output keys: `model` (`geometric`), `detector`, `frame` (the detector plane's `origin_mm`, `x_axis`, `y_axis` and
`normal` in table coordinates), `bins`, `size_mm`, `center_mm`, `pixel_size_mm`, `selected_power`, `binned_power`,
`excluded_power` (light outside the grid), `peak_power_per_mm2`, `irradiance_per_mm2` (a list of NY rows of NX
values, the first row at the bottom), `diagnostics`, `png`.

```bash
uv run optomech irradiance examples/plates/catalog.yaml camera --bins 160 120 --size-mm 4 3 --png spot.png
```

MCP: `detector_irradiance(detector, scene_yaml | scene_path, bins, size_mm, center_mm, source, wavelength_nm,
direction, rays, pixel_roi, blocking, png_path)`.

## optimize

```
optomech optimize SCENE [-o SOLVED.yaml] [--png FILE] [--max-iterations N] [--installed]
                          [--collisions | --cad | --vendor-bodies]
```

Solves the scene's `optimize` block: moves and turns the elements it names, within their ranges, until the detector
targets are met. Parts are never changed. The block's format is in
[the optimize guide](../../optomech/scene/guide/optimize.md).

For a scalar `objective`, inspect `valid`, `feasible` and `converged`
separately. The native solver supports translations of multiple separated
inline components and one sensor with RMS and coverage constraints.
The complete CLI also handles linked movements and least-squares targets.

Use `--installed` to align mounted optics with the available adjusters.
For example, vary the mount's pitch reading within its travel. A free rotation
of the mounted optic would describe a different experiment. For assembly
errors relative to a fixed support, use an
[installed tolerance study](repeated-design.md#a-tolerance-study-on-an-installed-bench).

- `-o SOLVED.yaml`: write the solved scene, which is the input text with only the varied numbers changed. Without
  `-o` the solved scene is not written or printed anywhere.
- `--png FILE`: a before and after image of the target detectors.
- `--max-iterations N`: default 40.
- `--collisions`, `--cad` and `--vendor-bodies` apply to the solved scene as in `trace`.
  The solver always enforces requested `avoid_collisions` constraints during the search.

Output keys: `converged`, `status`, `all_targets_met`, `iterations`, `merit`, `variables` (each one's `change`,
`allowed` range and `at_limit`), `targets` (each one's `start`, `value`, `tolerance` and `met`), `sensitivity`,
`diagnostics` (a target not met, a variable at its limit, variables the targets cannot tell apart),
`scene_diagnostics` (what a trace of the solved scene reports), and `solved_scene` (the path given to `-o`).
`sensitivity` estimates how far each variable may move before a target leaves its tolerance.
It uses local slopes before rounding. A change in beam propagation model during the final
slope calculation makes this estimate unreliable and sets it to null.

```bash
uv run optomech optimize examples/fiber_confocal_draft.yaml -o solved.yaml --png before_after.png
```

MCP: `optimize_scene(scene_yaml | scene_path, output_path, max_iterations, vendor_bodies, allow_large, installed)`. It always returns the
solved scene as `scene_yaml`, and `saved` when it wrote `output_path`.

The optimizer and MCP `save_scene` stage the scene beside its destination and replace the file
only after a successful write. Existing outputs must be writable regular files with no other links.
When saving a plot and scene together, the CLI checks both, publishes the plot first and attempts
to restore it if the scene replacement fails or Ctrl+C interrupts the save. A forced process
kill or power loss between replacements can still leave the new plot alongside the old scene.
Use fresh output names to keep the previous pair intact.

## view

Run `optomech view FILE` with the optical CLI for a quick 3D inspection.
Add `--no-open` to print the URL without opening a browser. Run `optomech edit FILE`
with Tools or CAD to edit a file in the workspace. The Python package opens
the workspace for both commands.

```
optomech gui [--workspace DIR] [--port 8765] [--no-browser]
optomech view SCENE [--port 8765] [--rays N] [--allow-large]
optomech view --session DIR [--port 8765] [--rays N] [--allow-large]
```

With no scene or session, `gui` and `view` open one workspace in your default browser.
Use `--field-quality progressive|fast|full` to override the initial setting for that tab.
A second launch with the same workspace, port and trace settings reopens the running server.
Use `--no-browser` to start the server without opening a window. The workspace lists the top-level
YAML files in the active folder. **Set home…** beside the path switches to an existing folder
and remembers it for future launches. The initial default is `~/OptoMech`. An explicit
`--workspace` overrides the saved choice for that launch. Switching closes saved tabs
and leaves files in place.
Edits to these files are saved in place. **Import YAML** makes a new copy in the workspace,
without the original notes. The server accepts JSON requests up to 1 MB.

**Blank bench** starts with the source needed to trace a scene. **Focusing lens** includes unmounted
example optics. **Browse examples** makes an editable copy of a tutorial or showcase design.
You can also drop one YAML file onto Home. The thumbnails show a top view of saved positions.
Use **⋯** beside a design to export the YAML, duplicate it with its notes, rename it or delete it.
Renaming preserves the scene name inside the YAML. Deletion permanently removes both files.

**Component** on the toolbar filters Thorlabs and Edmund optics by category, size, coating, wavelength
and search text. The wavelength filter uses records with a specified range. Expand **3D model**
to orbit the engine solid (requires CAD). For a grating, choose an integer diffraction order
(default +1) and groove angle. Check critical specifications with the vendor.

Click the star beside the selected optic's description or press **F** with the
results list focused to toggle a favourite. **Favourites** shows starred parts.
**Recent** lists the last 12 distinct optics you added successfully, newest first.
Favourites and recent parts update across open catalogs in the same workspace.
Search and filters apply to all three lists. The browser remembers the current
list and filters across designs. Choose **Clear filters** to reset the search and filters.

Use **Component**, **Source** or **Monitor** on the toolbar to switch what you are adding.
Select **Keep open** to place several components in succession. Each **Add & trace** saves one
undoable edit and sets the new component as the next placement reference. Choose **Done** to finish.
Right-click an optic and choose **Replace component** to swap its prescription in place. The picker
starts in the same category with matching size and coating when available. Clear those filters to
widen the search. Replacing a custom optic removes its inline prescription.
When replacing an iris, check **Opening (mm)**. The picker keeps a compatible opening
or suggests the new iris's maximum. A fixed pinhole uses its catalog diameter.

Selecting a part leaves the active tab open. Choose **Properties** to follow the current selection.
With several components selected, use relative X, Y and Z offsets to move them together.
Expand **Edit individual component** to change just one member of the selection.
In **Schematic**, a warning identifies overlapping bodies reported by the mechanical check.
Expand it for the affected parts and overlap details. Cylindrical lenses have a hatched symbol.
The lens outlines exaggerate curvature and show cemented interfaces.

For a source with several wavelengths enter e.g. `488, 532, 640` in **Properties** or
when adding the source. Power is shared equally and the ray count applies to each line.
For large fields, use **Calculate M²** under **Advanced measurements** in **Analysis**.

Open **Optimizer** to use the scene’s `optimize` targets or minimize geometric RMS spot
radius at a detector. Select components on the bench or in **Scene**, check the motions
to vary and adjust their **Limits** as needed. Yaw turns about Z and pitch tilts toward +Z.
Checked motions stay active when the selection changes. Review **Also active** or use
**Clear active** to start over. Amber outlines identify components in the optimizer.
**Optimize** previews a trial based on your current edits. **Discard** restores those edits.
**Keep changes** adds the trial to the draft as one undoable step. Resolve the trial before
saving. **Save** writes the draft to YAML.
The optimizer respects the viewer's `--rays` override without writing it into the file.
If the automatic mounts change, the preview reports the result with the new hardware.

Press **S** or click **✱ Snap** to toggle snapping across the editor. Hold Alt to bypass it
temporarily. During a drag, either key updates the preview even when the pointer stays still.
The browser remembers the setting across designs. When typing in a field, use the
toolbar button. Turning snapping off leaves existing coordinates and explicit references intact.

Use **Dock** to keep the bench in view. A white asterisk marks a snap target.
Click a component centre for zero axial offset, or click along its optical axis to set
a signed offset. A centre takes precedence over a ray, and a ray takes precedence over
an overlapping axis. In Top and 3D views you can also snap to a table hole.
This sets X and Y and preserves the optical height without adding mounting hardware.
For ray snapping, **Schematic** uses only chief rays. Other views use visible sampled rays.
Click to align with the marked ray, or Alt-click to place
without snapping. **From ray start** sets the distance along the selected segment in mm, even
when the schematic compresses the spacing. Click another ray to switch segments.
To position a part relative to another, choose a reference and enter a signed offset in mm
along its axis. The reference includes unsaved position and orientation changes.
The translucent outline is an approximate guide. Check the final
placement and clearances after **Add & trace**.

**Source** on the toolbar creates a collimated, Gaussian or point source. Enter the wavelength, power,
ray count and beam diameter, waist diameter or cone half-angle.

**Component actions**

Right-click a component on the bench, its label or its **Scene** row to frame it, open its
properties, copy or duplicate it, add a note, or place a part relative to it. Detectors and
monitors offer **Beam profile**. Right-drag still pans the view.

Press **L** to lock or unlock the selection, or use **Properties** or the context menu.
A padlock in **Scene** marks protected components. Unlock them before moving, rotating
or deleting them. If a selection mixes locked and unlocked items, **L** locks them all.
Windows open on the same design in the same browser profile and workspace share locks.
Locks do not change the YAML or prevent edits by another application.

Select a component and press Delete or Backspace, or use **Delete component** in **Properties**
or the context menu. Ctrl-click or ⌘-click to select several components. Review the attached
hardware and affected notes before confirming. The editor checks references and requires at
least one source. Deletion saves immediately. **Undo** restores the saved components together.
Unsaved changes to removed components are discarded.

**Mounting optics**

Expand an optic in **Scene** to see its mount, post and base. Filter by component name,
type, part number or hardware role. Selecting a post opens the stack in **Properties**.

Open **Mounts** and select an optic on the bench or in **Scene**. Ctrl-click or
⌘-click to select several optics. Switch between **Selection** and **Auto-mount**
to include unmounted optics while keeping pending hardware edits. Monitors and
optics supported by cages don't need separate posts.
The floating panel shows the suggested breadboard, each stack's reach and remaining
vertical travel. Drag its title bar to move it. Blue translucent bodies preview the hardware.
You can keep this panel open while moving an optic to check how the stack fits.
Click the bench before using movement shortcuts if a panel control has focus.
The optical trace includes newly proposed hardware once you apply the proposal.

Expand the breadboard row to change the board or its corner independently.
**Find alternatives** keeps **Installed** selected until you choose another stack.
**Customize and lock parts** fixes individual roles,
including omission of an optional part. **Apply** saves the proposed stacks together
with any pending numeric edits in one undoable change. Check the per-component warnings.
Components without a solution keep their previous state. Expand the stack in Scene
or choose **Edit mount** in Properties to replace or remove a stack.

When you move a mounted optic, the quick preview uses its existing parts. Once movement
stops, the workbench checks automatic stacks again and updates unlocked parts as needed.
If no replacement fits, it keeps the stack and shows a warning. Existing manual stacks
stay fixed until you apply an automatic proposal. Preview checks use simplified bodies.
Review clipping, solid collisions, clearances, thread engagement, and vendor specifications
before building. Generic hardware is simulated.

For a read-only report use `uv run optomech mounts scene.yaml` or append element names
to review individual stacks. The MCP tool `suggest_mounts` accepts optional `names`,
`vendor` and `locks`, for example `{"L1":{"optic_mount":"LMR1/M"}}` for `locks`.

Use `--vendor "Edmund Optics"` to prefer Edmund hardware. The solver can use compatible commercial
parts from either supplier. Lock individual part numbers to require them. A selected table determines
the attachment thread. See [diameter and thread checks](../catalog/edmund-catalog.md).

Switch tabs or use **Home** to open another design. Closing a tab keeps its saved file.
Only saved edits survive a page reload. History is separate for each design during the server session.

With a scene argument, the command serves a live 3D page of the scene at `http://localhost:PORT` (default 8765) and redraws it each time the file is
saved. It shows elements, rays and detectors in schematic and physical views. Notes a person pins in the page are
written to `SCENE.notes.yaml` beside the scene (`beam_expander.notes.yaml` for `beam_expander.yaml`), never into the
scene. Their format is in [the notes guide](../../optomech/scene/guide/notes.md). `--session DIR` replays a recorded
agent session step by step instead. The same memory check applies to live scenes and recorded steps.
In **Session**, use the arrows, slider or timeline to review each step and its outcome.
Expand the original request, tool arguments or raw response for details.
In **Notes**, choose **Pin note** or press **N**, then click a component. Filter by
**Open**, **Resolved** or **All**. **Selected only** limits the list to notes on the selected
components. Click a pin or a note in **Properties** to open it for editing in **Notes**.
Use `--rays N` to reduce sampling or `--allow-large` to accept the estimated memory use.
The viewer opens in **Schematic**. Press **1** for Schematic or **3** for 3D.
The view buttons sit next to **Fit** in the viewer.
Click **3D** for perspective. Hover over the view controls to bring them to full opacity.
Click **Fit** at the top left of the viewer or press **F** to fit the bench.
Toggle **Snap** in the bottom status bar or press **S**.
The upper right panel holds **Scene**, **Properties** and **Layers**.
**Beam Profile** and **Analysis** sit below it. **Optimizer**, **Issues** and **Notes** sit under the bench.
Resizing keeps the panels in place and preserves the active tabs. Use the left and right arrow keys to switch
tabs within a focused panel. Saved layouts stay in place until you reset them.
In **Scene**, search by component or part, expand groups and mounts, or filter to the
selection, hidden parts or locked components. A click selects a part. Double-click to
inspect it in **Properties**. Hover or focus a row to show its actions. Hiding a component
also hides its mount and labels while keeping it in the trace.
Open **Parts list** in the Scene header for quantities, component references and prices
from the saved trace. A priced subtotal excludes items with unknown prices.
Find detector results and clipping in **Analysis**. Press **?** to search commands and panels.
Open **Issues** to review errors and warnings. Use **Selected only** to focus on the
current selection. Choose **Locate** to find a part, **Inspect** to see its properties,
or **Open Mounts** to resolve a mounting problem when available.
Dismiss individual warnings or all warnings, then choose **Restore** to bring them back.
Drag a tab onto the bench to float it. Each side accepts three stacked panels and the bottom
accepts three side by side. Drag a divider to resize the panels.
Use a panel's **⋯** menu to pick a dock position visually, float the panel or reset the layout.
Open **Theme** in the workspace header or **Theme Picker** in the Bench Builder **⋯** menu.
**Follow system** uses Chicago95 in light mode and Carbon in dark mode. Pick a palette to
override the system setting. Changes preview across open designs. **Apply** remembers the choice
in this browser, **Cancel** restores the previous theme and **Reset** previews Follow system.
**Custom dark colors** retains the canvas, panel, highlight and logo controls.

The OptoMech palettes are independent adaptations inspired by [Chicago95](https://github.com/grassmunk/Chicago95),
[Solarized](https://ethanschoonover.com/solarized/), [Everforest](https://github.com/sainnhe/everforest),
[Gruvbox](https://github.com/morhetz/gruvbox) and [Rosé Pine](https://rosepinetheme.com/).
No third-party theme code, fonts or icons are bundled with these palettes.
Source labels match the rays. In **Layers**, toggle source and component labels independently.
Schematic and physical views keep their own display options. Use **Ray outcomes** to
isolate arriving rays or inspect stopped and clipped paths. **Reset layers** restores
visibility across views and keeps custom source colors.
Click a face of the lower-left cube for an orthographic view. Click the center again to
flip to the opposite face, or choose a signed axis around it to see an adjacent plane.
In Schematic, click **XY** to see the bench from above. Click **3D** to orbit again.
Layout and label offsets are local to this design in your browser. Drag a component
label to reposition it in the current view. A line connects a moved label to the
component's projected origin. Double-click to remove the line and restore automatic placement.

**Updating the viewer during development**

The workbench detects HTML, JavaScript and CSS changes automatically. Finish dragging,
leave the active input, or close the mounting panel or modal dialog to let the page
refresh. Open designs retain their camera, selection, numeric drafts and undo history
when the underlying file version is unchanged.

On macOS and Linux, the standalone CLI in a source checkout also watches Python
modules in `optomech/view`. It checks imports before reloading, waits for active
requests to finish and transfers saved undo and redo history to the replacement
process on the same port. An ordinary shutdown ends that session. Other Python
modules, installed packages and servers embedded in another process require a
manual restart for Python changes.

Select a source or element in **Scene** or on the canvas. **Properties** edits existing numeric
fields. In Schematic or any plane view, drag from empty space to select components whose centers
fall inside the box. Ctrl/⌘-drag adds to the selection. Press Escape to cancel.
Drag a component to move the selection in the displayed plane. Top, bottom and Schematic
move in XY, front and back in XZ, and left and right in YZ. Depth stays fixed unless
you explicitly constrain movement to that axis. The bottom view hides the solid board
so you can select assemblies from below. Its grid can be toggled independently in **Layers**.
In perspective, drag to orbit and use the move handle to reposition components. Press **X**, **Y** or **Z** during a drag to constrain movement to
one axis. Press the same key again to release it, or Escape to cancel the drag. When
looking along the chosen axis, drag upward to increase the coordinate. With snapping
on, dragging uses 1 mm increments between targets. A dragged component can snap to
another centre, optical axis, ray or table hole without changing its orientation.
On a constrained drag, aim near the point where the chosen axis crosses the ray.

Use **M** or the **Move** toolbar button to enter signed X, Y and Z offsets in mm.
Offsets apply to the current selection, including unsaved positions. Set **Nudge step**
here too. Apply with zero offsets to change just the step. In Select mode, arrow keys
nudge in XY. Page Up and Page Down adjust Z from any view. Hold
Shift or Ctrl for ten times the step. These edits can be undone before saving.

**Layers** controls ray and hardware visibility.

**Persistent measurements**

Choose **Measure** or press **D** for distance, **A** for angle or **H** for height.
Click two points for distance, three for angle (the second is the vertex), or one
for height above the table. Press Escape to return to selection.

With snapping on, measurements between component centres follow the components
as you move them, even before saving. Schematic view always uses physical centres
and reports the actual bench distances. To measure a fixed point on a surface in
3D, hold Alt while picking it. That point stays at its original coordinates.

Uncheck **Layers → Measurements** to hide dimensions until you turn them back on
or start measuring again. Use **Measure → Measurements** to review or remove individual measurements, or **Clear** while
measuring to remove all of them. Undo and redo work for these actions. Deleting
a component removes its attached measurements and undo restores them together,
even after reopening the design while the server retains its undo history.
Labels that share a projected point use leader lines to show their anchor.
The browser keeps measurements with each editable design, including when you
rename or duplicate it. They do not change the YAML file.

**Groups and assembly placement**

Ctrl-click (⌘-click on Mac) to select multiple components. Choose **Group** on the toolbar
or press **Ctrl/⌘ G**. Matching G1, G2 and similar labels in Scene identify members.
Click any member to select its whole group. Click **Ungroup** or press **Ctrl/⌘ Shift G** to separate its members.
Grouping several groups merges them into one. Undo restores the previous groups.
Group membership stays in this browser's workspace and follows a design when you
rename or duplicate it. Saving writes the resulting component positions and axes to YAML.

Drag, nudge or use **Move exactly** to move an assembly. A locked member blocks
the group movement. Numeric fields in **Properties** edit just the named member.
Drag **↻** for yaw. Hold Alt for 0.01° steps. Press **R** for 45° yaw.
In 3D, **T** pitches and **Y** rolls supported components.
In **Arrange**, a group rotates around its centre by default. Choose **First selected**
to pivot around its first member. A shared pivot applies the entered angle as a change
to positions and optical axes together. It leaves component-specific roll settings alone.
For ungrouped parts, **Individual centres** sets the first part's angle and turns
each other part by the same amount about its own centre.

Select two or more parts or groups for the following tools. Each group moves as a unit.

- **Arrange → Align centres** matches X, Y or Z to the first selection's centre.
- **Arrange → Match height** matches Z using the first member of each group.
- **Distribute → Distribute evenly** spaces three or more centres between the two extremes on an axis.
- **Distribute → Step (mm)** applies a signed spacing between successive centres in selection order.

**Copy** captures the current selection, including draft values. **Paste** and
**Duplicate** save all copies together as one undoable edit. The original drafts
remain unsaved. The copies retain their groups. If you copy an aimed source with
its target, the new source aims at the corresponding face of the copied optic.
References to optics outside the selection keep their original names.

The editor chooses the first suffix available for the entire selection, including
when an obstacle already uses a proposed name. Each suffix normally sets the offset along Y.
For example, `_copy` moves the assembly 10 mm and `_copy2` moves it 20 mm.

Rays update in every view as you drag, rotate or edit a value. During a drag,
**Preview** draws a chief ray and eight compass rays per generated source and wavelength.
Explicit ray lists stay intact. Releasing the pointer restores the configured ray count
and ghost settings. As with saved designs, the schematic
projects the chief and first-order marginal paths onto the table. If hardware blocks a chief ray,
the amber marker shows where it stops. When the trace includes both margins along the same
optical path, the diagram follows those rays independently past the obstruction.
Find the obstruction in **Issues** and choose **Locate** to open 3D, where you can
check which rays pass beneath an elevated optic. The 3D view draws up to 400 sampled launches.
Select a ray in a physical view after the preview settles to inspect its draft path.

Turn on **Ghost rays** in **Layers** to follow reflected rays in the viewer. When the
scene has ghost tracing off, this shows up to two reflections for this view only.
To include ghost measurements in saved scene reports, set `fresnel: {ghost_order: 2}` in YAML.

In **Analysis**, **Detector comparison** shows results from the same trace as the rays. Each percentage compares
received power with total launched power. **Preview** shows geometric power. Once the
trace settles, coherent interferometer outputs show port power when available. The spot,
centroid and RMS radius describe geometric hits. A monitor can count multiple crossings.
Use **Choose measurements** in **Analysis** to select throughput, RMS radius, power and centroid.
The browser remembers your choices when local storage is available.

**Analysis** and **Beam Profile** preview all pending numeric edits together
at the configured ray count. The detailed Scene report describes the saved bench.

Click the ray count at the bottom to set the budget for each source. **Apply** previews the
change and **Save** writes it to the scene. Explicit ray lists and budgets fixed by `--rays`
are read-only. **Coherent field** requires a Gaussian source or a collimated source with
`diffraction: true`. Both need at least 200 rays.

Parentheses after a measurement show its change from the saved trace. Throughput changes use percentage points.
Click the optical and hardware counts at the bottom to review the saved trace. For a blocked beam,
choose **Locate in 3D** to frame the obstruction or **Inspect mount** to check the stack.

Drag a numeric label to adjust its value. Hold Alt for fine steps or Shift for coarse steps.
The arrow beside a changed field restores that value. **Reset** restores the selected entry.
**Save** commits all pending numeric edits together. Adding, duplicating and attaching hardware
save immediately. **Undo** and **Redo** step through drafts and up to 50 saved edits per design
in the running server. Changes on disk clear the undo history. With unsaved numeric edits,
choose which values to preview on the new design. Conflicting fields start unchecked. Reopening
the file after refreshing the browser can also recover numeric edits in the same browser tab
if session storage is available. Save notes separately. Use a text editor for YAML
aliases, explicit ray lists and changing catalog numbers. Replay scenes are read-only.

### Throughput and loss in the workbench

Choose **Monitor** on the toolbar to add a passive measurement plane.
Open **Analysis** to compare power and throughput across monitors and detectors.
Click an output to open **Beam Profile**. Expand the settings above the table to choose
a model, source, reference or crossing direction. Compatible model and source choices
carry over to the profile. **Power distribution & loss** shows the loss at each plane.
Under **Ray hits & clipping**, click a component to highlight it on the bench.
For the transmission of one optic, place a forward monitor on each side and select the
upstream one as **Reference**. The downstream percentage is the power ratio times 100.
Loss is −10 log₁₀ of that ratio in dB. A dark reference makes both values undefined.
Use **Launched power** for the fraction of the selected input that reaches each plane.

**Geometric rays** sums weighted crossings in scene power units, excluding ghosts and
interference. Repeated crossings can exceed 100%. Filter two-way monitors by direction
to separate the return beam. **Coherent field** uses one wave-enabled source and includes
interference at each port. Open **Beam profile** on a result to inspect the same selection.
**Export CSV** writes the current readings with throughput as a fraction.

### Beam profiles and interference in the workbench

Select a ray and choose **Monitor** to put a passive plane at the picked point, normal to
the ray. Selecting a camera starts 1 mm before its sensor. Enter a position in mm, yaw and
pitch of the plane normal in degrees, aperture and crossing direction. Keep the plane separate
from optical surfaces. **Add & trace** saves the monitor and opens **Beam Profile**.
**Beam Profile** follows the selected monitor or detector. Use **Pin profile** to keep
the same image selected while inspecting other detectors. Open **Profile settings** to
choose the model, source and crossings. **Export PNG** saves the displayed map.
When available, **Use as goal** sets the optimizer to minimize RMS radius at that plane.
Use **Float** to move and resize the profile
independently and **Dock** to return it to the tab. The profile shows throughput relative
to launched power, while **Analysis** uses your chosen reference.

Choose **Field intensity** to see the [field quality](#field-quality) control.
In **Progressive** and **Fast**, a pause while editing a simple Gaussian setup can
show a provisional 65 × 65 image with up to 900 rays. The settled 91 × 91 preview
uses the configured ray count. Fine fringes and clipped spots can change as the
grid refines. Check the full profile before judging alignment. **Calculate full**
refines the current view without changing the saved preference or the scene file.

Move across the image to sample
horizontal and vertical slices in local coordinates. Each cut automatically scales to its own
peak and visible range. **Fit beam** frames pixels at or above 1% of the image peak with
padding. **Full map** restores the original extent. Double-click to recenter.

**Ray irradiance** bins geometric power and omits interference. For **Field intensity**,
use a Gaussian source or select a collimated source and enable diffraction with at least
200 rays. Select one source and one propagation direction for the field. Independent
sources do not interfere. The linecut headings give each maximum as a percentage of the image peak. Check the
port power for absolute changes, especially near destructive interference. The visibility
readout measures path overlap integrated across the beam, so tilted beams can show
fringes even at low visibility. Increase the ray count to check convergence.

Try importing [Michelson fringes](../../examples/michelson_fringes.yaml), selecting `cam`,
and adding a forward monitor at the suggested position. The fringes are about 0.6 mm apart.

### Workbench shortcuts

Press **?** to search for a command. Use the arrow keys to choose a result and Enter to run it.
Use Ctrl or Command with these keys. Browser shortcuts may take
precedence, so the command menu also runs each action.

| Keys | Action |
| --- | --- |
| C, V, D | Copy, paste or duplicate the selection |
| G, Shift+G | Group or ungroup the selection |
| S | Save all drafts and trace |
| Z, Shift+Z or Y | Undo, redo |
| O, Shift+O or L | Open the workspace library, import a YAML copy |
| N | New bench |
| F, I, J | Search components, add a component, add a source |

The viewer can draw a sample of the launched rays. A split launch can count in more than one
outcome. Filtering to escaped paths retains the section shared with the other branches.
Use the detector report for power fractions.
The server listens on 127.0.0.1 only and runs until stopped (Ctrl+C).

```bash
uv run optomech view examples/beam_expander.yaml
uv run optomech view --session examples/sessions/fiber_coupling --port 8766
```

MCP: `view_scene(scene_path, port, allow_large, field_quality)` starts the page in the server's process and returns `url`. It needs a file:
write one with `save_scene` first.

## bom

```
optomech bom SCENE
```

The parts the scene needs, mount hardware included. Output keys: `items` (each with `part_number`, `vendor`,
`quantity`, `kind`, `description`, `used_by`, `orderable`, `price_usd`, `cost_usd`), `total_parts`,
`not_in_catalog` (optics given without a part, laser boxes and placeholder holders), `not_orderable` (generated
parts), `priced_subtotal_usd`, `total_cost_usd` and `unpriced`. Thorlabs and Edmund parts have `price_usd: null`.
The subtotal sums priced lines only. The total is null when either `unpriced` or `not_in_catalog` is nonempty.
Check `assumptions` for fibre lengths. Prices for generated parts are illustrative.

```bash
uv run optomech bom examples/beam_expander.yaml
```

MCP: `parts_list(scene_yaml | scene_path)`.

## step

```
optomech step SCENE -o FILE.step [--no-holes] [--no-vendor]
```

Writes a STEP assembly, one named body per part, and checks the solid bodies for collisions. It needs the `cad`
extra (build123d). Hardware uses the vendor STEP body where it is in the cache and a simplified model otherwise.
`--no-vendor` uses the simplified models even when bodies are cached. `--no-holes` leaves the tapped holes out of
the breadboard. Output keys: `step` (the path), `bodies`, `collisions`, `diagnostics`, `modelled_hardware` (parts
that fell back to a model), `note`. A bench of a dozen parts takes about half a minute. The file embeds vendor
geometry: it is for the user's own use.

```bash
uv run optomech step examples/beam_expander.yaml -o beam_expander.step
```

The CLI and MCP tool `export_step(output_path, scene_yaml | scene_path)` both require an output
path ending in `.step` or `.stp`. Use a separate regular file. The exporter refuses symbolic links
and files with multiple hard links.

## parts

```
optomech parts [--vendor Thorlabs|"Edmund Optics"|Generic]
```

Lists catalog parts: `part_number`, `vendor`, `kind`, `description`, `body_audit` and `orderable` for each.
`--vendor` is not case sensitive. An unknown vendor is an error that lists the vendors. `Thorlabs` and
`Edmund Optics` describe commercial parts. `Generic` parts are a generic set of parts for free exploration that no one sells (`orderable: false`). Do
not mix generated parts with commercial ones for a build.

```bash
uv run optomech parts --vendor Thorlabs
```

MCP `list_parts(kind, vendor, search, offset, limit)` adds `specs` and searches part numbers and descriptions
without regard to case. The first page defaults to 20 matches, with a maximum of 100 per call.
The response includes `total`. Pass `next_offset` as `offset` until it is null. `get_part(part_number)` returns one part's full record. The record format is
in [catalog-schema.md](../catalog/catalog-schema.md).

## fetch

```
optomech fetch [PART ...] [--scene SCENE] [--delay 30] [--force]
optomech fetch PART --from FILE
```

Vendor STEP files are not shipped with the engine. This downloads the files of the named parts, or of every part a
scene uses, into the local cache: `~/.cache/optomech`, or the directory in the environment variable
`OPTOMECH_CACHE`. It waits `--delay` seconds (default 30) between downloads and skips files already cached
(`--force` downloads them again). `--from FILE` copies a STEP file saved by hand into the cache for one part.
Progress goes to stderr. Output keys: `cache` and `files`, one row per part with `status` (`cached`, `downloaded`,
`imported`, `failed: ...` with a `hint`, or why there is no file). A failed download is a row, not an error: the part
keeps its model. Tracing, optimizing and the parts list never need these files. `audit` and `--vendor-bodies` need
them; `step` and the viewer use them where cached and a model of the part otherwise.

```bash
uv run optomech fetch --scene examples/beam_expander.yaml
```

MCP: `fetch_vendor_files(part_numbers, scene_yaml | scene_path, local_file)`. `local_file` is `--from`.

## audit

```
optomech audit [PART ...] [--record]
```

Measures each named part's vendor STEP body (all parts when none is named) and compares its outer dimensions with
the record. A cached body needs the `cad` extra. `status` per part is `agrees` (at least one field measured, every
one within tolerance), `differs: FIELDS`, `not measured` (a body and datum are here, but the audit has no rule that
measures this kind), the verdict stored in the record when the body is not cached (`agrees (recorded DATE)`), `no
vendor body`, `synthetic` (a generated part) or `no body (fiber)`. A field that could not be read off the body (an
aspheric face with no point to sample) is named after the verdict: `agrees; not measured: asphere1 sag`. `checks`
lists each field with the record's value, the body's, and whether they agree (`null`: not measured); an aspheric
face's row adds `samples`, the number of points compared. `--record` writes the outcome into each named part's
record (`mechanical.step.audit`); it needs the body in the cache. Output keys: `parts` and `summary` (`agree`,
`differ`, `not_measured`, `from_record`, `synthetic`, `fiber`, `no_vendor_body`).

```bash
uv run optomech audit LA1509-A
```

MCP: `audit_parts(part_numbers)`. It cannot `--record`.

## audit-dimensions

```sh
uv run optomech audit-dimensions LA1509-A --tolerance-mm 0.05
```

This reads recorded STEP measurements offline. Omit the part numbers to
check the entire catalog. Compare the values in `checks` and inspect
`unchecked_fields` before choosing a part. A measurement that could fall
on either side of the tolerance after rounding is `uncertain`. Its
`difference_interval_mm` gives the range of possible differences due to
rounding. For unresolved audits, check `source_note` for vendor caveats and
`missing_step_frame` for the coordinates still needed to place the STEP
body. A file URL alone does not establish the part's datum. A changed
record can make an earlier audit `stale`. Check critical dimensions against
the current vendor drawing. Use `audit` to measure a cached STEP body again.

MCP accepts `audit_dimensions(part_numbers, tolerance_mm)`. In Python use
`optomech.parts.audit.audit_catalog_dimensions`.

## lens-audit

```
optomech lens-audit PART FILE [--element N]
```

Compares a catalog lens record with a Zemax (`.zmx`, `.zar`) or CODE V (`.seq`) file on this machine, surface by
surface. Output keys: `part_number`, `status`, `file` (what was read, and which way the lens faced in it), `checks`
(each number with the record's value, the file's, the difference and whether it is within `tolerance`),
`not_mapped` (what the file holds that the engine cannot represent, such as coatings), `tolerance`, `summary`.
`--element N` picks one glass element (1, 2, ...) of a file that holds several.

```bash
uv run optomech lens-audit AL1225-A tests/data/lensfiles/al1225_synthetic.zmx
```

MCP: `audit_lens_file(part_number, file_path, element)`.

## lens-library

```bash
uv run optomech lens-library tests/data/lensfiles
uv run optomech lens-library /path/to/collection --vendor "Edmund Optics" > review.json
```

Use the Python CLI or the CAD package. The command recursively scans local Zemax
(`.zmx`, `.zar`) and CODE V (`.seq`, `.len`) files. Only set the vendor for a collection from one supplier.
Each result identifies a file by relative path and SHA-256. A prescription can yield several glass
elements. A rejected file with no readable elements counts once.

- `draft` includes YAML for a representable lens.
- `review` also includes YAML. Check the warnings for duplicate identifiers, model glasses, missing
  materials or coatings the reader could not map.
- `rejected` explains why the reader could not produce a lens record.

The command leaves the catalog unchanged. It extracts lenses and omits system spacing and layout.
Confirm stock numbers, apertures, coatings and mechanical data before installing any draft.
Keep the input files and review output local. To try a public collection, point the command at a local
[RayOptics](https://github.com/mjhoptics/ray-optics) installation containing example files.

## lens-import

```
optomech lens-import FILE [--part-number PN] [--vendor V] [-o FILE.yaml] [--force] [--reverse] [--element N]
```

Drafts a catalog lens record from a Zemax or CODE V file. It refuses, naming the surface, a lens the engine cannot
represent. `--reverse` turns the lens around (the file's last face becomes `r1`). `record` is always the record as JSON. Without `-o`,
`record_yaml` is the same record as YAML text; with it, the YAML is written to that file and `saved` is its path.
Output keys: `part_number`, `file`, `not_mapped`, `warnings`, `record`, and `record_yaml` or `saved`. The draft lacks the clear aperture, coating band, nominal focal lengths and STEP
datum: add them, then place it as described in [catalog-schema.md](../catalog/catalog-schema.md#adding-a-part).

```bash
uv run optomech lens-import tests/data/lensfiles/la1131_synthetic.seq --part-number LA1131-DRAFT --vendor Thorlabs -o LA1131-DRAFT.yaml
```

MCP: `import_lens_file(file_path, part_number, vendor, output_path, element, reverse, overwrite)`. `overwrite` is
`--force`.

## sequential-convert

```
optomech sequential-convert FILE -o OUTPUT [--native] [--strict] [--aiming paraxial|iterative] [--material NAME=MODEL]
```

Select the destination by extension. Use the full CLI for this command.
See [system exchange](../../optomech/scene/guide/sequential.md#exchange-a-fixed-optical-system)
for supported geometry, units and limits. The default YAML output retains the
ordered surface table. Use `--native` for traceable singlet YAML and `--strict`
to reject conversion warnings. Existing files are protected.

For Optiland 0.7.1 JSON, check the aiming mode in the original design. Its
serializer can omit the strategy. To solve for stop intercepts through a
powered front group, use `--aiming iterative`. Repeat `--material` for each
input name that needs an explicit dispersion model.

```sh
uv run optomech sequential-convert wide.json -o wide.yaml --aiming iterative --material SF1=SCHOTT-SF1
uv run optomech sequential wide.yaml --rays 257
```

Here the local `SCHOTT-SF1` alias selects SCHOTT. Use `SF1=HIKARI-SF1` for HIKARI.
For calcium fluoride, `CAF2=CaF2-Daimon-20` selects the Daimon model at
20 °C. Check the reported dispersion sources and indices at the prescription
wavelengths. An override applies to every occurrence of the input name.

MCP uses `convert_sequential(file_path, output_path, native=False, strict=False,
aiming=None, material_overrides=None)`. Pass a mapping such as
`{"CAF2": "CaF2-Daimon-20"}` for `material_overrides`.

## sequential

For a [surface table](../../optomech/scene/guide/sequential.md#trace-a-surface-table)
use the full CLI or `uv run optomech sequential FILE`. Add `--configurations cases.yaml`
for named surface overrides or `--focus-gap-mm LO HI --optimize solved.yaml` to
focus a planar sensor. Use `irradiance FILE image --sequential --size-mm 16 16`
for a geometric image. Bench export requires singlet geometry.

Use `--aiming iterative` to solve for each physical stop intercept. For a
[surface optimization plan](surface-optimization.md), combine `--optimize solved.yaml`
and `--imaging` to compute diffraction at the selected design. The first
prescribed field is imaged unless overridden by `--field-deg X Y`.

```sh
uv run optomech sequential examples/sequential/optimize_doublet.yaml --optimize solved.yaml --imaging --samples 256
```

For singlets use `optomech sequential FILE --optimize solved.yaml` for a bounded active-set solve.
Add `--strategy projected` to compare with steps clipped to the permitted range.
The experimental `--strategy trust-region` uses adaptive differences and checks
the local model before stopping. A provisional `optimization.stop` of `local`
leaves `optimization.converged` false.

Trace a centred [prescription](../../optomech/scene/guide/sequential.md) at its fixed image plane.
Set `--rays` per wavelength (default 200) and `--batch-size` to limit working memory.
Use `--bench` to save the corresponding bench scene to a new file.

```sh
uv run optomech sequential examples/sequential/singlet.yaml --rays 10000 --batch-size 2048
uv run optomech sequential examples/sequential/singlet.yaml --export-only --bench singlet_bench.yaml
uv run optomech trace singlet_bench.yaml
```

For singlets the MCP tool `sequential_design` returns `bench_yaml` inline. Set `export_only=true` to skip tracing.
Use `--optimize solved.yaml` to apply the bounded variables before tracing and export.
Add `--imaging --samples 256` for the diffraction PSF and MTF, `--png spot.png` to
plot both and `--defocus-mm -0.05 0 0.05` to compare image planes. Use new filenames.
MCP accepts `optimize`, `imaging`, `samples`, `weights` and `defocus_mm` and returns
the solved prescription in `prescription_yaml` when requested.

Use `--field-deg 2 0` to image a field at 2° towards detector x. Compare
`mtf` and `sagittal_mtf` and read each colour's `chief_image_mm` to check
lateral colour. Specify geometric fields independently with repeated
`--trace-field-deg X Y` arguments, for example `--trace-field-deg 0 0 --trace-field-deg 2 0`.
MCP accepts `fields_deg=[[0, 0], [2, 0]]`. These fields share the optimization
weight equally. Each field reports per-colour distortion, field curvature and
chromatic shifts under `by_source` in its `aberrations` entries.
MCP accepts `field_deg=[2, 0]`.

## physical

For a relay with a tight internal focus, set the computational width at
each intermediate plane with repeated `--plane-width-mm` arguments, for
example `--plane-width-mm mid=0.42 --plane-width-mm B=3.2 --output-width-mm 3.2`.
The names must occur on the traced path. Python and MCP accept
`plane_widths_mm={"mid": 0.42, "B": 3.2}`. See the
[propagation guide](../../optomech/scene/guide/diffraction.md) for sampling checks.

```bash
uv run optomech physical examples/soft_aperture.yaml camera --source laser --width-mm 8 --samples 512 --png spot.png
```

The Gaussian filter has a peak transmission of 0.96 and a 1/e² radius of 1.3 mm.
The incident beam radius is 1 mm. Integrating the product of those two Gaussians
gives a transmitted fraction of `0.96 × 1.3² / (1 + 1.3²)`, or 0.60312. Look for
that power at `soft_aperture` in `path`. At `camera`, 50 mm farther along,
`d4sigma_mm` gives 1.58545 mm on both axes.

The standard installation includes this calculation. Give `--png` a new filename
or omit it for JSON alone. The MCP tool is `physical_optics`. In Python you can
also read the complex field.

```python
from optomech import load_scene, physical_optics

scene = load_scene("examples/soft_aperture.yaml")
out = physical_optics(scene, "camera", source="laser", width_mm=8, samples=512, padding=2)
print(out.report["power"], out.report["diagnostics"])
intensity = out.irradiance
```

`out.x_mm` gives the pixel centres on both axes, with x increasing along columns
and y along rows. `out.field` is a complex grid for one coherent component.
For mixed orientations it stacks the grids along the first axis. `out.irradiance`
sums their intensities. To reuse a trace, pass `result=trace(scene, record_paths=True)`
from the same unchanged scene with full segments and hardware blocking.

For a fibre relay, let the solver choose the pupil and detector widths.

```bash
uv run optomech physical examples/fiber_to_fiber.yaml fiber_out --source fiber_in --samples 512
```

Use `--solver auto` (default), `angular_spectrum`, `scaled`, `surface` or `mesh`. Set
`--width-mm` for the common grid or pupil and `--output-width-mm` for a separate
detector window with `scaled`, `surface` or a focal `mesh` calculation. For a tilted
or displaced lens, [mesh propagation](../../optomech/scene/guide/diffraction.md#tilted-and-displaced-optics)
uses the detector's local axes. Python, MCP and YAML use `solver`,
`width_mm` and `output_width_mm`. The returned `width_mm` describes the image.
In the viewer choose **Physical optics** in the monitor panel. Fast uses up to
128 samples per side. Progressive refines to the same grid as Full.

To refine the sampling automatically, use the complete CLI, for example

```bash
uv run optomech physical examples/fiber_to_fiber.yaml fiber_out --source fiber_in --samples 256 --tolerance 0.01 --max-samples 1024
```

The Python API and MCP accept `tolerance` and `max_samples`. The tolerance
is a fraction between zero and one. The sampling limit must exceed the initial
sample count and its product with padding cannot exceed 2048. Inspect
`convergence.samples`, `changes` and `converged`. The calculation withholds
coupling when refinement fails. Repeat with a larger window to check clipping.
Agreement across sample counts alone cannot establish that the window fits.

To see the two returns at the Michelson output, run

```bash
uv run optomech physical examples/michelson.yaml cam --source HeNe --width-mm 4 --samples 256
```

Each arm contributes 0.218691 in isolation. The power sum is 0.437382 and
constructive interference adds another 0.437382 at this port. Read `power`
for the combined 0.874764. At a fibre, `coupled_power` measures the part in
the receiving mode and `coupling` is its fraction of the port power. The [propagation
guide](../../optomech/scene/guide/diffraction.md) covers supported optics, sampling
limits and how to request the calculation from YAML.

## diffraction

```
optomech diffraction SCENE DETECTOR --source NAME --width-mm W (--focal-length-mm F | --distance-mm D)
                       [--samples 128] [--padding 4] [--diameter-mm D | --slit-mm W H] [--radius-mm R]
                       [--mfd-um M] [--png FILE]
```

Samples the traced field of one source on a monitor or detector (the pupil, a square of side `--width-mm`) and
propagates it as a scalar field to a virtual observation plane: through an ideal lens of focal length
`--focal-length-mm` to its focal plane, or through `--distance-mm` of air. `--diameter-mm` or `--slit-mm` adds a
hard stop at the pupil. `--radius-mm` adds the encircled energy within that radius, and `--mfd-um` the coupling into
a centred Gaussian fibre mode of that diameter (in um). The virtual lens and stop do not change the scene. Output
keys: `pupil` (how the field was sampled), `input_power`, `transmitted_power`, `peak_power_per_mm2`, `peak_mm`, the
irradiance cuts through the axis (`axis_mm` with `horizontal_per_mm2` and `vertical_per_mm2`), `encircled_energy`
and `fiber` when asked for, and `diagnostics`. Choose an unclipped monitor before any aperture as the pupil. Needs
the `wave` extra (HCIPy; `pip install "optomech[wave]"`):

```bash
uv run --extra wave optomech diffraction examples/plates/pupil.yaml pupil --source green --width-mm 8 --focal-length-mm 100 --slit-mm 1 4
```

MCP: `pupil_diffraction(...)`, the same arguments with `png_path` for `--png`. Start the server with `uv run --extra wave optomech mcp`.

## fiber-scan

```
optomech fiber-scan SCENE DETECTOR --source NAME [--offsets-mm D ...] [--rays N]
```

Experimental. For a centred Gaussian beam, one round lens and a fibre detector in air, the coupling at each axial
fibre offset in `--offsets-mm` (1 to 501 values; positive moves the fibre away from the lens). Output: `samples`
(`offset_mm`, `coupling`, `coupled_power` each) and `best`, the best sampled offset. Confirm a result with `beam`
before relying on it. Needs the `wave` extra:

```bash
uv run --extra wave optomech fiber-scan examples/plates/fiber_scan.yaml fiber --source beam_a --offsets-mm -0.02 0 0.02
```

MCP: `fiber_scan(detector, source, scene_yaml | scene_path, offsets_mm, rays)`, on a server started with the `wave`
extra.

## catalog

```
optomech catalog [--port 8766]
```

Serves the catalog page at `http://localhost:8766`: per part, the vendor body (where cached), the engine's model of
the part and its part frame, drawn on top of each other. Use it to check a new part's frame. The list shows the
verdict stored in each record and loads no vendor body; opening a part measures it on its cached body then. A part
with no vendor body here (a generated part, a file not fetched) shows the engine's model alone; a fibre has no solid.
The page works offline. Drawing solid models requires the `cad` extra. The server runs until stopped.

## generic

```
optomech generic [--write]
```

Checks each record in `optomech/parts/catalog/generic/` against the generators in `optomech/parts/generic/`. It
prints `directory`, `seed`, `parts` and an empty `stale` list, or exits with status 2 naming the records that
differ. `--write` rewrites them. Run it after any change to the generators.

## mcp

```
optomech mcp
```

Serves every MCP tool above over stdin and stdout. The repository's `.mcp.json` registers it for Claude Code. The
server's instructions tell an agent how to work: read `scene_guide`, find parts, trace, act on `diagnostics`,
optimize and verify the resulting bench. `scene_guide()` returns the core format. Request a topic with
`scene_guide(topic="report")` or the whole guide with `topic="all"`. The resource
`optomech://scene-guide` also serves the full text.

Choose one local stdio command. The [agent guide](https://e-yzc.github.io/OptoMech/agents.html)
includes a scene you can trace without a checkout. For `trace_scene`, pass the YAML text as
`scene_yaml` or the absolute file path as `scene_path`.

| Installation | Command | Arguments |
| --- | --- | --- |
| PyPI | `uvx` | `["--python", "3.12", "--from", "optomech==0.1.0", "optomech", "mcp"]` |
| Installed wheel | Full path to the environment's `optomech` executable | `["mcp"]` |
| Git checkout | `uv` | `["run", "--directory", "/absolute/path/to/OptoMech", "optomech", "mcp"]` |

Request `collisions="primitives"` for approximate overlap checks. For solid geometry and STEP export,
install the `cad` extra. With `uvx`, use `"optomech[cad]==0.1.0"` after `--from`.
To trace with vendor geometry, [cache the STEP files](#fetch) for your
scene and pass `vendor_bodies=True`.

## Development

```bash
uv sync --compile-bytecode                            # once
uv run pytest -q                                      # fast tests; --slow adds the long ones, -n auto uses all cores
uv run --with optiland==0.7.1 pytest -q tests/verification    # the engine against an independent ray tracer (Optiland)
uv run ruff check optomech tests
uv run mypy
```
