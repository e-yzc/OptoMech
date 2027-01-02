## Optimize

For a runnable comparison of worst-field focus and a custom Python objective, see
[the two-field example](design.md) or request `scene_guide(topic="design")`.
Use `targets` for the least-squares solve below. Use [a scalar objective](#worst-field-focus-and-one-sided-limits)
when the largest spot or an engineering limit determines the answer.

Do not tune distances and angles by hand. Say what may move and what a detector should measure, and let
`optimize` (the `optimize_scene` tool) solve for it. The parts stay as they are: only positions and angles change.

The default least-squares strategy solves the bounded damped step with an active set and adjusts damping
using the measured and predicted improvements. Use `--strategy projected` to compare with the older
clipped step. For scalar objectives the default is `hybrid`. Use `--strategy poll` for direct polling.

The Python CLI and the CLI with CAD also support these options

```sh
uv run optomech optimize examples/fiber_confocal_draft.yaml --ray-stage 250 --ray-stage 750 -o solved.yaml
uv run --extra search optomech optimize examples/worst_field.yaml --starts 4 --max-iterations 120
```

For `targets`, each ray stage spends up to four iterations on a smaller pupil sample. Counts must increase
and remain below every sampled source's full count. Explicit launch lists stay fixed. The solver compares
the warm start to the original placement at full resolution and keeps it only if it improves the merit.
Final refinement and verification use the full counts. The reported merit history covers full-resolution
placements. Launch totals include warm-up work. In Python use `ray_stages=(250, 750)`.

For `objective`, `starts=4` requests deterministic multi-start search under one iteration budget.
See [search options](../../../docs/reference/design-optimization.md#choosing-the-search) for details.

### Reading a run

The editor plots merit or objective against cumulative rays. Hover over the curve or focus it and use
the arrow keys, Home and End to inspect trials. Blue points mark improvements, grey points mark other
trials, and the outlined marker is the independent check of the written placement. When all values are
positive and span more than two decades, the vertical axis switches to a log scale.

Use `uv run optomech optimize examples/worst_field.yaml --search-report` or set `search_report=True`
in Python's `optimize` or MCP's `optimize_scene` to request the detailed driver. The CLI with CAD
supports the same flag. The standalone optical binary uses compact reports. Python's `optimize_dict`
and `optimize_design` include the `search` block automatically.

- `search.search_converged` records numerical termination before verification. `search.verification`
  distinguishes `passed`, `limits_missed` and `invalid`. Check the final targets, constraint margins
  and scene diagnostics separately from convergence. Verification concerns optical measurements.
- `search.history` includes the start, trials and final verification. Trial values can be null when a
  trace is invalid. Cumulative ray counts include derivative probes and warm-up work. Earlier sampling
  stages have their own totals under `search.stages`. The plot uses only full-resolution scores.
- `accepted` and `rejected` count least-squares proposals. For scalar search they count improvements
  to the best feasible-first rank and other newly scored trials, including Sobol samples. The initial
  evaluation, cached placements and final verification are excluded. Long histories retain at most
  512 points and set `sampled`. The counts remain exact.
- `search.model` summarizes the final least-squares Jacobian before output rounding, with each column
  scaled by half the variable's travel range. A rank below the column count means some movements cannot
  be distinguished locally. The condition number is null in that case. `projected_gradient_inf` measures
  the largest absolute component of the gradient of half the squared merit after removing outward
  descent at active bounds. A small value can accompany a missed target. Slopes are unavailable for
  derivative-free searches, after remounting or if the final derivatives are unreliable.

For alignment on an installed mount, write the initial reading on the element, for
example `adjust_yaw_deg: 0` on a KM100 mirror, then use
`{of: M, vary: adjust_yaw_deg, min: -1, max: 1}` in `variables`. This keeps the
base and holder fixed. Bounds must fit the available travel. See the
[mount settings and worked example](../../../docs/reference/installed-adjustments.md).

Run `optomech optimize mirror.yaml --installed -o solved.yaml` to enforce
this distinction. A request to translate or turn an entire mounted element,
cage member or source with a body fails before the solve. Use an available
`adjust_*` control for mounted optics. Unmounted measurement planes can
still move. In Python, pass `installed=True` to `optimize` or `optimize_dict`.
In MCP, set `installed=true` on `optimize_scene`.

```yaml
optimize:
  variables:
    - {of: C_in, vary: along_axis, range: 3}      # may slide 3 mm either way along its own axis
    - {of: BS, vary: yaw_deg, range: 1}           # may turn 1 degree either way
    - {of: fiber_out, vary: y, min: 105, max: 112}
    - {of: [L1, L2], vary: x, range: 10}          # several names move together
  targets:
    - {at: monitor, measure: wavefront_rms_waves, reference: plane}    # collimated there
    - {at: fiber_out, measure: wavefront_rms_waves, reference: focus}  # focused on it
    - {at: fiber_out, measure: centroid_mm, target: [0, 0]}            # and centred
```

A variable names a source or an element in `of`, and what to `vary`: `x`, `y`, `z` (its position), `along_axis`
(a slide along its own axis), `yaw_deg` or `pitch_deg` (the element must give its direction that way, not as `axis`),
or the angle of a polarization element as written in its entry: a polarizer's `transmission_axis_deg`, a
waveplate's `fast_axis_deg` (each the way it is turned in its rotation mount) or a bare `faraday_rotator`'s
`rotation_deg` (a rotator part's rotation is its record's).
Every variable needs limits: `range` (how far from where it is now, either way) or `min` and `max`.
The starting scene matters: the search goes downhill from it, so start from a layout whose beam already reaches
the target detectors.

A target names a detector or monitor in `at` and a `measure`, one of the report's keys:

| measure | target | default tolerance | use |
|---|---|---|---|
| `centroid_mm` | `[x, y]`, default `[0, 0]` | 0.001 | put the beam on a point of the detector |
| `tilt_mrad` | `[x, y]`, default `[0, 0]` | 0.01 | make the beam arrive along the detector axis |
| `rms_radius_mm` | default 0 | 0.001 | focus (target 0) or set a beam size |
| `divergence_rms_mrad` | default 0 | 0.01 | collimate |
| `wavefront_rms_waves` | default 0; needs `reference: plane` or `focus` | 0.01 | collimate or focus, judged as a wave |
| `power` | required | 0.01 | keep light from being cut |
| `coupling` | default 1 | 0.01 | couple into the single-mode fibre at a detector with `fiber` or `mode_field_diameter`, each source at its own wavelength's mode |
| `port_power` | required (0: a dark port) | 0.001 | the power the field puts on a port where paths meet (an interferometer) |
| `visibility` | default 1 | 0.01 | make the two brightest paths at a detector overlap (fringe contrast) |
| `beam_diameter_mm` | required, mm | 0.001 | set the size of a Gaussian beam: the larger of its two 4-sigma (1/e^2) diameters along its principal axes at the detector or monitor (from the traced field; a `gaussian` source; with light of several sources, give `source`) |
| `beam_diameter_min_mm` | required, mm | 0.001 | the smaller of those two diameters (with `beam_diameter_mm`: make a beam round, or set an elliptical one) |
| `waist_diameter_mm` | required, mm | 0.001 | the larger 4-sigma diameter of the beam's waist (wherever along the axis it lies) |
| `stokes_s1`, `stokes_s2`, `stokes_s3` | required, between -1 and 1 | 0.001 | set the polarization (Stokes over S0; a polarized scene only) |
| `dop` | required, between 0 and 1 | 0.001 | the degree of polarization |
| `pol_angle_deg` | required, degrees | 0.1 | turn a linear polarization to an angle (compared modulo 180 deg) |

`tolerance` is how close counts as met, and it is the weight: errors are compared in units of it.
`source: NAME` restricts a target to the light of one source.
For `port_power`, `visibility`, `coupling` and beam or waist diameters, the selected light
must cross the measurement plane in one direction. On a two-way monitor, set
`direction: forward` or `direction: backward`, or select a source whose light crosses
only one way. Rays carrying zero power do not affect this check.
`wavefront_rms_waves` takes each beam's wavefront on its own, as the report does: the light of each source, and of
each path and direction of one source (an interferometer's arms), is fitted apart, and the target reads the root of
the power-weighted mean of their squared RMS. A delay between beams is no aberration; the fringe it makes is for
`port_power` and `visibility`.
A `coupling` target uses the selected model throughout the search. With the default `paraxial` model,
paths add without interference. If a full trace shows field coupling in place of a rough estimate,
compare the target with `fiber.paraxial_coupling`. With `coupling: {model: field}`, light that
arrives without a beamlet counts as uncoupled and each source at an interferometer's port counts
with its share of `port_power`. A coupling wanted at 1 judges every wave source (of the target's `source`, where it names one), also one
whose light reaches the face only after a move: the search counts it as soon as it arrives, as the report does.
The standard CLI and MCP optimizer needs light on every target at the start, even for a zero-power goal.
A dark interference fringe with arriving rays is valid. A missed detector cannot start the solve.
Python `optimize_dict(..., prealign=True)` can first try to steer a missed beam onto its detector.
For a zero upper bound, check the final beam path to distinguish interference from a missed detector.
For centroid and RMS radius targets with 2 to 64 element pose controls,
the solver can differentiate the paths recorded in the current 3D trace.
This covers fixed launches, rotationally symmetric refractors, mirrors and
detectors in unpolarized geometric scenes. Rays for each target and wavelength
must follow the same sequence of surfaces. The local model holds that path
fixed. Every candidate gets a fresh scene trace including hardware blocking.
A replay that disagrees with the detector coordinates, an unsupported scene
or more than one million ray-variable combinations uses numerical probes.

The solver batches finite-difference probes using the trace memory estimate. The estimate is
not a hard cap. The base trace, a single probe and the stored Jacobian can together exceed it.

The result gives each variable's change and whether it stopped at a limit, each target before and after and whether
it is met, and `diagnostics` to act on. Two matter most. "The targets do not separate these variables" means the
split between them is arbitrary: two lenses that can both refocus one detector, for instance. Fix one, or add a
detector that sees one of them alone. A variable "at its limit" means the targets are out of reach in the range given.
To hold a beam on its way (collimated between two lenses, say), put a `monitor` there and target it: unlike a
detector it does not stop the light. To couple into a fibre, give the detector a `fiber` (or a `mode_field_diameter`) and target
`coupling`: it steers by how the light falls into the fibre's higher modes, which says which way the fibre is off
(sideways, tilted or out of focus), and weighs a coupling c by -ln c, which grows as the square of the spot's offset
in mode radii, so it converges from a start whose spot misses the core by several mode radii (coupling 1e-5 or
less). Beyond about 25 mode radii the overlap is nothing in float64: the result's `status` is then `no_slope` and a
diagnostic gives the offset; add a `centroid_mm` target at the fibre to bring the spot in first. Several coupling
targets are traded as the product of their couplings, so the search finds the compromise between two wavelengths
rather than buying one at the cost of the other. `port_power` and `visibility` need a `gaussian` source (or
`diffraction: true`) and work where the light arrives along several paths: a port wanted dark (target 0) steers by
the field's phase between the paths, so a mirror moved by a fraction of a wavelength (give it a `range` of a few
1e-4 mm) finds the dark fringe; a visibility wanted at 1 is weighed by -ln, as a coupling, so it removes a tilt or a
mismatch from far off. A `no_slope` status means the same for any target: nothing the
variables do changes it to first order, so where the search stopped is no solution. The search keeps an element
that starts in front of a target detector in front of its plane; a variable stopped there says so.

`sensitivity` says how critical each variable is at the solution, with the others held: `slopes_per_unit` (how
far each measure moves per mm or degree), `holds_targets` (how far the variable may move down and up before a
target leaves its tolerance) and `limited_by` (that target). A narrow window is a placement to take care over,
or to give a fine adjuster. It is a linear estimate from the last step of the search. For a `coupling` target the
window is how far the variable may move before the coupling drops by the tolerance.

The solver estimates slopes before rounding the solution to six decimal places in mm or degrees.
Target values come from the rounded solution. Verify any predicted placement window near or below
0.000001 mm (1 nm) or 0.000001° by tracing the actual settings.

For a clipped Gaussian at an ideal lens's focus, moving the detector by even one slope probe
(0.00001 mm) can switch the beam diameter calculation from masked-pupil propagation to beamlets.
This can produce an artificial change in width. The solver warns about such switches and returns
`sensitivity: null` if the final probes use different models. Check nearby positions and repeat with
more rays before relying on the optimum.

By default, posts, holes and collisions are checked on the solved scene and reported in `scene_diagnostics`.
Set `avoid_collisions: true` alongside `variables` and `targets` to start from a clear layout and reject colliding
placements during pre-alignment and optimization. The check uses boxes and cylinders, treats up to 0.05 mm of
overlap as contact, and checks both the exact pose and the six-decimal output. The solver retries with smaller
steps. A `collision_limit` status means every trial in the last iteration collided. Diagnostics give the count
and last conflict. The check covers individual placements only. It does not check the motion between them,
post reach or hole alignment. Sensitivity still estimates optical tolerances alone. Check the final assembly
against solid bodies where fit matters.

### Ray budgets in Python

`optimize_dict(..., max_rays=N)` limits the rays launched during the search and final
verification. `least_rays(data, prealign)` gives the initial reservation, allowing for
a possible automatic polarization retrace at each placement. A dark starting layout
may need extra budget for chief-ray steering and a capture check. The solver reports
actual launches in `rays_traced`, including polarization copies, automatic repeats,
neighbour rays and paraxial fibre chief traces. Unused reservations remain available
to the search. If a step could exceed the budget, the solver keeps the best placement
and returns `ray_limit`.

With a budget, wavelength warnings cover only light that actually reaches each optic
in the final verification. An obstructed path can therefore produce fewer warnings
than the separate check through hardware in an unrestricted report.

### Worst-field focus and one-sided limits

For a single scalar objective, replace the `targets` list with `objective` and optional `constraints`.
Run `uv run optomech optimize examples/worst_field.yaml -o /tmp/focus.yaml` or use the same scene with
`optimize_scene`. Two fans focus at 8 and 12 mm. The blur radii balance at z = 10.6667 mm.

```yaml
optimize:
  variables:
    - {of: camera, vary: z, min: 7, max: 13}
  objective: {at: camera, measure: rms_radius_mm, group_by: source, aggregation: max, weighting: uniform}
  constraints:
    - {at: camera, measure: rms_radius_mm, group_by: source, weighting: uniform, max: 0.23}
```

The standalone native solver can translate several inline optics and the
terminal detector along x, y or z with `range` or `min` and `max`.
It checks a conservative clearance envelope over the full travel.
Use a new output path for the solved scene. The complete CLI handles
existing destinations, linked variables, rotations, mounted components,
least-squares targets and layouts needing more detailed collision checks.

If the scene also contains a monitor named `stop`, add `- {at: stop, measure: coverage, min: 1}`
to `constraints`. Rays can miss the monitor and still reach the camera.

Each measurement selects a detector or monitor with `at`. Use `source: beam` or `sources: [left, right]`
to limit the measurement to specified launches. By default every source participates. Each group has its
own centroid. `group_by: field` (default) uses the source and field ID, with one field per ordinary source.
`group_by: source` combines fields within each source. `weighting: power` (default) weights rays by their
incident power. `uniform` counts each arriving sample equally. Minimize the largest (`aggregation: max`,
default) or mean (`mean`) group RMS. By default every launch in each group must arrive. Lower
`min_coverage` only if partial spots are meaningful. Set `require_chief: true` to require a unique arriving
chief in each spot. Empty spots are invalid.

Every constraint checks all selected groups against one `min` or `max`. For `measure: coverage` the bound
is a fraction. For `rms_radius_mm` it is a length. Read `feasible`, each constraint's `margin` and
`limiting_field` separately from search `converged`. Positive margins are inside the limit. The search uses
bounded direct trials and verifies the selected placement at the precision written to the solved scene.
It can stop at a local minimum. Least-squares prealignment, gain thresholds, sensitivity and optimization
plots apply only to `targets`. Python callbacks are available through `optimize_design` in Python only.
