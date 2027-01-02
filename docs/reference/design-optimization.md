# Scalar optimization in Python

`prepare_scene` returns a design you can pass to `optimize_design` or evaluate directly. A scalar objective receives
the current `Evaluation`, including `evaluation.params`, `evaluation.scene`, named hits, and the raw `TraceResult`.
Use absolute placements in the design's coordinates. `history=False` is enough for detector hits. Keep history for
surface and path queries.

```python
from optomech import optimize_design, prepare_scene, score_design

design = prepare_scene("bench.yaml", history=False)
objective = {
    "at": "camera", "measure": "rms_radius_mm", "group_by": "field",
    "aggregation": "max", "weighting": "uniform",
}
constraints = [{"at": "camera", "measure": "coverage", "min": 1.0}]
result = optimize_design(
    design, {"camera.z": (255.0, 275.0)}, objective,
    constraints=constraints, initial={"camera.z": 265.0},
)
evaluation = design.evaluate(result["params"])
qualification = score_design(evaluation, objective, constraints)
```

`group_by="field"` measures each source's fields separately. Use `group_by="source"` for one spot per source.
Select a single source with `source`, or use `sources` to pass a list of names. An RMS objective can minimize the
largest group radius (`aggregation="max"`, the default) or the arithmetic mean of group radii. Each group uses
equal ray weights with `weighting="uniform"` or arriving optical power with `weighting="power"` (the default).
Both modes measure the spread about the group's own centroid in detector-local x and y.

An RMS measurement requires full ray coverage by default. An explicit `min_coverage` can relax this requirement.
A group with no usable radius still makes the measurement invalid. `require_chief=True` also requires a unique
arriving chief in each selected group. A `coverage` bound compares the number of unambiguous arrivals with the number
of expected launches, including completely absent groups. A `min` bound applies to the smallest group measurement
and `max` to the largest. `margin` is signed in measurement units, with zero on the bound. The result names the
limiting source and field for each bound, and the largest contributing field for an RMS objective.

## Callbacks

An objective can return any finite real loss to minimize, including a negative value. A constraint callback returns
a signed margin, with zero or above considered feasible. `None`, `NaN` and infinite values indicate a failed
measurement. Exceptions raised by a callback propagate to the caller. When computing a spot from surviving rays,
check the expected count, the named path or both before returning a loss. The callback defines which rays it needs.

The following constraint checks that the two named fields have unique chiefs at the detector and that
their separation is at least 0.2 mm. It can be added to the coverage bound in the previous example.

```python
from math import dist

def chief_step(evaluation):
    fields = evaluation.hits("camera", source="fan").grouped()
    by_field = {field.field: field for field in fields}
    a, b = by_field.get("center"), by_field.get("edge")
    if a is None or b is None or a.chief is None or b.chief is None:
        return None
    return dist(a.chief, b.chief) - 0.2
```

The derivative-free search polls nearby placements within bounds and reduces its step near a local optimum. Its
`tolerance` is in fractions of each parameter's range. If `initial` is omitted, the search starts at the midpoint
of each bound. When the initial placement violates a constraint, valid feasible trials take priority and the
search otherwise favors lower violations. A missed or ambiguous hit cannot win on an invalid partial spot.

Use `converged` for numerical progress and `feasible` for a valid result that meets the final bounds.
`valid` indicates whether the objective and constraints could be measured. A search can converge at an infeasible
placement. `objective`, limiting fields and constraint
margins are scored on a fresh verification trace. Both `max_evaluations` and `max_rays` reserve room for that trace.
`rays_traced` counts the launches actually used.

## Choosing the search

The default `strategy="hybrid"` estimates local objective and margin slopes from coordinate trials.
It projects a descent step into the linearized constraints within the current search radius. At a sharp
ridge it tries paired movements inferred from losses on either side. Every candidate still has to improve
the actual score. The solver also polls rotated directions and shrinks the radius after unsuccessful polls.
Use `strategy="poll"` for the original direct search. Neither strategy certifies a global minimum.

Prepared scenes evaluate independent probes in batches of up to 16, subject to the trace memory estimate.
Set `batch_size=1` for serial execution. Explicit ray and evaluation caps also use serial execution so
a failed batch cannot consume the verification budget. YAML placements share scores at identical written
coordinates. Callback parameters keep their full precision.

For multiple basins, install the search extra with `uv sync --extra search` and run

```python
result = optimize_design(design, bounds, objective, constraints=constraints,
                         starts=4, max_iterations=150, max_evaluations=300)
```

The solver screens a deterministic scrambled Sobol sample, rounding four times the requested starts up
to a power of two. It keeps the initial point and restarts from the best distinct samples after each
local solve. Iterations, evaluations and launches are shared across all starts, with one final verification.
`starts_run` counts local solves begun. A tight budget may end the run during screening.
The reported convergence applies to the winning local solution.

## Named configurations

Use `PreparedDesignGroup` when the same search parameters must work across prepared scenes or perturbations.
Each name can map directly to a prepared scene if its placement names match the shared parameters. A
`DesignCase` maps shared parameters to the absolute placement values for that case.

```python
from optomech import DesignCase, GroupMeasure, PreparedDesignGroup, optimize_design, prepare_scene

nominal = prepare_scene("bench.yaml", history=False)
flexed = prepare_scene("bench-flexed.yaml", history=False)
group = PreparedDesignGroup({
    "nominal": nominal,
    "flexed": DesignCase(flexed, lambda p: {"camera.z": p["camera.z"] + 0.1}),
}, avoid_collisions=True)

objective = {"at": "camera", "measure": "rms_radius_mm"}
coverage = {"at": "camera", "measure": "coverage", "min": 1.0}
fit = optimize_design(group, {"camera.z": (255.0, 275.0)}, objective,
                      constraints=[coverage], max_rays=20 * group.ray_cost)
```

The optimizer applies ordinary measures independently to every case. It minimizes the largest case loss, or
the arithmetic mean with `aggregation="mean"`, and requires each case to meet its constraints. The verified
result includes each case's score and launch count under `cases`, the highest objective case under
`objective_limiting_case`, and the case with the smallest margin for each constraint under `limiting_case`.
An unavailable measurement is reported with its case and reason. Enable primitive collision checks for all
cases with `avoid_collisions=True` on the group, or enable them on individual prepared scenes.

Wrap a callback in `GroupMeasure` when it needs several traces to measure a single quantity. It receives a
`GroupEvaluation`, where `trial["nominal"]` returns the case's `Evaluation` and `trial.params` contains the
shared parameters. It can return a scalar or a pair of the scalar and a limiting case name. This example
limits drift in the chief hit between the two scenes to 0.2 mm.

```python
from math import dist

def chief_drift(trial):
    nominal_chief = trial["nominal"].hits("camera").grouped()[0].chief
    flexed_chief = trial["flexed"].hits("camera").grouped()[0].chief
    if nominal_chief is None or flexed_chief is None:
        return None
    return 0.2 - dist(nominal_chief, flexed_chief), "flexed"

drift = GroupMeasure(chief_drift, name="chief drift")
fit = optimize_design(group, {"camera.z": (255.0, 275.0)}, objective,
                      constraints=[coverage, drift], max_rays=20 * group.ray_cost)
```

`group.evaluate(params)` returns the named case traces and actual launches, including launches from a trace that
failed after launch. Inspect `trial.cases[name]` for the failure reason or call `score_design(trial, objective,
constraints)` to score the same traces. By default every case is attempted. `early_exit=True` skips subsequent
cases after a geometry error or collision during the search. Final verification still attempts every case.
The optimizer reserves `group.ray_cost` for a full trial and again for final verification, and charges only actual
launches against `max_rays`. `max_evaluations` counts whole group trials, including final verification.
