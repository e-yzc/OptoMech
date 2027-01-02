# Bench analysis and optimization with the Python API

`prepare_scene` reuses the same input rays across a series of component placements. `optimize_design` accepts a Python objective and constraints. The two-field example compares the camera positions obtained by minimizing the RMS of the two field radii and by minimizing the larger radius in the [CLI](workflows.md).

Run the blocks in order in one Python session from the repository root with `uv run python`. Each scene comes from [examples](https://github.com/e-yzc/OptoMech/tree/main/examples).

## Read a trace report

```python
from optomech import load_scene, trace_report

scene = load_scene("examples/clipped_beam.yaml")
report = trace_report(scene, collisions="skipped")
print(report["blocked"])
print(report["detectors"]["screen"]["power"])
```

`detectors.screen.power` is approximately 0.422 for unit launch power. The `blocked` list accounts for 323 rays. Setting `collisions="skipped"` disables mechanical overlap checks while retaining ray intersections with hardware. Set `collisions="primitives"` for approximate overlap checks or `collisions="cad"` for solid models with CAD installed.

## Evaluate multiple camera positions

```python
from optomech import prepare_scene

design = prepare_scene("examples/worst_field.yaml", history=False)

def radii(trial):
    spots = trial.hits("camera").grouped("uniform", group_by="source")
    if len(spots) != 2 or any(
        s.coverage < 1 or s.rms_radius_mm is None for s in spots
    ):
        return None
    return [s.rms_radius_mm for s in spots]

positions = [{"camera.z": z} for z in (8, 10, 12)]
for trial in design.evaluate_many(positions):
    print(trial.params, radii(trial))
```

`camera.z` is an absolute position in mm. At z = 8 mm the near field is in focus and the far field has an RMS radius of 0.6532 mm. At z = 12 mm the far field is in focus and the near field radius is 0.3266 mm. The coverage test excludes incomplete bundles that could bias the radius estimate.

Here the only required hit is on the camera. For a folded path, keep full history and use `trial.check_path` to verify the required sequence before scoring. A ray can reach the sensor after missing an intermediate optic. See [ray bundles and hit queries](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/ray-bundles.md).

## Apply per-field limits to the RMS objective

Take the root mean square of the two field radii with equal weights. Supply the variable bounds and constraints explicitly to `optimize_design`. The first run leaves both field radii free. The second caps each at 0.23 mm.

```python
from optomech import optimize_design

def pooled(trial):
    values = radii(trial)
    if values is None:
        return None
    return (sum(r * r for r in values) / len(values)) ** 0.5

limit = dict(at="camera", measure="rms_radius_mm", group_by="source",
             weighting="uniform", max=0.23)
for limits in ([], [limit]):
    fit = optimize_design(design, {"camera.z": (7, 13)}, pooled,
                          constraints=limits, tolerance=1e-7)
    print(fit["valid"], fit["feasible"], fit["converged"])
    check = design.evaluate(fit["params"])
    print(fit["params"], fit["objective"], radii(check))
```

| Merit and limits | z (mm) | Near RMS (mm) | Far RMS (mm) |
| --- | ---: | ---: | ---: |
| RMS of field radii | 11.2000 | 0.26128 | 0.13064 |
| Same merit with both limits | 10.8169 | 0.23000 | 0.19320 |
| Larger radius with both limits, from the CLI | 10.6667 | 0.21773 | 0.21773 |

Both Python runs report `valid`, `feasible` and `converged` as true. Feasibility applies to the constraints passed to the solver. Without the field limits, the near radius exceeds 0.23 mm by 31.28 µm. With the limits, the near radius reaches the bound. The CLI minimax solution leaves approximately 12.27 µm of margin in each field.

For a complete script see [custom_focus.py](https://github.com/e-yzc/OptoMech/blob/main/examples/custom_focus.py). For several configurations, [folded_imaging.py](https://github.com/e-yzc/OptoMech/blob/main/examples/folded_imaging.py) maps shared variables into named cases. Inspect each constraint's `limiting_case` to find which placement governs the result.

## Apply an alignment error with a fixed base

An installed adjustment changes the optic position while preserving the bolt hole and base orientation. This example applies a 1 µm displacement along y.

```python
from optomech import mechanics

bench = prepare_scene("examples/beam_expander.yaml", installed=True)
for trial in bench.evaluate_many([{}, {"L1.y": 0.001}]):
    stack = mechanics.build(trial.scene)["assemblies"]["L1"]
    print(stack["bolt_hole_mm"], stack["base_deg"], stack["optic_offset_mm"])
```

The base stays at [50, −25] mm and 270°. The optic offset changes from zero to +1 µm along y. A simulated error can exceed the travel available on a real mount. Check `bench.adjustment_limits` and the [installed adjustment guide](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/installed-adjustments.md) before treating a correction as achievable.

## Test the same build at two temperatures (beta)

The [housing example](https://github.com/e-yzc/OptoMech/blob/main/examples/thermal/housing.yaml) sends one ray from a fold mirror to a camera. The aluminium mirror support and the Invar camera support contract by different amounts. The camera allows 0.1 mm of centroid displacement from the nominal reference.

```sh
optomech thermal examples/thermal/housing.yaml
optomech tolerance examples/thermal/housing.yaml --sensitivity
```

The nominal displacement is zero at 293.15 K and about 0.1745 mm at 77 K. A plain `trace` evaluates the reference placement. The sensitivity run tests both tilt extremes. At −0.05° the cold error drops to 0.00046 mm, but the room-temperature error rises to 0.1745 mm. Neither extreme passes both cases. To check intermediate tilts, evaluate each sampled tilt at both temperatures.

```python
from optomech import prepare_tolerance
from optomech.tolerancing import thermal

path = "examples/thermal/housing.yaml"
for case in thermal(path)["thermal_cases"]:
    print(case["name"], case["measurements"][0]["value"])

study = prepare_tolerance(path)
population = study.monte_carlo(1000, seed=73, details=True)
for case in population["thermal_cases"]:
    print(case["name"], case["passed"])
print("Passed both", population["passed"])
assert study.replay(0, seed=73) == population["trials"][0]
```

For the ±0.05° tilt range and seed 73, 572 of 1,000 simulated assemblies pass at room temperature, 304 pass at 77 K and **81 pass at both temperatures**. The joint pass fraction is 8.1%. Each assembly retains its tilt during cooling, so multiplying the two marginal pass fractions would incorrectly assume independent outcomes.

Keep the scene, seed, software revision and trial index together for replay. These counts describe one sample under illustrative error bounds. A production yield estimate needs measured error distributions and a support model checked against the assembly. See the [thermal model](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/thermal.md) and [tolerancing reference](https://github.com/e-yzc/OptoMech/blob/main/docs/reference/tolerancing.md).
