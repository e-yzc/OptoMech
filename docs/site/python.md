# Compare bench designs in Python

Where should the camera go if the average blur matters more than the worst field? Use the same six rays as the [command-line focus example](workflows.md) and change only the scoring function. Then check what happens when you enforce the field limits.

Run the blocks in order in one Python session from the repository root with `uv run python`. Each scene comes from [examples](https://github.com/e-yzc/OptoMech/tree/main/examples).

## Inspect one trace

```python
from optomech import load_scene, trace_report

scene = load_scene("examples/clipped_beam.yaml")
report = trace_report(scene, collisions="skipped")
print(report["blocked"])
print(report["detectors"]["screen"]["power"])
```

The screen receives about 0.422 of the launched power. The blocked list accounts for 323 rays even though we skipped the mechanical overlap check. Use `collisions="primitives"` for an approximate check or `"cad"` with the CAD dependencies for solids.

## Reuse a launch across placements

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

These are absolute z coordinates in mm. At 8 mm the near field comes to a point and the far radius is 0.6532 mm. At 12 mm the far field comes to a point and the near radius is 0.3266 mm. The coverage check rejects a trial if losing a ray would make a spot look smaller.

Here the only required hit is on the camera. For a folded path, keep full history and use `trial.check_path` to verify the required sequence before scoring. A ray can reach the sensor after missing an intermediate optic. See [ray bundles and hit queries](https://github.com/e-yzc/OptoMech/blob/main/docs/ray-bundles.md).

## Compare two acceptance rules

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

Both Python fits report all three flags true. The first is feasible for the constraints it received, yet the near field exceeds the design limit. The second leaves almost no margin on that field. The CLI solution gives up some far-field sharpness to leave margin on both.

For a complete script see [custom_focus.py](https://github.com/e-yzc/OptoMech/blob/main/examples/custom_focus.py). For several configurations, [folded_imaging.py](https://github.com/e-yzc/OptoMech/blob/main/examples/folded_imaging.py) maps shared variables into named cases. Inspect each constraint's `limiting_case` to find which placement governs the result.

## Keep installed hardware in place

To simulate a small alignment error, keep the bolt hole and base orientation fixed while the optic moves. Check what the placement means mechanically.

```python
from optomech import mechanics

bench = prepare_scene("examples/beam_expander.yaml", installed=True)
for trial in bench.evaluate_many([{}, {"L1.y": 0.001}]):
    stack = mechanics.build(trial.scene)["assemblies"]["L1"]
    print(stack["bolt_hole_mm"], stack["base_deg"], stack["optic_offset_mm"])
```

The base stays at [50, −25] mm and 270°. The optic offset changes from zero to +1 µm along y. A simulated error can exceed the travel available on a real mount. Check `bench.adjustment_limits` and the [installed adjustment guide](https://github.com/e-yzc/OptoMech/blob/main/docs/installed-adjustments.md) before treating a correction as achievable.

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

With the example's ±0.05° tilt range and this seed, 572 of 1,000 builds pass at room temperature and 304 pass cold. Only **81 pass both**. Use the joint count because the same mirror tilt persists through cooling. Multiplying separate pass fractions assumes independent builds.

Keep the scene, seed, software revision and trial index together for replay. These counts describe one sample under illustrative error bounds. A production yield estimate needs measured error distributions and a support model checked against the assembly. See the [thermal model](https://github.com/e-yzc/OptoMech/blob/main/docs/thermal.md) and [tolerancing reference](https://github.com/e-yzc/OptoMech/blob/main/docs/tolerancing.md).
