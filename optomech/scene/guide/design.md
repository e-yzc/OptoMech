# Where should the camera sit for two fields?

Two points form images 4 mm apart on one camera. The left fan comes to focus at z = 8 mm and the
right fan at 12 mm. Each fan has a chief ray and two marginal rays. We want both geometric RMS
radii at or below 0.23 mm. A single radius about the centroid of all six rays would mostly measure the
separation of the images.

These are prescribed rays at 530 nm. The example isolates the choice of detector plane. It omits
diffraction, a physical lens and mounting hardware.

## Minimize the larger spot with the native solver

Run these commands from the repository root. With an installed package, save the YAML below as
`worst_field.yaml` and run `optomech optimize worst_field.yaml -o solved.yaml`.

```sh
uv run optomech optimize examples/worst_field.yaml -o solved.yaml
uv run optomech trace solved.yaml
```

With MCP, pass the YAML block to `optimize_scene` as `scene_yaml`. Pass the returned `scene_yaml` to
`trace_scene` to check the solved geometry. Use the optimizer's `objective` for the largest spot.
The trace's detector-wide radius includes the distance between images.

```yaml
# Two converging fans. Each has its own centroid and best focus.
name: Worst-field focus
sources:
  - name: near
    type: rays
    position: [-2, 0, 0]
    axis: [0, 0, 1]
    wavelength_nm: 530
    launch:
      - {direction: [0, 0, 1]}
      - {offset: [-0.8, 0, 0], direction: [0.1, 0, 1]}
      - {offset: [0.8, 0, 0], direction: [-0.1, 0, 1]}
  - name: far
    type: rays
    position: [2, 0, 0]
    axis: [0, 0, 1]
    wavelength_nm: 530
    launch:
      - {direction: [0, 0, 1]}
      - {offset: [-2.4, 0, 0], direction: [0.2, 0, 1]}
      - {offset: [2.4, 0, 0], direction: [-0.2, 0, 1]}
elements:
  - {name: camera, type: detector, position: [0, 0, 10], axis: [0, 0, 1], size: [10, 10]}
optimize:
  variables:
    - {of: camera, vary: z, min: 7, max: 13}
  objective: {at: camera, measure: rms_radius_mm, group_by: source, aggregation: max, weighting: uniform}
  constraints:
    - {at: camera, measure: rms_radius_mm, group_by: source, weighting: uniform, max: 0.23}
```

At height z between the two foci, the marginal rays land 0.1(z − 8) mm and 0.2(12 − z) mm from
their respective chiefs. Including the central ray multiplies both distances by √(2/3) to give the
RMS radii. Equating them gives z = 10.6667 mm. The solver moves the camera by +0.6667 mm from
its initial 10 mm and reports an `objective` of 0.21773 mm. The upper bound has 0.01227 mm to spare.

The solved trace reports **2.011817 mm** under `detectors.camera.rms_radius_mm`. Each fan is centred
2 mm from the combined centroid. Adding that offset in quadrature gives √(2² + 0.21773²) mm,
which accounts for the larger reading.

Check `valid` for a usable measurement, `feasible` for the required limits and `converged` for the
search itself. If a limit fails, read its `margin` and `limiting_field`. A negative margin is a violation.
For ordinary alignment to specified readings use `targets` in place of `objective` and `constraints`.
See `scene_guide(topic="optimize")` for the supported measurements.

## Minimize the pooled blur with a Python callback

Suppose the camera software cares about the mean squared distance of a ray from its own image centre.
The steeper fan now has more influence on focus. Run `uv run python examples/custom_focus.py`.
With an installed package, save this script beside `worst_field.yaml` and run `python custom_focus.py`.
MCP and YAML accept declarative measurements only. Run Python callbacks in your own process.

```python
"""Choose a common detector plane for two fields, with an optional blur limit."""
from math import sqrt
from pathlib import Path

from optomech import optimize_design, prepare_scene


def pooled_rms(trial):
    spots = trial.hits("camera").grouped("uniform", group_by="source")
    if not spots or any(s.coverage < 1 or s.rms_radius_mm is None for s in spots):
        return None
    # Subtract each field's own centroid before combining the squared radii.
    total = sum(s.valid_count for s in spots)
    return sqrt(sum(s.valid_count * s.rms_radius_mm**2 for s in spots) / total)


def main():
    design = prepare_scene(Path(__file__).with_name("worst_field.yaml"), history=False)
    limit = dict(at="camera", measure="rms_radius_mm", group_by="source", weighting="uniform", max=0.23)
    for label, constraints in [("Free", []), ("Limited", [limit])]:
        fit = optimize_design(design, {"camera.z": (7, 13)}, pooled_rms,
                              constraints=constraints, tolerance=1e-7)
        if not (fit["converged"] and fit["valid"] and fit["feasible"]):
            raise RuntimeError(fit)
        trial = design.evaluate(fit["params"])
        spots = trial.hits("camera").grouped("uniform", group_by="source")
        worst = max(s.rms_radius_mm for s in spots)
        print(f"{label}  z = {fit['params']['camera.z']:.4f} mm  "
              f"pooled = {fit['objective']:.5f} mm  worst = {worst:.5f} mm")


if __name__ == "__main__":
    main()
```

| Simulated choice | Camera z (mm) | Pooled RMS (mm) | Larger RMS (mm) |
|---|---:|---:|---:|
| Smallest worst field | 10.6667 | 0.21773 | 0.21773 |
| Smallest pooled blur | 11.2000 | 0.20656 | 0.26128 |
| Smallest pooled blur with the limit | 10.8169 | 0.21240 | 0.23000 |

At 11.2 mm the near field exceeds the limit by 0.03128 mm. The last solve stops where that field
just meets the limit. `prepare_scene` validates the scene's `optimize` block. The Python search uses
the bounds and constraints you pass to `optimize_design`, so the free run really has no blur limit.

## Follow a missing pupil sample

A transparent monitor records a crossing only inside its aperture. A ray outside it can still reach the
camera. Here the second ray passes 1 mm from the centre of a monitor with a 0.5 mm radius.

```python
from optomech import RayBundle, prepare_scene

beam = RayBundle([[0, 0, 0], [1, 0, 0]], [[0, 0, 1]] * 2, 530, pupil_ids=["centre", "edge"])
design = prepare_scene({
    "sources": [{"name": "beam", "bundle": beam}],
    "elements": [
        dict(name="stop", type="monitor", position=[0, 0, 5], axis=[0, 0, 1], diameter=1),
        dict(name="camera", type="detector", position=[0, 0, 10], axis=[0, 0, 1], diameter=4),
    ],
})
trial = design.evaluate()
path = trial.check_path(["stop", "camera"])
print(trial.hits("camera").valid.tolist(), path.coverage)
print(path.pupil_ids[~path.valid].tolist())
```

Both detector rows are valid. Path coverage is 0.5 and the missing pupil ID is `edge`.
For that row, `path.reason` is `clipped` and `path.first_clipped` names `stop`.
`path.first_blocker` is `None` because the ray continued to the camera.
For a lens, list the required faces in order, e.g. `("lens", 0), ("lens", 1)`.
In a callback return `None` when a required path is incomplete. A smaller spot after losing
marginal rays can otherwise look like an improvement.

## Choose the inputs and trace detail

For one design across many configurations, request `scene_guide(topic="folded")` or see
[folded imaging](folded.md). It shows how to share placements, check every configuration and
reserve enough rays for verification. For incident unit vectors use `hits.direction_world` or
`hits.direction_local`. Filter with `hits.valid` before projecting rays to a new plane.

- For a fixed emission direction use `launch[].direction`. To sample the same pupil while mirrors move,
  use `aim.target`, `aim.via` and local `target_xy` in mm. Check `trial.audit_aim("beam").valid` on
  an aimed source. Automatic aiming supports direct paths and plane mirrors. See
  `scene_guide(topic="aiming")` for the Python solver hook, optical frames and oriented blockers.
- For a field grid use `RayBundle.from_grid` with world directions shaped `(fields, pupils, 3)`.
  Supply `field_ids`, `pupil_ids` and optionally a boolean `chief` mask. The first pupil sample in
  each field is the default chief. Use `trial.hits("camera").grouped("uniform")` to measure each
  field separately. A missing or ambiguous hit has `valid=False`. Inspect `events` for split paths.
- For an external optimizer call `design.evaluate({"camera.z": 10.5})` or batch trials with
  `design.evaluate_many([{"camera.z": 10}, {"camera.z": 11}])`. Positions are absolute in mm.
  `score_design(trial, objective, constraints)` scores an existing evaluation. Prepare a new scene
  when changing the optical prescription, apertures or bundle.
- Keep the default history for ordered paths, pupil audits and blocker names. With the raw Python
  API use `trace(scene, record_paths=True)`. For detector and monitor measurements alone,
  `prepare_scene(..., history=False)` saves memory and omits loss histories.
