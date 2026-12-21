# Repeated optical design in Python

[Compare two focus criteria](../optomech/scene/guide/design.md) on the same scene with
`uv run optomech optimize examples/worst_field.yaml` and `uv run python examples/custom_focus.py`.

Use `prepare_scene` with a scene mapping or file path. Each call starts from the same validated scene.
Values are absolute coordinates in mm, angles in degrees and wavelengths in nm. The scene below contains
two converging ray fans, each with a different best focus.

```python
from optomech import optimize_design, prepare_scene

design = prepare_scene("examples/worst_field.yaml")
for trial in design.evaluate_many([{"camera.z": 9}, {"camera.z": 11}]):
    print(trial.params, trial.hits("camera").grouped("uniform"))

def worst_spot(trial):
    spots = trial.hits("camera").grouped("uniform")
    if any(s.coverage < 1 for s in spots):
        return None
    return max(s.rms_radius_mm for s in spots)

fit = optimize_design(design, {"camera.z": (7, 13)}, worst_spot)
print(fit["params"], fit["objective"], fit["feasible"])
```

Use `design.evaluate(params)` in an external search. `trial.scene` and `trial.result` are the actual
placed scene and native trace. An `optimize` block in the input is validated but does not run on evaluation.
Supply constraints to `optimize_design` explicitly, or run the scene solver to use the block as written.

For detector-only sweeps, set `history=False` at preparation to avoid segment storage. Full history is
the default for named path queries. Batch size controls peak memory. Treat returned scene objects as
read-only because unchanged components can be shared. Parameters support x, y, z of sources, elements
and obstacle centers, explicit yaw_deg and pitch_deg, polarization angles and explicit source wavelength_nm.
Use a new preparation for structural changes, fixed bundle data, apertures or materials. A change to
an element pose reuses the built scene where possible. Changes to source or obstacle inputs rebuild the
scene and run validation. Each trace recomputes any requested pupil aiming.

## A field and pupil grid

`RayBundle.from_grid(origins, directions, wavelength_nm)` accepts directions with shape
`(fields, pupils, 3)`. Origins use the same shape or `(fields, 1, 3)` for one object point per field.
Wavelengths and weights broadcast to `(fields, pupils)`. Label the axes with `field_ids` and `pupil_ids`.
The first pupil sample is chief unless you supply a boolean `chief` mask. Queries restore field-major order
even when the engine partitions the launches by wavelength.

Use `trial.audit_aim("beam")` to check a declared pupil and `trial.check_path(["fold", "stop", "camera"])`
to check a complete route. A camera hit alone cannot prove a monitor crossing. For a multi-face element,
list each required face explicitly, e.g. `("lens", 0), ("lens", 1), ("lens", 2)`.

See [structured rays and path queries](ray-bundles.md), [scalar objective callbacks and constraints](design-optimization.md),
[pupil aiming and mechanical frames](../optomech/scene/guide/aiming.md) and
[scene optimization](../optomech/scene/guide/optimize.md).
