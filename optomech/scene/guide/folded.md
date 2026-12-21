# One camera position for two configurations

Run `uv run python examples/folded_imaging.py` in the checkout. With an installed package, save
the script below and run `python folded_imaging.py`. MCP can supply the script through
`scene_guide(topic="folded")`. Run the Python search in your own process.

A moving jaw shifts the field origins and the fold mirror rotates by 0.15°. Both configurations
must share a camera position. Each has three fields, five pupil samples per field and three extra
chief rays to measure a 0.25 mm step. The step rays have their own source so they stay out of the
spot statistics. Each group evaluation launches 36 rays.

Use `PreparedDesignGroup` for named cases and `DesignCase` for a case with its own mapping from
shared parameters to absolute placements. An ordinary objective minimizes the worst case by default.
Use `aggregation="mean"` for an arithmetic mean. Each constraint must hold in every case. To compare
two traces directly, wrap a callback in `GroupMeasure`. It receives the whole group and can return
a scalar or a pair `(value, limiting_case_name)`. A callback constraint returns a signed margin.
Negative values violate the bound. Return `None` for an unavailable measurement.

The larger detector lets a ray outside the physical sensor contribute a negative edge margin. The
last trace restores the 6 × 4 mm sensor, checks the pupil and follows every required face. The
obstacles add to the mirror backing. The example checks geometric imaging and leaves mounting,
clearance qualification and diffraction analysis to the designer.

```python
"""Focus a folded relay across nominal and flexed configurations.

Run with uv run python examples/folded_imaging.py.
"""

from math import dist

import numpy as np

from optomech import DesignCase, PreparedDesignGroup, aimed_grid, optimize_design, prepare_scene, score_design

SENSOR = (6.0, 4.0)
SEARCH_SENSOR = (20.0, 20.0)
FIELDS = ("lower", "center", "upper")
ORIGINS = np.array([[-45.0, -1.0, -0.6], [-45.0, 0.0, 0.0], [-45.0, 1.0, 0.6]])
PUPIL = [(0, 0), (-2, -2), (-2, 2), (2, -2), (2, 2)]
PATH = ("fold", "pupil", ("relay", 0), ("relay", 1), ("relay", 2), "camera")


def scene(sensor, *, flexed=False, history=False):
    origins = ORIGINS + ([0.0, 0.15, 0.1] if flexed else [0.0, 0.0, 0.0])
    sources = [
        aimed_grid("image", origins, "pupil", PUPIL, 530, via=("fold",), field_ids=FIELDS),
        aimed_grid("step", origins + [0.0, 0.25, 0.0], "pupil", [(0, 0)], 530,
                   via=("fold",), field_ids=FIELDS),
    ]
    elements = [
        dict(name="fold", type="mirror", position=[25, 0, 0], yaw_deg=135, pitch_deg=0,
             footprint=[18, 16], aperture={"rectangle": [16, 14]}, thickness=2),
        dict(name="pupil", type="monitor", position=[25, 24, 0], axis=[0, 1, 0], size=[5, 5]),
        dict(name="relay", part="AC254-050-A", position=[25, 35, 0], axis=[0, 1, 0]),
        dict(name="camera", type="detector", position=[25, 130, 0], axis=[0, 1, 0], size=sensor),
    ]
    # Station structure remains in both searches and verification. Flex moves one jaw independently.
    obstacles = [
        dict(name="station lip", center=[20, 18, 0], size=[2, 4, 8]),
        dict(name="moving jaw", center=[29.0 if flexed else 30.0, 18, 0], size=[2, 4, 8]),
    ]
    return prepare_scene(dict(sources=sources, elements=elements, obstacles=obstacles),
                         history=history, wave=False)


def configurations(sensor, *, history=False):
    return PreparedDesignGroup({
        "nominal": scene(sensor, history=history),
        "flexed": DesignCase(scene(sensor, flexed=True, history=history),
                             lambda p: {"camera.y": p["camera.y"], "fold.yaw_deg": 135.15}),
    })


def sensor_margin(trial):
    measured = trial.hits("camera")
    if not measured.valid.all():
        return None
    # The search detector records near misses so the signed distance can guide the search.
    edge_clearance = np.array(SENSOR) / 2 - np.abs(measured.local[:, :2])
    return float(edge_clearance.min()) - 0.1


def step_margin(trial):
    image = {spot.field: spot.chief for spot in trial.hits("camera", source="image").grouped()}
    step = {spot.field: spot.chief for spot in trial.hits("camera", source="step").grouped()}
    spacing = []
    for field in FIELDS:
        before, after = image[field], step[field]
        if before is None or after is None:
            return None
        spacing.append(dist(before, after))
    return min(spacing) - 0.15


def main():
    search = configurations(SEARCH_SENSOR)
    objective = {"at": "camera", "measure": "rms_radius_mm", "source": "image", "require_chief": True}
    coverage = {"at": "camera", "measure": "coverage", "min": 1.0}
    constraints = (coverage, sensor_margin, step_margin)
    fit = optimize_design(search, {"camera.y": (110.0, 160.0)}, objective, constraints=constraints,
                          max_rays=80 * search.ray_cost)
    if not fit["valid"] or not fit["feasible"]:
        raise RuntimeError(fit)

    physical = configurations(SENSOR, history=True).verify(fit["params"])
    qualification = score_design(physical, objective, constraints)
    if not qualification["valid"] or not qualification["feasible"]:
        raise RuntimeError(qualification)
    for name in physical.cases:
        trial = physical[name]
        for source in ("image", "step"):
            aimed = trial.audit_aim(source)
            path = trial.check_path(PATH, source=source)
            if not aimed.valid.all() or not path.meets_minimum:
                raise RuntimeError(f"{name}/{source}: aim {aimed.reason}, path {path.reason}")
        air_glass = tuple(float(trial.hits("relay", face=i, source="image").medium[0]) for i in range(3))
        arrivals = trial.hits("camera", source="image")
        chief = arrivals.direction_local[arrivals.chief & (arrivals.field_ids == "center")][0]
        print(f"{name}: {arrivals.valid.sum()} image hits, air/glass indices {air_glass}, "
              f"central incident unit direction {chief.round(5)}")
    print(f"Camera y = {fit['params']['camera.y']:.4f} mm, worst RMS = {qualification['objective']:.5f} mm "
          f"({qualification['objective_limiting_case']}), {fit['rays_traced']} search launches")


if __name__ == "__main__":
    main()
```

Expect a camera y coordinate near 134.3484 mm and a worst geometric RMS radius near 0.00556 mm
in the flexed case. Read `fit["cases"]` for verification results and the `limiting_case` on each
constraint for the smallest margin. Check `valid`, `feasible` and `converged` separately.

The search reserves enough rays for a complete final group and counts actual launches, including
the final verification. Setting `early_exit=True` on the group skips cases after a geometry failure
or rejected collision during search. Verification still attempts all cases. The physical sensor
check here runs separately and uses 36 more launches. Keep all search traces inside the group so
the optimizer can account for them.
