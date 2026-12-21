# Pupil aiming and rigid frames

For a common pupil grid, put the result of
`aimed_grid("beam", origins, "stop", pupil_xy, 530, via=("fold",))` in the scene's `sources` list.
Import `aimed_grid` from `optomech`. Give one world XYZ origin per field and one local XY pair per
pupil point, both in mm. The first pupil sample is the default chief. Wavelengths and weights
broadcast to `(fields, pupils)`. Use `field_ids`, `pupil_ids` and `chief` for custom labels and chiefs.
See `scene_guide(topic="folded")` for a working example.

`PupilAim(target, coordinates, via=(), solver=None)` gives a named target plane, one local XY pair in mm per
launch row, and the ordered names of any intervening surfaces. Use the exact surface names. For a single-face
element the surface name is its element name. The aim takes a copy of the coordinates.

In a Python scene mapping, put the aim beside the source's `RayBundle`. The bundle supplies origins, wavelengths,
weights and identities. The active aim computes directions from those origins on each trace. It follows original
bundle row order even when wavelengths differ. The bundle's directions apply when the source has no aim.

```python
from optomech import scene_from_dict, trace
from optomech.rays import RayBundle
from optomech.scene.aiming import PupilAim, audit_aim

bundle = RayBundle([[0, 0, 0], [1, 0, 0]], [[0, 0, 1], [0, 0, 1]], [530, 550])
scene = scene_from_dict({
    "sources": [{"name": "field", "bundle": bundle, "aim": PupilAim("stop", [[0, 0], [0, 1]])}],
    "elements": [{"name": "stop", "type": "monitor", "position": [0, 0, 20],
                  "axis": [0, 0, 1], "diameter": 5}],
})
audit = audit_aim(scene, trace(scene, record_paths=True), "field")
assert audit.valid.all()
```

Automatic aiming unfolds the path in the mirror planes and checks that each intersection lies forward along
the resulting ray. An impossible geometry raises `SceneError` identifying the first invalid launch row and the
number of affected rows. `resolve_aim(scene, source, origins)` also exposes the computed directions and geometry
validity mask before tracing. It takes world launch origins in mm.

`audit_aim` checks the recorded path from launch to the target. It returns the signed local XY error and checks
its Euclidean norm in mm against `tolerance_mm` (default `1e-7`). A unique crossing on the intended path is
required. Use `audit.hits` for the stable launch IDs, branches, first blockers and clipping details. An aperture
miss, a wrong path and a reported blocker have distinct reasons. The audit follows the monitor's recorded
direction and keeps NaN errors for rows without a unique match.

For a refractive or other custom path, pass a Python callable as `solver`. The callback receives the current
`Scene`, an array of world XYZ origins and an array of world XYZ target points, both in mm and with shape
`(rays, 3)`. Return one nonzero finite world XYZ direction per row. Directions are normalized by the engine.
The same named-path audit applies to the resulting trace. YAML, CLI and MCP use automatic aiming.

## Optical frames and blockers

`Frame.from_surface(surface)` in `optomech.geometry` gives the placed surface's origin and its three local axes
as rows in world coordinates. `Frame.from_axis(origin, axis, roll_deg=...)` uses the optical local-z convention,
with optional roll in degrees from local x toward local y. Convert arrays with trailing size 3 via
`point_to_world`, `point_to_local`, `vector_to_world` and `vector_to_local`. The point methods include translation.

`box_from_frame(name, frame, size)` and `rear_box(name, frame, footprint, thickness, side=-1)` in
`optomech.mechanics` take full lengths in mm. The former takes the frame origin as its centre. The latter keeps one
face at local z = 0 and extends into −z, or into +z for `side=1`. A mirror's reflective face looks toward +z when
it has backing along −z. A detector's backing is on the +z side of its sensor plane. When a −z backing shares a
front boundary with a real optical surface, pass `front_surface=surface.name` to give the optical surface
precedence at that shared face.

Append boxes to `scene.extra_blockers` to add them to generated hardware. `scene.trace_blockers` is the explicit
replacement of the entire tracing blocker list, including additional bodies. Additional bodies take part in the
primitive collision check using their upright envelopes. The ray tracer and optional CAD use the oriented box.
For a placed, movable keep-out expressed in a scene mapping, use `obstacles` with `axes` and vary its `center`.

The legacy mechanical `Shape` stores full dimensions and yaw and pitch in radians. The legacy optical
`Aperture("rectangle", (half_width, half_height))` stores half dimensions. YAML rectangular apertures,
footprints and the frame-based box constructors take full dimensions.

## Trace a convex support and export it to STEP

Use `convex_blocker(name, vertices, faces)` from `optomech` and append the result to
`scene.extra_blockers`. In YAML use the same data under `obstacles`. Each vertex is a world XYZ
point in mm. Each face lists zero-based indices in order around a planar convex polygon. Together
they must enclose a convex solid. Split a concave support into convex pieces.

In this example both rays enter the support's bounding box. Only the first meets the tetrahedron.
Pass the scene to `trace_scene` and expect half the power at the camera. For a solid model use
`export_step` with the CAD extra installed. Tracing and CAD share the faces. The primitive collision
check uses the full bounding box, so confirm close fits with solid models.

```yaml
sources:
  - name: beam
    type: rays
    position: [0, 0, 0]
    axis: [0, 0, 1]
    wavelength_nm: 530
    launch:
      - {offset: [0.5, 0.5, 0], direction: [0, 0, 1]}
      - {offset: [1.5, 1.5, 0], direction: [0, 0, 1]}
elements:
  - {name: camera, type: detector, position: [0, 0, 10], axis: [0, 0, 1], diameter: 8}
obstacles:
  - name: support
    vertices: [[0, 0, 4], [2, 0, 4], [0, 2, 4], [0, 0, 6]]
    faces: [[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
```
