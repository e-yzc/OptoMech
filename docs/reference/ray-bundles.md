# Structured rays and path queries in Python

For a rectangular field and pupil grid, [RayBundle.from_grid](repeated-design.md#a-field-and-pupil-grid)
assigns both sets of IDs and a chief ray per field. For an irregular set of launches use the rows below.

Supply a `RayBundle` in a Python scene mapping. Origins and directions are rows of world XYZ vectors
with shape `(n, 3)`. Origins are in mm and the constructor normalizes each nonzero direction.
Wavelengths are in nm. Wavelength and positive relative weight accept a scalar or an array of shape
`(n,)`. The source's `power` scales the total launch power across all wavelengths.

```python
from optomech import RayBundle, check_path, hits, scene_from_dict, trace

rays = RayBundle(
    origins=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
    directions=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
    wavelength_nm=[550, 550, 633],
    ray_ids=["chief", "edge", "red chief"],
    field_ids=["green", "green", "red"],
    pupil_ids=[(0, 0), (1, 0), (0, 0)],
    chief=[True, False, True],
)
scene = scene_from_dict({
    "sources": [{"name": "input", "bundle": rays}],
    "elements": [
        {"name": "stop", "type": "monitor", "position": [0, 0, 10],
         "axis": [0, 0, 1], "size": [1, 1]},
        {"name": "camera", "type": "detector", "position": [0, 0, 20],
         "axis": [0, 0, 1], "size": [4, 4]},
    ],
})
result = trace(scene, record_paths=True)
measured = hits(scene, result, "camera", path=("stop", "camera"))
print(list(zip(measured.ray_ids, measured.valid, measured.reason, measured.first_clipped)))
print(check_path(scene, result, ["stop", "camera"], minimum_coverage=0.95).coverage)
```

The constructor copies its inputs and exposes read-only arrays. Ray IDs are unique within a bundle.
Field and pupil IDs are hashable values and can be sparse or repeated. Supply one chief per field or
let the first row of each field designate its chief. Mixed-wavelength bundles compile to a trace source
per wavelength. The internal names are the input name and that name with `@2`, `@3` and so on.
A query using the input name returns the original bundle order across wavelengths. `launch_ids` are
the trace's integer identifiers and `ray_ids` are the application's IDs. Each measured row retains
its source name, bundle row, field, pupil, chief flag, launch power and wavelength.

`hits(scene, result, element, face=..., occurrence=..., source=..., path=...)` takes the scene used
for that trace. A `face` can be a zero-based index, a full name such as `lens.s2`, or a suffix such
as `s2`. Occurrence counts crossings of the selected element or face along each branch from zero.
`occurrence=None` keeps all crossings. The aligned coordinates are XYZ in mm, in world coordinates
and in the hit surface's local frame. `direction_world` and `direction_local` are XYZ unit vectors
pointing along the incoming ray. Power and refractive index are also incident values. Missing or
ambiguous aligned rows have NaN coordinates and directions, and the separate `events` table keeps
each hit and its directions. A path key or a named path can select a branch. For an element with
multiple optical faces, specify one face before comparing local coordinates or directions.

`check_path` tests named encounters as an exact prefix of an actual branch. Use `strict=False` to
permit intervening encounters. An element name with multiple faces accepts a contiguous run on
that element. List individual faces when their exact order matters. Coverage counts each launch once
if any branch satisfies the path. Branch diagnostics identify missing paths, first observed aperture
clipping and physical stops. A ray can bypass an aperture, proceed to the detector and miss a required
path. Actual stops carry the blocker name. Multiple distinct losses use `multiple_losses` and their
individual records appear in `losses`. Supply `include_ghosts=True` to query recorded Fresnel ghosts
alongside primary rays. The event table indicates the ghost order.

Use `record_paths=True` with full segments for exact ancestry, path validation and unambiguous
occurrence counts across branches. A compact trace with `record_segments=False` supports named
detector and monitor queries with detector path keys. It preserves launch metadata, local and world
positions and incident directions, power, wavelength, and the stored path key for each event.
Compact queries mark missing-hit causes as `unrecorded` and use NaN for the incoming index and
`-1` for a missing segment ID. Segment IDs identify records within a trace invocation.

`measured.grouped(weighting="uniform")` returns centroid, RMS radius, chief position, valid and expected
counts, coverage and throughput for each field. `weighting="power"` uses incident power for the spot
statistics. Inspect coverage and the chief position along with RMS when some launches miss the requested
hit. A field with no valid hit has no RMS or centroid.

## Qualify a folded path

The [folded imaging example](../../examples/folded_imaging.py) aims displaced origins at a pupil through a
rectangular mirror. It uses distinct sources for the imaging pupil grid and the step chiefs, and
verifies a shared focus using the physical sensor and full path capture in each configuration.
On a full evaluation from that example, subtract the absolute camera-local hit coordinates from the
sensor half-width and half-height. The smallest distance to an edge gives signed clearance in mm.

```python
import numpy as np

from examples.folded_imaging import PATH, SENSOR, configurations

trial = configurations(SENSOR, history=True).verify({"camera.y": 134.35})["flexed"]
arrivals = trial.hits("camera", source="image", path=PATH)
if arrivals.valid.all():
    camera_clearance = (np.asarray(SENSOR) / 2 - np.abs(arrivals.local[:, :2])).min()
    incoming_indices = np.column_stack([
        trial.hits("relay", face=i, source="image", path=PATH[:i + 3]).medium
        for i in range(3)
    ])
    print(camera_clearance, incoming_indices[0])

for length in range(1, len(PATH) + 1):
    prefix = trial.check_path(PATH[:length], source="image")
    if not prefix.meets_minimum:
        missing = ~prefix.valid
        print(PATH[length - 1], prefix.ray_ids[missing], prefix.reason[missing],
              prefix.first_blocker[missing], prefix.first_clipped[missing])
        break
```

Use the larger search plane in the example to retain coordinates of rays that fall outside the physical
sensor. The prefix checks find the first required encounter missed by any launch. Inspect `prefix.losses`
for individual branch records when a launch has multiple loss causes.
