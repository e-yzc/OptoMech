## Notes

People annotate a scene in the viewer (`optomech view scene.yaml`, the Note tool) and the notes are kept in a
sidecar file beside it, `scene.notes.yaml` (for a recorded session's folder, `DIR/session.notes.yaml`). The scene file itself is
never written. Read the sidecar as a list of things a person wants looked at; each note says where it points:

```yaml
scene: beam_expander.yaml
next_id: 4
notes:
  - id: n1
    text: L2 looks 2 mm too far; the spot on cam_reflected is not collimated
    anchor: {element: L2, offset_mm: [0.0, 17.0, 0.0]}   # in L2's frame: local x, y and its axis (z)
    point_mm: [198.4, 0.0, 92.0]                          # where it was drawn, in the table frame
    resolved: false
    created: '2026-12-08T11:30:03Z'
    updated: '2026-12-08T11:30:03Z'
  - id: n2
    text: is this ray clipped by the BS holder?
    anchor:                                               # traced ray 17, its segment 4, halfway along
      ray: {id: 17, bounce: 4, t: 0.5, launch: {source: HeNe, point_mm: [0.0, 0.31, 75.0], dir: [1.0, 0.0, 0.0],
                                                wavelength_nm: 633.0}}   # where ray 17 started
  - id: n3
    text: keep this corner free for the camera cable
    anchor: {point_mm: [380.0, -60.0, 0.0]}              # a fixed point (mm, table top z = 0)
    step: 3                                              # recorded sessions only: the step it was written on
```

- `anchor` is one of `element` (an element or source name, with `offset_mm` in its own frame:
  `world = position + offset_mm @ frame`, frame rows its local x, y and axis), `ray` (`id` as in the trace, the
  segment `bounce`, `t` from 0 to 1 along it, and the viewer adds `launch`, where the ray started), or `point_mm`.
  Keep the full precision of the launch position and direction in the file. Even closely spaced rays can pass on
  opposite sides of an aperture. Ray ids move when a source's ray count changes. A ray note then follows the ray
  of its source and wavelength launched nearest to its `launch`. The viewer shows it as `ray_now`, with
  `ray_off_mm`. A note without `launch` goes by its id.
  **Recheck ray notes after changing the optical path.** Adding, removing or moving an optic or monitor can
  change what a bounce number means. Before a split, the same launch and bounce can now point to a different
  surface. Compare the pin with its saved location and pin a fresh note if the intended segment has changed.
  After a split, several segments can share an id and bounce. The viewer also stores `anchor.ray.branch`, a key for
  the directed line between the two endpoints. Coincident polarization copies share the same line. If that line
  moves or disappears, or an older note lacks the key after a split, the viewer marks the note as orphaned and
  shows it at the saved `point_mm` when available. Pick the new segment to pin a fresh note.
  An element note follows its element when the scene moves it; if the element is gone, the note stays at `point_mm`.
- `id` is unique in the file. Leave `next_id` in place so the viewer can avoid reusing a deleted note's number.
  The viewer adds this counter to older notes files when saving. `resolved: true` marks a note as dealt with.
- `step` (recorded sessions): 0 is the bench as handed over, k the bench after the k-th call.

The schematic compresses the gaps between components. Notes and measurements in this view snap to element and
source centres in physical 3D coordinates. Use 3D, Top, Side or Iso to pick a surface, ray or table point.
Switching views keeps the same measurements. Changing the bench or replay step clears them, including unfinished
measurements. If the scene changes while you type a note, pick its location again to keep your draft text.

The viewer checks the stored `scene` and the notes format before saving. If `bench.yml` and `bench.yaml` share a
directory, they both look for `bench.notes.yaml`. Give the scenes different stems to keep notes for both.
When editing through the HTTP API, send the note's `id` and `revision` from `GET /api/notes` inside `note` on every
update or delete. A 409 response means the note or bench changed. Reload and review the current version before retrying.
For a new ray note, copy `branch` from the chosen `GET /api/ray` segment or the corresponding `seg_branch` entry
of `GET /api/scene`. It is null before a split.

Multiple local viewers share an empty lock file beside the notes (for example, `.bench.notes.yaml.lock`). Leave it in
place while any viewer is running. The operating system releases the lock when the writer exits. The lock file
contains no notes and can stay out of version control.

Session notes use `scene: session:<session_id>`, so moving or renaming the whole folder keeps the notes attached.
Recordings made before `session_id` use a fingerprint of the original session metadata. Older notes files may
contain a folder path instead. The viewer upgrades the label on the next save if the path identifies this folder,
or if the old path is missing and the folder name and step notes match. For an ambiguous move, check that the
notes belong to this recording before setting `scene` to the expected value shown by the viewer.
