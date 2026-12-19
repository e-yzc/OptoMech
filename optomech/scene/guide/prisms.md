## Prisms

A prism (`type: prism`, or a catalog part of kind `prism`: equilateral, wedge, dove and anamorphic prisms) is a
convex outline drawn as seen from above and stood up: its `profile` corners `[a, b]` lie a mm along the axis and b mm
to its left (the element's local x, in the table plane), and it reaches `height / 2` above and below the position.
With `yaw_deg: 0` and no `roll_deg`, a corner [a, b] stands at x = a, y = b about the position. `roll_deg` turns it
about its axis (90: the outline stands upright, `roll_deg: 180` mirrors it left for right; a dove prism turned by r
turns the image it passes by 2r).

```yaml
- name: P
  type: prism
  position: [100, 0, 75]
  yaw_deg: -19.323                # turned to minimum deviation at 587.6 nm (N-BK7, 60 deg apex)
  profile: [[-12.5, -7.217], [12.5, -7.217], [0, 14.434]]   # an equilateral prism, base along the axis
  height: 25
  material: N-BK7
  ground_faces: [1]               # the base
```

Each side of the outline is a flat face of the glass (`P.s1`, `P.s2`, ... in the report), and the ends are faces
too (`P.top`, `P.bottom`). A polished side refracts as a lens face does (Fresnel reflection, ghosts, total internal
reflection, an `ar_reflectance` coating in its band), from outside and from inside the glass; a ground side and both
ends absorb what reaches them, from either side (the light is scattered out of the beam). So a beam that enters
always leaves through a face. Its body, for collisions and the drawing, is the glass itself. A prism stands on a
prism table, a platform mount (`GPT-25`): its lowest corner rests on the platform, which sits under the middle of its
outline.
