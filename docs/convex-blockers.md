# Convex solid blockers

A convex support can use one set of planar faces for ray tracing, solid collision checks and STEP
export. For example, this wedge extends from X = 5 to 9 mm and across Y = ±2 mm. Its top rises
from Z = 0 to 4 mm.

```yaml
obstacles:
  - name: Wedge
    vertices:
      - [5, -2, 0]
      - [9, -2, 0]
      - [9, -2, 4]
      - [5,  2, 0]
      - [9,  2, 0]
      - [9,  2, 4]
    faces:
      - [0, 1, 2]
      - [3, 5, 4]
      - [0, 3, 4, 1]
      - [1, 4, 5, 2]
      - [2, 5, 3, 0]
```

Supply world XYZ coordinates in mm and list the zero-based vertices of each face in boundary
order. Either winding direction works. The faces must enclose a single convex volume and each
edge must belong to two faces.

In Python, append the support to an existing scene to keep its generated hardware and obstacles.

```python
from optomech import convex_blocker, load_scene, trace

scene = load_scene("bench.yaml")
vertices = [(5, -2, 0), (9, -2, 0), (9, -2, 4),
            (5, 2, 0), (9, 2, 0), (9, 2, 4)]
faces = [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1),
         (1, 4, 5, 2), (2, 5, 3, 0)]
scene.extra_blockers.append(convex_blocker("Wedge", vertices, faces))
result = trace(scene)
```

Rays stop when they enter the solid. A ray starting inside stops immediately within the trace
tolerance. Primitive collision checks and automatic base placement use the world-axis bounding
box, which can flag clear space above the slope. Install the CAD extra to check the planar
solid and include it in a STEP export.

```sh
uv sync --extra cad
uv run optomech step bench.yaml -o assembly.step
```

Use the YAML form for the CLI. For a scene assembled in Python, pass the same scene to
`optomech.mechanics.cad.export_step(scene, "assembly.step")`.
