# Adjusting installed optics

Use the element's `position` and `axis` (or `yaw_deg` and `pitch_deg`) to place the assembly.
To align an optic while keeping the base and post holder fixed, set the appropriate
`adjust_*` fields on the element alongside `mount`. Each reading is measured from
the installed pose. Setting a knob to 1° twice leaves it at 1°. Set it to zero to reset it.

## Align a folding mirror

This example varies a KM100 yaw adjustment to center a ray on a detector 100 mm
from the mirror. The detector center is 1 mm to the left of the nominal ray in world X.
The detector is an ideal measurement plane with no support hardware.

```yaml
table: {part: MB4560/M, corner: [-112.5, -137.5]}
sources:
  - name: src
    type: collimated
    position: [0, 0, 75]
    axis: [1, 0, 0]
    diameter: 0.02
    wavelength_nm: 633
    rays: 1
elements:
  - name: M
    part: BB1-E02
    position: [100, 0, 75]
    yaw_deg: 135
    adjust_yaw_deg: 0
    mount: {optic_mount: KM100, post: TR30/M, post_holder: PH30/M, base: BA1S/M}
  - name: cam
    type: detector
    position: [99, 100, 75]
    axis: [0, 1, 0]
    diameter: 50
optimize:
  variables:
    - {of: M, vary: adjust_yaw_deg, min: -1, max: 1}
  targets:
    - {at: cam, measure: centroid_mm, target: [0, 0]}
```

Save as `mirror.yaml` and run `uv run optomech optimize mirror.yaml -o solved.yaml`.
The reflected ray turns by twice the yaw change, so the expected knob setting is
½ arctan(1/100) ≈ 0.28647°. Run `uv run optomech trace solved.yaml` to check the
centroid and inspect the mechanical diagnostics.

Declare each adjustment you want to optimize explicitly, even when its initial
value is zero. Keep the search bounds within the travel available on that mount.
Varying `yaw_deg` or a world coordinate changes the installation itself.

## Controls and limits

| Element field | Positive motion | Available travel |
|---|---|---|
| `adjust_height_mm` | Raise the post in the holder | Depends on the installed height, post, holder, base and carrier |
| `adjust_post_deg` | Swivel around the post from +X toward +Y | −180° to +180° |
| `adjust_x_mm` | Transverse slide, toward +Y for an optic facing +X | Catalog XY travel |
| `adjust_y_mm` | Vertical slide toward +Z, independent of post height | Catalog XY travel |
| `adjust_axial_mm` | Slide forward along the mount's horizontal axis | Catalog axial travel |
| `adjust_yaw_deg` | Turn the front plate toward increasing yaw | Catalog angular range |
| `adjust_pitch_deg` | Tilt the optical axis upward | Installed pitch plus adjustment must fit the catalog angular range |
| `adjust_roll_deg` | Increase the optic's orientation angle within a rotation mount | −180° to +180° |

The post turns first. An optic offset from the post sweeps an arc. Slide axes
follow this rotation. For example, on a GXYZ-25 facing +Y, `adjust_x_mm: 0.25`
shifts the optic 0.25 mm toward −X. A simultaneous `adjust_y_mm: -0.3` lowers
the carriage by 0.3 mm without changing post extension.

The kinematic model places the tip and tilt pivot at the optical center.
Angles specify the front plate orientation directly. The model does not resolve
screw turns, linkage offsets or backlash. Roll acts on the fast axis of a waveplate,
the transmission axis of a polarizer or an optic's modeled in-plane orientation.
The rotation housing stays fixed. Full-turn intervals represent one revolution
and do not imply a physical end stop.

Only supported post assemblies expose adjustments. Unmounted elements,
placeholder mounts, clamps and platforms do not. A field unavailable on the
selected mount is an error, even at zero. Check clearances and vendor dimensions
before building. A setting inside the travel limits can still cause a collision.
