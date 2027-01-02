# Launch and acceptance at a PC or APC fibre end

Use [`fiber_end`](../../optomech/parts/fiber.py) for a single exposed, uncoated fibre facet.
Position the core centre at the end face in mm. Point the mechanical axis **out of the
fibre**, including for a receiver. The returned `launch_axis` gives the beam direction in
the external medium. Its reverse, `acceptance_axis`, is the direction light must travel
to enter the fibre on axis. The mechanical axis locates the ferrule and mount.

## A pair of exposed ends

This example traces 850 nm light between two 780HP modes with a 10 µm air gap measured
along the refracted beam. The index 1.45 and the 8° polish angle are example inputs.
Choose the effective index, facet angle and clock from the actual assembly. The fibre
record supplies the operating band and mode field diameter (MFD).

```python
from optomech import scene_from_dict, summarize, trace
from optomech.parts.fiber import fiber_end

options = dict(polish="APC", angle_deg=8, clock_deg=0, fiber_index=1.45)
left = fiber_end("780HP", 850, [1, 0, 0], **options)
right = fiber_end("780HP", 850, [-1, 0, 0], **options)
face = [0.01 * x for x in left.launch_axis]
scene = scene_from_dict({
    "sources": [left.gaussian_source("launch", [0, 0, 0], rays=1000, guided_power=1.0)],
    "elements": [right.detector("receive", face)],
})
result = summarize(scene, trace(scene))["detectors"]["receive"]
guided_power = result["wave"]["coupled_power"] * right.transmission
print(left.launch_axis, result["wave"]["coupling"], guided_power)
```

For PC, use `polish="PC"` and `angle_deg=0`. A connected physical-contact joint
requires its own interface model. Applying two air interfaces at a mated joint would
overestimate the Fresnel loss.

## Clock, angle and refraction

The local frame follows the [scene convention](../../optomech/scene/SCENE.md). Positive
clock turns the outward face normal from local x toward local y around the mechanical
axis. With the fibre pointing along world +X, zero clock tilts the normal toward +Y.
A 90° clock tilts it toward +Z. Use the actual offset between the keyway and polish
direction when relating the clock to a mount.

Let α be the angle between the fibre axis and face normal. The refracted angle β from
the normal satisfies `n_f sin α = n_ext sin β`. The signed deflection β − α is positive
when the beam bends away from the direction of the normal tilt. In the example the
beam deflects 3.6423° toward −Y. The reciprocal receiver faces the opposite direction.
At or above the critical angle the axial ray carries no outward power and the helper
raises an error. The analytical calculation accepts a specified `external_index`.
Both scene helpers require air (`external_index=1`) for Gaussian propagation.

## Mode and power

The model uses the catalog fibre's fitted single-mode Gaussian at the given wavelength.
The bare facet projects its 1/e² intensity diameter D to D cos β / cos α in the plane
of incidence, with D unchanged in the perpendicular direction. The scene uses an
equal-area circular Gaussian with the geometric mean of those diameters. Regenerate
the source and detector at each wavelength. Large angular spreads, strong ellipticity
and operation close to the critical angle require a field model across the facet.

`guided_power` specifies the incident power inside the launching fibre. The helper
applies the unpolarized Fresnel power transmission once on exit. The receiver's
`wave.coupling` gives the mode overlap in air. Multiply `wave.coupled_power` by the
receiver's `transmission` once for guided power. The detector diameter defaults to
eight projected circular mode diameters as an integration window. Increase
`diameter_mm` and ray count to check convergence for a displaced or broad beam.

The model omits facet curvature, coating, multiple reflections, stress, connector
losses and polarization-dependent coupling. The two scene dictionaries represent
optical endpoints only. Check mechanical seating and clearances independently.

## Mounted launch and reception in YAML

Trace the [780 nm relay](../../examples/fiber_ports.yaml) with
`uv run optomech trace examples/fiber_ports.yaml --vendor-bodies` when its STEP
files are cached. Use `--cad` for simplified solids. The relay uses the paraxial
plano-side back focal distance of AL2550-B at 780 nm. The vertex midpoint is
`R/(n-1) - t/n + t/2` from each facet. Use the [reverse relay](../../examples/fiber_ports_reverse.yaml)
for APC launch and PC reception through the same optics.

At 2,000, 8,000 and 32,000 rays, forward guided power for one unit launched
was 0.910705, 0.910712 and 0.910714. Reverse guided power was 0.910719,
0.910715 and 0.910715. These are model predictions at the example index.
Both assemblies passed the cached vendor-body collision check with 20 vendor
hardware bodies. The separate [key checks](../catalog/fc-cable-step.md) still apply.

Both ends use the same fields. Either connector can launch or receive.

| Field | Meaning |
| --- | --- |
| `part`, `fiber` | SM1FC with FC/PC or SM1FCA2 with FC/APC, plus the catalog mode such as 780HP |
| `position` | Centre of the adapter stop in world mm |
| `axis` | Nominal direction of light through the plate, outward for a source and inward for a receiver |
| `fiber_end.fiber_index` | Required effective index in the fibre. The example assumes 1.45 in both directions. |
| `fiber_end.angle_deg` | PC defaults to 0°. Supply 8° for P3. |
| `fiber_end.clock_deg` | Optical polish azimuth about the outward ferrule axis. The default −90° matches the keyed P3 model on a horizontal plate. |
| `fiber_end.tip_offset_mm` | Absolute distance from the stop along the outward ferrule axis. Overrides first contact. |
| `mount` | Carrier and support stack. Both ports inherit `mount_defaults` when `mount` is present. |
| `cable` | Optional patch cord and local jacket geometry. The BOM counts one cord per installed end in place of loose fibre. |

A source requires `type: gaussian`, wavelength and `fiber_end`. The fibre supplies
the projected waist. Input `power` is guided power before the unpolarized facet
loss. The receiver reports air-side overlap in `wave.coupling`, air-side mode
power in `wave.coupled_power` and transmitted power in `wave.guided_power`.
Use the latter directly. The `fiber_ports` report gives each stop, tip, inward
plate axis, outward ferrule axis, normal, outward beam and facet transmission.
Reverse the reported beam for reception. The index is constant across source
lines. MFD follows wavelength. A [receiver without fiber_end](../../examples/fiber_mount.yaml)
keeps nominal plate alignment and omits facet loss.

### Seating and routing

The [adapter](../catalog/fc-adapter-step.md) carries the plate at its thread shoulder.
Remove the carrier retaining ring. [Plug measurements](../catalog/fc-cable-step.md) put
the P1 core at the stop and P3 0.078416 mm outward at first contact. Without
a cable the tip defaults to the stop. A clock override rotates the optical
normal only. The CAD key stays seated. Tip overrides move the plug and can
invalidate the nominal mating check. Check preload, key clearance and actual
clock on the bench. Mated contacts are excluded from general collision checks.

Choose one exposed jacket section starting at the boot exit.

* `cable: {part: P3-780A-FC-1, length_mm: 100}` follows the ferrule axis into the cable.
* `cable: {part: P1-780A-FC-1, route_mm: [[-100, 0, 75], [-100, 80, 75]], bend_radius_mm: 30}`
  gives world waypoints for the example source. Place the first point beyond
  the boot on its axis. Tangent arcs round corners. The 30 mm default is a
  design assumption. Confirm the installed bend limit. The route must fit
  within nominal stock after reserving both plugs.

STEP uses the installed plug and swept 3 mm jacket. The remaining slack and
far connector stay outside the scene. Tracing uses conservative segment
bounds for blocking. Check self-crossings separately. The optical model omits
propagation loss along the cable, bend loss and polarization changes in the fibre.
