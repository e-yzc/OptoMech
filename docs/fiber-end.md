# Launch and acceptance at a PC or APC fibre end

Use [`fiber_end`](../optomech/parts/fiber.py) for a single exposed, uncoated fibre facet.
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

The local frame follows the [scene convention](../optomech/scene/SCENE.md). Positive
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

## Using a mounted receiver

Run `uv run optomech trace examples/fiber_mount.yaml` to trace a nominal FC/PC receiver.
The [example](../examples/fiber_mount.yaml) uses `part: SM1FC`, `fiber: 780HP` and the
LMR1/M carrier. Substitute `SM1FCA2` for a narrow-key FC/APC receiver. The parts list
includes the adapter, fibre and stack. The cable and connector plug remain unmodelled.
See the [adapter drawing and STEP checks](fc-adapter-step.md) for seat positions.

The YAML receiver uses the plate axis as its nominal acceptance axis and the fitted
catalog MFD. Its result excludes facet loss and any residual beam angle after
compensation. Use the following calculation for a particular APC termination.
The example index, clock and polish angle must be checked for the installed plug.

```python
from optomech.parts.fiber import mounted_fiber_end

end = mounted_fiber_end("780HP", "SM1FCA2", 850, [1, 0, 0],
                        fiber_index=1.45, angle_deg=8, clock_deg=-90)
print(end.axis, end.acceptance_axis, end.transmission)
receiver = end.detector("receive", [75, 50, 75], diameter_mm=1.27)
```

The input axis here points **into the plate**. The helper applies the adapter's
mechanical tilt before refraction, and obtains the polish type from the part.
Use the returned detector in a separate optical trace to evaluate that refracted mode.
It does not include the physical assembly. Use `end.gaussian_source` for the reverse path.
