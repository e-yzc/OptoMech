# Known issues

## Fibre coupling with remapped pupils

**A field coupling above 100% is invalid.** If two disjoint regions of the launch pupil travel
through different optics and are brought into the same fibre mode, the calculation can combine
their mode amplitudes coherently while counting their integrated powers separately. In a constructed
two-beamlet test, each region contributes power π. The port then carries 2π, but the mode projection
gives 4π, or 200% coupling. This example uses synthetic beamlets. It has not been demonstrated
on an ordinary Michelson bench.

Independently check power conservation and the mode overlap for such pupil remapping before
relying on `coupling`, `coupled_power` or a coupling optimization. An answer below 100% alone
does not establish accuracy. The [regression test](../tests/wave/test_path_products.py) records
the counterexample.

## Other optical calculations

| Condition | Effect | Workaround |
| --- | --- | --- |
| A waveplate covers only part of the pupil | Seam detection can join regions across a polarization change. | Check the two polarizations independently. For a purely scalar phase step, use a phase plate. |
| An apodizer transmits very few sampled rays | The paraxial aberration fit can become singular. | Increase source sampling or use `coupling: {model: field}`. |
| A nearly transverse ray meets a high-order asphere | Extreme polynomial extrapolation can cause the intersection search to miss a crossing. | Check the first physical crossing independently over the actual aperture. |
| A large custom coating table is used in a scene with many surfaces | Memory use can grow with the surface count and the largest table. | Reduce the table resolution and check convergence over the wavelengths and angles in use. |
| A monitor sits exactly in the plane of an iris opening | Reported throughput through the opening can be zero. | Put the monitor slightly upstream or downstream. |
| An optimizer probe moves a monitor onto another surface | The coincidence check can stop the search even if the initial scene was valid. | Leave room for a finite-difference step throughout the search range. |
| Scenes passed to Python `trace_many` have disjoint wavelengths and coating bands | Validation can use wavelengths belonging to another scene. | Trace each scene separately or batch scenes with compatible bands. |

## Geometry and clearance

| Condition | Effect | Workaround |
| --- | --- | --- |
| An asphere reaches its greatest sag inside the rim | Collision checks can miss an overlap near that interior extremum. | Inspect the solid and check clearance along the full profile. |
| A mirror has a flat base and polynomial sag | The substrate check can accept a face that crosses the back of the mirror. | Verify the minimum glass thickness over the whole aperture. |
| Prism vertices form a self-intersecting outline | An invalid prism can pass input validation. | Supply the vertices of a convex outline in perimeter order. |
| Independent beams hit opposite bezels of one lens | The reported housing loss can count only the larger loss. | Trace each beam separately and sum the losses. |
| A rectangular acousto-optic cell is exported or checked for collisions | The solid can be cylindrical. | Check the mechanical envelope against the actual rectangular body. |

## Output and playback

| Condition | Effect | Workaround |
| --- | --- | --- |
| A long recording uses per-call tracing overrides | Replay may use default trace settings and keep many previous benches in memory. | Use default settings and split long sessions into shorter recordings. |
| A viewer server restarts while its browser tab stays open | The tab can keep showing the previous bench. | Reload the tab after restarting the server. |
| Several tools append to one recording concurrently | Calls can compete for the same step number. | Serialize calls or give each agent its own recording. |
| A recording advertises a step before its JSON file arrives | Playback can fail on the incomplete step. | Wait for all step files to arrive and reload the recording. |
