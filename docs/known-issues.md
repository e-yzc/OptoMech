# Known issues

## Fibre coupling with remapped pupils

The [two-beamlet regression](../tests/wave/test_path_products.py) that once gave 200% coupling
now gives 100% into the matched mode and 36% into a mode three times as wide. Both the
port and the mode projection include the coherent overlap. For a clipped pupil, the
remaining uncertainty is how much overlap comes from smoothing the edge.
See [model limits](known-limits.md#the-field-beams-and-fibres) and
[the calculation](validation.md#remapped-pupils).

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
