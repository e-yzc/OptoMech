# Known issues

## Geometry and clearance

| Condition | Effect | Workaround |
| --- | --- | --- |
| A mirror has a flat base and polynomial sag | The substrate check can accept a face that crosses the back of the mirror. | Verify the minimum glass thickness over the whole aperture. |
| Prism vertices form a self-intersecting outline | An invalid prism can pass input validation. | Supply the vertices of a convex outline in perimeter order. |
| Independent beams hit opposite bezels of one lens | The reported housing loss can count only the larger loss. | Trace each beam separately and sum the losses. |
| A rectangular acousto-optic cell is exported or checked for collisions | The solid can be cylindrical. | Check the mechanical envelope against the actual rectangular body. |

## Sequential file exchange

| Condition | Effect | Workaround |
| --- | --- | --- |
| Strict Optiland JSON export uses `BaF2`, `MgF2`, `MgF2-e` or `sapphire` | Export can succeed without a warning even though Optiland 0.7.1 cannot resolve the material selector and rejects the file. | Keep the source YAML. Select the intended catalog and dispersion reference in Optiland, then verify the index at each wavelength before using the model. |
| CODE V or Optiland JSON names an unqualified glass as `S-F4` or `SF-4` | Strict import can silently select SCHOTT SF4 even when HIKARI was intended. | Use `SF4_HIKARI` or `SF4_SCHOTT` in CODE V. In Optiland JSON use `SF4` with an explicit catalog. Check the dispersion report after import. |
| A ZMX coordinate-break comment contains repeated spaces or ends with a double quote | A strict round trip can collapse spaces or drop the trailing quote, including an inch mark. | Keep the original annotations in surface YAML. Use single spaces and spell out units in ZMX comments. |

## Output and playback

| Condition | Effect | Workaround |
| --- | --- | --- |
| A long recording uses per-call tracing overrides | Replay may use default trace settings and keep many previous benches in memory. | Use default settings and split long sessions into shorter recordings. |
| A viewer server restarts while its browser tab stays open | The tab can keep showing the previous bench. | Reload the tab after restarting the server. |
| Several tools append to one recording concurrently | Calls can compete for the same step number. | Serialize calls or give each agent its own recording. |
| A recording advertises a step before its JSON file arrives | Playback can fail on the incomplete step. | Wait for all step files to arrive and reload the recording. |
