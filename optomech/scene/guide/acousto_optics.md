## Acousto-optic cells

An `aom` is a thin transmission grating of the sound's period, v / f (`acoustic_velocity_m_s` / `rf_mhz`), whose
grooves stand along local y: its `order` (1 or -1) and order 0 are each a ray. The grating law sets the directions
exactly, so the order turns by lambda f / v (an AOD steers by its RF) and meets the cell symmetrically at the Bragg
angle, sin(theta_B) = lambda f / (2 v) in air: turn the cell by it (`yaw_deg`), toward local x for order 1. Its
share of the light is `efficiency` x sinc^2(dk L / 2), dk the wave-vector mismatch along the cell,
(2 pi / lambda)(sqrt(n_c^2 - t_out^2) - sqrt(n_c^2 - t_in^2)) (t the rays' direction cosines along local x, n_c the
`crystal_index`, L the `interaction_length`): `efficiency` at the Bragg angle, 0 about n_c v / (f L) away from it
(the weak-coupling, Bragg-regime form: Klein and Cook's Q = 2 pi lambda L f^2 / (n_c v^2) well above 1); order 0
takes the rest, nothing is absorbed. `efficiency` is the same at every wavelength (the RF power that reaches it is
not modelled), and the cell does not act on polarization (the field turns with the ray, as at a grating). The light
keeps its frequency: a real cell shifts the diffracted light by the RF (twice in a double pass), which the trace does
not carry; a shifted beam is in effect another source, which does not interfere with this one. A catalog cell (kind
`aom`) gives everything but `rf_mhz` (its centre frequency, which the scene may change within its `rf_band_mhz`),
`order`, `sound_deg` and an `efficiency` at or below its own. Its body is its housing, centred on its position; it
makes no ghosts. `examples/aom_double_pass.yaml` is a double-pass AOM in a cat's eye.
