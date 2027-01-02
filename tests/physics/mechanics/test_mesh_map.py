"""An affine pupil has an exact inverse, flux ratio and output phase."""

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.wave.mesh_map import jacobian, remap


def test_sheared_reversed_pupil_preserves_phase_and_area():
    axis = np.linspace(-1, 1, 65)
    pitch = axis[1] - axis[0]
    x, y = np.meshgrid(axis, axis)
    u, v = -1.5*x + .25*y, .75*y
    valid = x*x + y*y < .9
    area = jacobian(u, v, valid, pitch)
    np.testing.assert_allclose(area[valid], 1.125)
    assert not area[~valid].any()

    # Each edge resolves the ramp even where the diagonal exceeds half a wave.
    def wave(a, b):
        return (1 + .2*a) * np.exp(2.1j * (a-b) / pitch)

    out = remap(u, v, valid, wave(x, y) / np.sqrt(1.125), axis)
    b = y / .75
    a = (.25*b - x) / 1.5
    inside = a*a + b*b < .8
    np.testing.assert_allclose(out[inside], wave(a, b)[inside] / np.sqrt(1.125), atol=1e-12)
    assert not out[a*a + b*b > .91].any()
    with pytest.raises(SceneError, match="Folded"):
        jacobian(x**2, y, valid, pitch)
    with pytest.raises(SceneError, match="Overlapping"):
        remap(x - np.sign(x)*.5, y, valid & (abs(x) > .1), wave(x, y), axis)


def test_overlapping_coherent_sheets_through_a_focus():
    from dataclasses import replace

    from optomech.wave.angular import AngularGrid
    from optomech.wave.mesh import PupilSheet, propagate_sheets

    # A half-wave path offset cancels everywhere. At the focus the
    # in-phase pair acquires the -i of the Fresnel integral.
    start = AngularGrid(3.2, 256, 633)
    end = AngularGrid(.42, 256, 633)
    wl, f, w = 633e-6, 100, .4
    x, y = np.meshgrid(start.x, start.x)
    r2 = x*x+y*y
    p = PupilSheet(x, y, r2 < 2.5, .5*np.exp(-r2/w**2), -r2/(2*f), start.pitch_mm)
    # At 45 degrees a 0.6 wave/pixel horizontal ramp is only 0.424
    # waves per input edge. The output grid would reverse its direction.
    u, v = (x+y)/np.sqrt(2), (y-x)/np.sqrt(2)
    rotated = replace(p, x_mm=u, y_mm=v, opl_mm=.6*wl*u/start.pitch_mm)
    with pytest.raises(SceneError, match="Projected pupil phase"):
        propagate_sheets([rotated], start, 0.)
    q = replace(p, x_mm=-x)
    dark = propagate_sheets([p, replace(q, opl_mm=q.opl_mm+wl/2)], start, 0.)
    assert start.power(dark) < 1e-25
    # A blocked stripe separates reversed branches of a single input mesh.
    both = PupilSheet(np.hstack((x, -x)), np.hstack((y, y)), np.tile(p.valid, 2),
                      np.tile(p.amplitude, 2), np.hstack((p.opl_mm, p.opl_mm+wl/2)), start.pitch_mm)
    np.testing.assert_array_equal(propagate_sheets([both], start, 0.), dark)
    focus = propagate_sheets([p, q], start, f, output=end)
    radial = end.x**2+end.x[:, None]**2
    expected = np.pi*w**2/(1j*wl*f)*np.exp(2j*np.pi*f/wl + 1j*np.pi*radial/(wl*f)
                                           - radial*(np.pi*w/(wl*f))**2)
    np.testing.assert_allclose(focus, expected, atol=2e-6)
    assert not end.unresolved

    # Rays normal to the parabolic wavefront form a folded map just
    # before focus. Undo the exact geometric flight in air, then let
    # the same Fresnel diffraction integral carry the caustic phase.
    z = f * (1 - 1e-5)
    dz = np.sqrt(1-r2/f**2)
    direction = np.stack((-x/f, -y/f, dz), axis=-1)
    folded = replace(p, x_mm=x*(1-z/(f*dz)), y_mm=y*(1-z/(f*dz)), directions=direction,
                     amplitude=2*p.amplitude, opl_mm=p.opl_mm+z/dz)
    with pytest.raises(SceneError, match="Folded"):
        propagate_sheets([folded], start, f-z, output=end)
    recovered = propagate_sheets([folded], start, f-z, output=end, clear_air_mm=z)
    np.testing.assert_allclose(recovered, expected, atol=2e-6)
    assert not end.unresolved
