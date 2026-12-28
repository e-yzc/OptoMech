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
