"""A polarized ray launched along its source's local x, where x has no direction across it, takes its basis from local
y (trace._polarize_launch): x' = y x d. For a source along world +x (local x = world +y, y = world +z), a ray along
local x (world +y) polarized along x carries E = z x y = -x (world): along -x, the local x of a detector facing +y."""

import numpy as np
import pytest

from optomech import scene_from_dict, summarize, trace


def _along_x(direction):
    src = {"name": "s", "type": "rays", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 600,
           "polarization": {"linear_deg": 0}, "launch": [{"direction": direction}]}
    det = {"name": "det", "type": "detector", "position": [0, 50, 0], "axis": [0, 1, 0], "diameter": 20}
    scene = scene_from_dict({"sources": [src], "elements": [det]})
    res = trace(scene)
    return res.detector_hits["det"], summarize(scene, res)["detectors"]["det"]


@pytest.mark.parametrize("direction", [[1, 0, 0], [1, 0, 1e-8], [1, 0, 1e-3], [1, 1e-9, 0]])
def test_a_ray_along_local_x_has_a_polarization_basis(direction):
    """Along x and within 1e-6 rad of it (the y basis) and beyond it towards the axis (x projected across the ray,
    sin x - cos z there: -z as it nears x), the field is E along the detector's local x, of unit power, fully
    polarized at 0 deg."""
    with np.errstate(all="raise"):
        hits, report = _along_x(direction)
    np.testing.assert_allclose(np.abs(hits["jones"][0]), [1.0, 0.0], atol=1e-3)
    assert report["power"] == pytest.approx(1.0, rel=1e-12)
    pol = report["polarization"]
    assert pol["dop"] == pytest.approx(1.0, abs=1e-9)
    assert pol["pol_angle_deg"] == pytest.approx(0.0, abs=0.1)
