"""A `rays` source launches the rays it lists (offset, direction, power in its frame); a source with a `medium`
starts its rays in that glass. Both against straight lines and Snell's law."""

import math

import numpy as np
import pytest

from optomech.engine.trace import trace
from optomech.scene import SceneError, scene_from_dict, set_rays

ANGLES = (0.0, 10.0, -20.0)  # deg, in the source's local x-z plane
WEIGHTS = (1.0, 2.0, 1.0)


def _fan(medium=None, **extra):
    src = {"name": "fan", "type": "rays", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 600,
           "launch": [{"direction": [math.sin(math.radians(a)), 0, math.cos(math.radians(a))], "power": w}
                      for a, w in zip(ANGLES, WEIGHTS)], **extra}
    if medium is not None:
        src["medium"] = medium
    return src


def _det(x=50.0):
    return {"name": "det", "type": "detector", "position": [x, 0, 0], "axis": [1, 0, 0], "diameter": 400}


def test_a_rays_source_launches_the_rays_it_lists():
    scene = scene_from_dict({"sources": [_fan(power=2.0)], "elements": [_det(100.0)]})
    res = trace(scene)
    assert res.rays_launched == 3 and res.chief_ray_ids == {"fan": 0}
    frame = np.array(scene.sources[0].frame)
    h = res.detector_hits["det"]
    order = np.argsort(h["ray"])
    for i, a in enumerate(ANGLES):  # a straight line from the origin to the plane x = 100
        want = 100 * (math.tan(math.radians(a)) * frame[0] + frame[2])
        hit = res.seg_end[(res.seg_ray == i) & (res.seg_surface >= 0)][-1]
        np.testing.assert_allclose(hit, want, atol=1e-9)
    np.testing.assert_allclose(h["power"][order], 2.0 * np.array(WEIGHTS) / sum(WEIGHTS), rtol=1e-12)
    set_rays(scene, 500)  # --rays leaves a listed source as it is
    assert scene.sources[0].rays == 3


def test_a_source_in_glass_leaves_it_by_snells_law():
    """A fan at the centre of a slab of index 1.5 (faces at x = -10 and +10): each ray leaves the face at x = 10 at
    sin(phi) = 1.5 sin(theta) and meets the plane x = 50 at 10 tan(theta) + 40 tan(phi) across the axis."""
    slab = {"name": "slab", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
            "r2": math.inf, "thickness": 20, "diameter": 100, "material": 1.5}
    scene = scene_from_dict({"sources": [_fan(medium=1.5)], "elements": [slab, _det()]})
    res = trace(scene)
    assert sum(res.surface_wrong_medium) == 0
    frame = np.array(scene.sources[0].frame)
    for i, a in enumerate(ANGLES):
        th = math.radians(a)
        phi = math.asin(1.5 * math.sin(th))
        across = 10 * math.tan(th) + 40 * math.tan(phi)
        want = 50 * frame[2] + across * frame[0]
        hit = res.seg_end[(res.seg_ray == i) & (res.seg_surface >= 0)][-1]
        np.testing.assert_allclose(hit, want, atol=1e-9)
    # The same fan said to start in air meets the face from inside the glass: counted as the wrong medium.
    wrong = trace(scene_from_dict({"sources": [_fan()], "elements": [slab, _det()]}))
    assert sum(wrong.surface_wrong_medium) == 3


def test_a_scene_material_is_traced_by_its_formula():
    """A Cauchy glass of the scene's own (formula 5: n = A + B / lambda^2, lambda in um) as the slab and the source's
    medium: the exit angles follow n at the source's wavelength."""
    A, B, lam_um = 1.52, 0.006, 0.6
    n = A + B / lam_um ** 2
    slab = {"name": "slab", "type": "lens", "position": [0, 0, 0], "axis": [1, 0, 0], "r1": math.inf,
            "r2": math.inf, "thickness": 20, "diameter": 100, "material": "IP-Dip"}
    scene = scene_from_dict({"materials": {"IP-Dip": {"formula": 5, "coefficients": [A, B, -2],
                                                      "range_nm": [400, 1000]}},
                             "sources": [_fan(medium="ip dip")], "elements": [slab, _det()]})
    res = trace(scene)
    assert sum(res.surface_wrong_medium) == 0
    frame = np.array(scene.sources[0].frame)
    th = math.radians(ANGLES[1])
    want = 50 * frame[2] + (10 * math.tan(th) + 40 * math.tan(math.asin(n * math.sin(th)))) * frame[0]
    np.testing.assert_allclose(res.seg_end[(res.seg_ray == 1) & (res.seg_surface >= 0)][-1], want, atol=1e-9)


@pytest.mark.parametrize("change, message", [
    ({"rays": 5}, "takes no 'rays'"),
    ({"launch": []}, "'launch' lists the rays"),
    ({"launch": [{"direction": [0, 0, 0]}]}, "must not be zero"),
    ({"launch": [{"direction": [0, 0, 1], "power": -1}]}, "positive number"),
    ({"medium": "unobtainium"}, "unknown material"),
])
def test_a_bad_rays_source_is_refused(change, message):
    with pytest.raises(SceneError, match=message):
        scene_from_dict({"sources": [{**_fan(), **change}], "elements": [_det()]})


def test_a_traced_field_starts_in_air():
    src = {"name": "g", "type": "gaussian", "position": [0, 0, 0], "axis": [1, 0, 0], "wavelength_nm": 600,
           "waist_diameter": 1.0, "medium": 1.5}
    with pytest.raises(SceneError, match="starts in air"):
        scene_from_dict({"sources": [src], "elements": [_det()]})
