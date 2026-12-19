"""A round wedge fills a straight cylinder up to the oblique rear plane."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, STACK, mounted_scene

from optomech import SceneError, mechanics, scene_from_dict
from optomech.mechanics import cad
from optomech.mechanics.shapes import frame

RADIUS = 10.0
THICKNESS = 3.0


def _plate(kind, wedge, azimuth=0.0, axis=(1, 0, 0)):
    spec = {"name": "P", "type": kind, "position": [100, 10, 75], "axis": list(axis),
            "substrate": 1.5, "diameter": 2 * RADIUS, "clear_aperture": 16,
            "thickness": THICKNESS, "wedge_deg": wedge, "wedge_azimuth_deg": azimuth}
    if kind == "filter":
        spec["transmittance"] = 0.8
    return spec


@pytest.mark.parametrize(("kind", "side"), [("filter", 1), ("beamsplitter", -1)])
def test_primitive_includes_the_thick_rim_outside_the_clear_aperture(kind, side):
    scene = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [_plate(kind, 5)]})
    el = scene.elements[0]
    depth = THICKNESS + RADIUS * math.tan(math.radians(5))
    box = mechanics.optic_envelope(el)
    assert mechanics.optic_thickness(el) == pytest.approx(depth)
    assert box.size == pytest.approx([depth, 2 * RADIUS, 2 * RADIUS])
    assert box.center == pytest.approx([100 + side * depth / 2, 10, 75])
    # This small obstacle misses a parallel plate but cuts the thick edge of a wedge.
    obstacle = {"center": [100 + side * 3.5, 19, 75], "size": [0.2, 0.2, 0.2]}
    assert mechanics.primitive_collisions(scene, keepouts=[obstacle])["collisions"]


def test_mount_fit_uses_the_full_thickness_of_the_wedge():
    plate = {**_plate("filter", 5), "diameter": 25.4, "thickness": 6.5, "mount": STACK}
    # At the centre this would fit LMR1/M's 7.1 mm seat. At the rim it reaches 7.61 mm.
    with pytest.raises(SceneError, match="does not fit LMR1/M"):
        mounted_scene([plate])


@pytest.mark.parametrize(("kind", "side"), [("filter", 1), ("beamsplitter", -1)])
@pytest.mark.parametrize(("wedge", "azimuth", "axis"), [(5, 0, (1, 0, 0)), (-4, 37, (1, 2, -3))])
def test_solid_volume_and_world_extrema(kind, side, wedge, azimuth, axis):
    pytest.importorskip("build123d")
    el = scene_from_dict({"sources": [CHIEF_ONLY], "elements": [_plate(kind, wedge, azimuth, axis)]}).elements[0]
    solid = cad.optic_solid(el)
    # The depth term linear in x and y integrates to zero over the circular footprint.
    assert solid.volume == pytest.approx(math.pi * RADIUS**2 * THICKNESS, rel=1e-8)
    assert len(solid.solids()) == 1
    x, y, z = np.asarray(el.surfaces[0].frame)
    phi = math.radians(azimuth)
    slope = side * math.tan(math.radians(wedge))
    # Each world-coordinate extremum of a disk spanned by u and v is the radius times
    # hypot(u_i, v_i) from its centre. The rear ellipse adds the wedge rise along z.
    front = np.asarray(el.position)
    rear = front + side * THICKNESS * z
    u, v = x + slope * math.cos(phi) * z, y + slope * math.sin(phi) * z
    first, last = RADIUS * np.hypot(x, y), RADIUS * np.hypot(u, v)
    bounds = solid.bounding_box()
    np.testing.assert_allclose(tuple(bounds.min), np.minimum(front - first, rear - last), rtol=0, atol=1e-6)
    np.testing.assert_allclose(tuple(bounds.max), np.maximum(front + first, rear + last), rtol=0, atol=1e-6)
    box = mechanics.optic_envelope(el)
    rotation = np.asarray(frame(box))
    for center, a, b in ((front, x, y), (rear, u, v)):
        extent = np.abs(rotation @ (center - box.center)) + RADIUS * np.hypot(rotation @ a, rotation @ b)
        assert np.all(extent <= np.asarray(box.size) / 2 + 1e-9)
