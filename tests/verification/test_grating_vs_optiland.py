"""A transmission grating against optiland's plane grating surface (surface_type 'grating'), ray by ray.

Skew rays at several angles, two orders and two groove directions. Optiland's z is the engine's +x and its x, y the
engine's y, z (reference.py). Its grating vector at groove_orientation_angle a is (-sin a, cos a) in its x, y: the
engine's grating turned by groove_deg = a + 90 (the engine's grating vector at groove_deg g is (cos g, sin g) in its
local x, y, the world y, z here). Its period is in um.
"""

import math

import engine as E
import numpy as np
import pytest
import reference as ref

WL = 632.8
LINES = 600.0
GRATING_X, IMAGE_X = 20.0, 60.0


def _optiland(order: int, angle_deg: float):
    o = ref.optic_with_stop(GRATING_X)
    o.surfaces.add(index=2, surface_type="grating", grating_order=order, grating_period=1000.0 / LINES,
                   groove_orientation_angle=math.radians(angle_deg), thickness=IMAGE_X - GRATING_X)
    o.surfaces.add(index=3)
    ref.set_on_axis_field(o, WL)
    return o


@pytest.mark.parametrize("order", [1, -1, 2])
@pytest.mark.parametrize("angle_deg", [0.0, 35.0])
def test_grating_matches_optiland(order, angle_deg, record):
    rng = np.random.default_rng(11)
    pts = rng.uniform(-5, 5, (20, 2))
    tilt = rng.uniform(-0.1, 0.1, (20, 2))  # every order propagates (order 2: m lambda / d = 0.76)
    p = np.stack([np.zeros(20), pts[:, 0], pts[:, 1]], -1)
    d = np.stack([np.ones(20), tilt[:, 0], tilt[:, 1]], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    grating = {"name": "G", "type": "grating", "position": [GRATING_X, 0, 0], "axis": [1, 0, 0], "diameter": 40.0,
               "lines_per_mm": LINES, "order": order, "reflects": False, "groove_deg": angle_deg + 90.0}
    sources = [E.ray(f"r{i}", p[i], d[i], WL) for i in range(20)]
    scene, res, _ = E.run(sources, [grating, E.detector(IMAGE_X)], report=False)
    got = E.rays_at(scene, res, "det")
    want = ref.trace(_optiland(order, angle_deg), p, d, WL)
    assert len(got) == 20
    pos = np.array([got[f"r{i}"]["pos"] for i in range(20)])
    dirs = np.array([got[f"r{i}"]["dir"] for i in range(20)])
    record(f"grating order {order}, grooves at {angle_deg:g} deg: landing point (mm)", pos, want["pos"], 1e-9,
           "optiland")
    record(f"grating order {order}, grooves at {angle_deg:g} deg: direction", dirs, want["dir"], 1e-11, "optiland")
