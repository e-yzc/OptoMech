"""Cylindrical lenses against optiland's biconic surface (one radius infinite: a cylinder), ray by ray.

Skew rays, off both axes and tilted in both, so the curved and the flat direction are both exercised. Optiland's z
is the engine's +x and its x, y the engine's y, z (reference.py): a lens with cylinder_deg 0 is curved along the
engine's y, optiland's x (radius_x); with 90 along z, optiland's y (radius_y).
"""

import math

import engine as E
import numpy as np
import pytest
import reference as ref

WL = 587.6
LENS = {"r1": 25.84, "r2": math.inf, "thickness": 5.0, "conic1": -1.3, "material": "N-BK7", "x": 20.0}
IMAGE_X = 70.0


def _optiland(deg: float):
    curved = {"radius_x": LENS["r1"], "conic_x": LENS["conic1"], "radius_y": math.inf} if deg == 0 else \
        {"radius_y": LENS["r1"], "conic_y": LENS["conic1"], "radius_x": math.inf}
    t, x = LENS["thickness"], LENS["x"]
    o = ref.optic_with_stop(x - t / 2)
    o.surfaces.add(index=2, surface_type="biconic", thickness=t, material=ref.material(LENS["material"]),
                   tol=1e-15, max_iter=100, **curved)
    o.surfaces.add(index=3, thickness=IMAGE_X - x - t / 2)
    o.surfaces.add(index=4)
    ref.set_on_axis_field(o, WL)
    return o


@pytest.mark.parametrize("deg", [0.0, 90.0])
def test_cylinder_lens_matches_optiland_biconic(deg, record):
    rng = np.random.default_rng(7)
    pts = rng.uniform(-6, 6, (24, 2))
    tilt = rng.uniform(-0.05, 0.05, (24, 2))
    p = np.stack([np.zeros(24), pts[:, 0], pts[:, 1]], -1)
    d = np.stack([np.ones(24), tilt[:, 0], tilt[:, 1]], -1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    lens = E.lens("C", LENS["x"], LENS["r1"], LENS["r2"], LENS["thickness"], LENS["material"], diameter=30.0,
                  conic1=LENS["conic1"], cylinder_deg=deg)
    sources = [E.ray(f"r{i}", p[i], d[i], WL) for i in range(24)]
    scene, res, _ = E.run(sources, [lens, E.detector(IMAGE_X)], report=False)
    got = E.rays_at(scene, res, "det")
    want = ref.trace(_optiland(deg), p, d, WL)
    assert len(got) == 24
    pos = np.array([got[f"r{i}"]["pos"] for i in range(24)])
    dirs = np.array([got[f"r{i}"]["dir"] for i in range(24)])
    record(f"cylinder at {deg:g} deg: landing point (mm)", pos, want["pos"], 1e-9, "optiland")
    record(f"cylinder at {deg:g} deg: direction", dirs, want["dir"], 1e-11, "optiland")
