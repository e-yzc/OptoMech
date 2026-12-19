"""Toroidal lens faces: a profile in local x-z swept on a circle about an axis parallel to local x. Equal radii are
the sphere, an infinite sweep radius the cylinder, a thin toroid has two line foci, and every hit lies on the torus."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, culled_surface_rays

from optomech import scene_from_dict, trace
from optomech.engine import kernels as K
from optomech.parts.materials import refractive_index
from optomech.scene import Surface, frame_from_axis, toroid_reaches, toroid_sag

BASE = {"name": "L", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "thickness": 6, "diameter": 25.4,
        "material": "N-BK7"}


def hits(lens, det_x=90.0, rays=400, diameter=20.0):
    """A collimated beam's hits through the lens (None: without one) on a detector at det_x, sorted by ray."""
    src = {**CHIEF_ONLY, "diameter": diameter, "rays": rays}
    scene = scene_from_dict({"sources": [src], "elements": [lens] * (lens is not None) + [{
        "name": "det", "type": "detector", "position": [det_x, 0, 0], "axis": [1, 0, 0], "size": [60, 60]}]})
    h = trace(scene).detector_hits["det"]
    order = np.argsort(h["ray"], kind="stable")
    return {k: h[k][order] for k in ("x", "y", "dir", "ray")}


def same(a, b, tol=1e-12):
    assert np.array_equal(a["ray"], b["ray"])
    for k in ("x", "y", "dir"):
        assert np.abs(a[k] - b[k]).max() <= tol, k


@pytest.mark.parametrize("turn", [None, 30.0])
def test_a_toroid_of_equal_radii_is_the_sphere(turn):
    # A circle of radius R swept about an axis through its own centre is the sphere of R: the toroid's Newton
    # solution and normal agree with the quadric's to rounding, also with the frame turned about the axis.
    sphere = {**BASE, "r1": 51.5, "r2": -80.0}
    toroid = {**BASE, "r1": [51.5, 51.5], "r2": [-80.0, -80.0], **({"cylinder_deg": turn} if turn is not None else {})}
    same(hits(sphere), hits(toroid))


@pytest.mark.parametrize("turn", [0.0, 30.0])
def test_a_toroid_swept_on_an_infinite_radius_is_the_cylinder(turn):
    cylinder = {**BASE, "r1": 51.5, "r2": math.inf, "cylinder_deg": turn}
    toroid = {**BASE, "r1": [51.5, math.inf], "r2": math.inf, "cylinder_deg": turn}
    same(hits(cylinder), hits(toroid))


def test_a_ray_launched_at_the_vertex_meets_the_toroid_again():
    # The z = 0 section has x = 0.001 y^4, so the next intersection with x = 0.01 y is at y^3 = 10.
    scene = scene_from_dict({
        "sources": [{**CHIEF_ONLY, "axis": [0.01, 1, 0]}],
        "elements": [{**BASE, "position": [1.5, 0, 0], "diameter": 10, "thickness": 3,
                      "r1": [0, 100], "r2": 0, "asphere1": [0.001]}]})
    result = trace(scene, max_bounces=1)
    y = 10 ** (1 / 3)
    assert result.seg_surface[0] == 0
    assert result.seg_end[0] == pytest.approx([0.01 * y, y, 0], abs=1e-10)


@pytest.mark.parametrize("profile", [{"r1": [0, 0]}, {"r1": 0, "cylinder_deg": 0}])
def test_a_ray_along_the_straight_side_of_an_aspheric_cylinder_never_crosses_it(profile):
    scene = scene_from_dict({
        "sources": [{**CHIEF_ONLY, "axis": [0, 0, 1]}],
        "elements": [{**BASE, **profile, "position": [1.5, 0, 0], "diameter": 10, "thickness": 3,
                      "r2": 0, "asphere1": [0.001]}]})
    assert trace(scene).surface_hits[0] == 0


@pytest.mark.parametrize("rx, ry", [(25.84, 51.68), (51.68, 25.84)])
def test_a_plano_toroid_has_two_line_foci_at_the_focal_lengths_of_its_radii(rx, ry):
    # Collimated light into the toroidal face of a plano-toroidal lens: along each of the lens's axes the paraxial
    # focal length is R / (n - 1) for that axis's radius, the back focus f - t / n beyond the flat face (exact for a
    # plano lens, the thick-lens form of the thin-lens 1 / f = (n - 1) / R). Where each ray crosses the axis in one
    # plane moves with the ray's height by aberration terms of second order in (hx, hy); the fit's intercept is the
    # paraxial focus. A 0.4 mm beam on f = 50 to 100 mm leaves those terms near 1e-4 mm and their fit residual far
    # below the 1e-6 mm asked (as the cylinder test of test_cylinder_lenses.py).
    n = refractive_index("N-BK7", np.array([0.5876])).item()
    t = 5.0
    lens = {**BASE, "r1": [rx, ry], "r2": math.inf, "thickness": t}
    for j, radius in enumerate((rx, ry)):
        focus = 50 + t / 2 + radius / (n - 1) - t / n
        hit = hits(lens, det_x=focus, rays=300, diameter=0.4)
        free = hits(None, det_x=focus, rays=300, diameter=0.4)
        assert np.array_equal(hit["ray"], free["ray"])
        h = (free["x"], free["y"])[j]  # the ray's height along this axis at the lens (the beam is collimated)
        other = (free["y"], free["x"])[j]
        keep = np.abs(h) > 0.02
        along = (hit["x"], hit["y"])[j][keep]
        crossing = focus - along * hit["dir"][keep, 2] / hit["dir"][keep, j]
        design = np.stack([np.ones(keep.sum()), h[keep] ** 2, other[keep] ** 2], axis=1)
        (intercept, *_), *_ = np.linalg.lstsq(design, crossing, rcond=None)
        assert intercept == pytest.approx(focus, abs=1e-6), (radius, j)


def _surface(rx, ry, aperture=10.0, conic=0.0):
    s = Surface("s", "e", "refract", (0.0, 0.0, 0.0), frame_from_axis((0, 0, 1)), aperture, 1 / rx, conic,
                material_before="air", material_after=1.5, curvature_y=1 / ry)
    return s, K.pack_geometry([s], [])[:4]


def _torus(p, rx, ry):
    """The implicit torus of a circle of radius rx (centre on the axis at z = rx) swept about the line y = 0,
    z = ry: zero on the surface. The sheet nearer the vertex is the one with sign(ry) sqrt(y^2 + (z - ry)^2)."""
    x, y, z = p
    d = math.copysign(math.sqrt(y * y + (z - ry) ** 2), ry)
    return x * x + (ry - d - rx) ** 2 - rx * rx


@pytest.mark.parametrize("rx, ry", [(30.0, 45.0), (45.0, 30.0), (30.0, -60.0), (-40.0, 25.0)])
def test_an_off_axis_ray_lands_on_the_exact_torus_with_its_normal(rx, ry):
    _, (sf, si, sa, sp) = _surface(rx, ry)
    rng = np.random.default_rng(7)
    met = 0
    for _ in range(300):
        p = np.array([*rng.uniform(-8, 8, 2), -5.0])
        d = np.array([*rng.normal(scale=0.3, size=2), 1.0])
        d /= np.linalg.norm(d)
        t, _ = K._surface(0, *p, *d, 1e-9, sf, si, sa, sp)
        if not math.isfinite(t):
            continue
        met += 1
        q = p + t * d
        assert abs(_torus(q, rx, ry)) < 1e-9, (p, d)
        assert q[2] == pytest.approx(toroid_sag(1 / rx, 1 / ry, q[0], q[1]), abs=1e-12)
        nrm = np.array(K._normal_world(0, *q, sf, si, sa))
        e = 1e-5
        grad = np.array([(_torus(q + e * u, rx, ry) - _torus(q - e * u, rx, ry)) / (2 * e) for u in np.eye(3)])
        assert np.linalg.norm(np.cross(nrm, grad / np.linalg.norm(grad))) < 1e-7
    assert met > 250


@pytest.mark.parametrize("rx, ry", [(20.0, 35.0), (20.0, -30.0), (math.inf, 15.0)])
def test_a_ray_the_toroid_bound_culls_never_crosses_it(rx, ry):
    # kernels._asphere_span skips a ray whose path stays above or below the surface's sag bound (_sag_reach, with a
    # toroid's sweep added): exact only if the bound holds, which a dense sample of each culled path checks; the
    # bounding sphere packed for it (packing._sag_bound) holds the face's sag over its aperture too.
    radius = 10.0
    _, geometry = _surface(rx, ry, radius)
    sf = geometry[0]
    cx, cy = (0.0 if math.isinf(rx) else 1 / rx), 1 / ry
    rr = np.linspace(0, radius, 41)
    worst = max(abs(toroid_sag(cx, cy, r * math.cos(a), r * math.sin(a))) for r in rr
                for a in np.linspace(0, 2 * math.pi, 73))
    assert worst ** 2 + radius ** 2 <= sf[0, K.BR2]
    t = np.linspace(1e-9, 60, 6001)
    culled, met = culled_surface_rays(geometry, 1500)
    for p, d in culled:
        h = p + t[:, None] * d[None]
        ok = np.array([q @ q <= sf[0, K.BR2] and toroid_reaches(cx, cy, q[0], q[1]) for q in h])
        f = np.array([z - toroid_sag(cx, cy, x, y) for x, y, z in h[ok]])
        assert not (f[:-1] * f[1:] <= 0).any(), f"a culled ray from {p} along {d} crosses the surface"
    assert len(culled) > 8 and met > 50
