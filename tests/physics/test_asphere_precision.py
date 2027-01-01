"""Even asphere terms at micrometre scale: a lens some 17 um across whose sag is a sum of 20th-order terms, each in
mm^(1 - 2i) a number near 1e38, that cancel to micrometres. The kernel's sag and its ray-surface hits against the
sag summed exactly in rationals from the same float64 coefficients. And the first of several crossings of a sag that
is not monotone, where Newton's method alone could settle on a later one."""

from fractions import Fraction

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, _asphere_at_origin

R0 = 0.0085  # mm: the half-width of a lens 17 um across
# The sag as a polynomial in rho = r / R0, terms of about 1 um each with alternating signs (A4 rho^4 ... A20 rho^20).
B_MM = (1.0e-3, -1.6e-3, 2.1e-3, -2.4e-3, 2.2e-3, -1.7e-3, 1.1e-3, -0.6e-3, 0.25e-3)
C = 1 / 0.05  # a 50 um base radius


def _coefficients():
    """A4 ... A20 in mm^-3 ... mm^-19, float64, as a scene would carry them (the outside project converted its fit in
    um to these)."""
    return tuple(b / R0 ** (4 + 2 * i) for i, b in enumerate(B_MM))


def _exact_sag(r: float, asph) -> Fraction:
    """The sag at r summed exactly in rationals from the float64 numbers given (base sphere and every term)."""
    u = Fraction(r) ** 2
    c = Fraction(C)
    root = Fraction(np.sqrt(float(1 - c * c * u)))  # the sphere's root: rounded once, the same in both
    z = c * u / (1 + root)
    p = u
    for a in asph:
        p *= u
        z += Fraction(a) * p
    return z


def test_the_sag_of_micrometre_aspheric_terms_holds_to_a_tenth_of_a_picometre():
    from optomech.engine import kernels as K

    asph = _coefficients()
    assert max(abs(a) for a in asph) > 1e37  # A20 is 6.5e37 mm^-19: the scale the issue was about
    _, (sf, si, sa, sp) = _asphere_at_origin(C, 0.0, asph, R0)
    worst = 0.0
    for r in np.linspace(0, R0, 61):
        z, _ = K._asphere_terms(0, r * r, sf, si, sa)
        exact = _exact_sag(float(r), asph)
        worst = max(worst, abs(float(Fraction(z) - exact)))
    # Measured: 2.8e-19 mm (the sag reaches 1.1e-3 mm). The terms reach 2.4e-3 mm, so float64 rounding of their sum
    # is some 1e-18 mm at worst (a few ulps of the largest term); a micrometre lens wants nanometres.
    assert worst < 1e-16


def test_a_ray_meets_a_micrometre_asphere_on_its_exact_surface():
    from optomech.engine import kernels as K

    asph = _coefficients()
    _, (sf, si, sa, sp) = _asphere_at_origin(C, 0.0, asph, R0)
    worst = 0.0
    for r in np.linspace(0.0, 0.98 * R0, 25):
        p = np.array([r, 0.0, -0.01])
        d = np.array([0.0, 0.0, 1.0])
        t, _ = K._surface(0, *p, *d, 1e-9, sf, si, sa, sp)
        assert np.isfinite(t), f"a ray at r = {r} mm misses"
        hit = p + t * d
        worst = max(worst, abs(float(Fraction(hit[2]) - _exact_sag(float(hit[0]), asph))))
    # The hit's z against the exact sag at its r: measured 9e-19 mm, the root found to float64 precision.
    assert worst < 1e-15


# A sag that is not monotone is crossed more than once inside the opening: 0.05 r^2 - 0.002 r^4 (radius 10, conic -1,
# A4 = -0.002) equals 0.2 at r = sqrt(5) and r = sqrt(20) (< 5, the aperture radius). A ray along the surface at
# height 0.2 must stop at the first of them, where the sag's slope is 0.1 r - 0.008 r^3.
def _bump_mirror(y0: float, ay: float):
    from optomech import scene_from_dict, trace

    scene = scene_from_dict({
        "sources": [{"name": "s", "type": "collimated", "position": [0.2, y0, 0], "axis": [0, ay, 0],
                     "diameter": 0.001, "rays": 1, "wavelength_nm": 633}],
        "elements": [{"name": "m", "type": "mirror", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 10,
                      "radius": 10, "conic": -1, "asphere": [-0.002]}]})
    r = trace(scene, record_segments=True)
    first = int(np.nonzero(np.asarray(r.seg_bounce) == 0)[0][0])
    after = int(np.nonzero(np.asarray(r.seg_bounce) == 1)[0][0])
    d = np.asarray(r.seg_end[after]) - np.asarray(r.seg_start[after])
    return np.asarray(r.seg_end[first]), d / np.linalg.norm(d)


def _reflected(y: float, ay: float):
    """The mirror's normal in world (x, y) is (1, -sag'(y)); a ray along (0, ay) reflects about it."""
    n = np.array([1.0, -(0.1 * y - 0.008 * y ** 3)])
    v = np.array([0.0, ay])
    out = v - 2 * (v @ n) / (n @ n) * n
    return out / np.linalg.norm(out)


def test_a_ray_stops_at_the_first_of_two_crossings_of_an_asphere():
    hit, d = _bump_mirror(-6.0, 1.0)
    assert hit[1] == pytest.approx(-np.sqrt(20), abs=1e-9)  # not -sqrt(5), the second crossing
    assert hit[0] == pytest.approx(0.2, abs=1e-12)
    assert d[:2] == pytest.approx(_reflected(-np.sqrt(20), 1.0), abs=1e-9)


def test_the_mirrored_ray_stops_at_the_first_crossing_from_its_side():
    hit, d = _bump_mirror(6.0, -1.0)
    assert hit[1] == pytest.approx(np.sqrt(20), abs=1e-9)
    assert d[:2] == pytest.approx(_reflected(np.sqrt(20), -1.0), abs=1e-9)


def test_a_ray_reflected_at_the_vertex_hits_the_same_asphere_again():
    from optomech import scene_from_dict, trace

    # After the first reflection x = 0.01 y, crossing the sag x = 0.001 y^4 again at y^3 = 10.
    scene = scene_from_dict({
        "sources": [{**CHIEF_ONLY, "position": [0.01, -1, 0], "axis": [-0.01, 1, 0]}],
        "elements": [{"name": "m", "type": "mirror", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "diameter": 10, "asphere": [0.001]}]})
    result = trace(scene, max_bounces=2)
    y = 10 ** (1 / 3)
    assert result.seg_surface[:2].tolist() == [0, 0]
    assert result.seg_end[0] == pytest.approx([0, 0, 0], abs=1e-12)
    assert result.seg_end[1] == pytest.approx([0.01 * y, y, 0], abs=1e-10)


def test_a_ray_crosses_the_sag_twice_in_an_annular_hole_before_meeting_the_mirror():
    from optomech import scene_from_dict, trace

    # x = -0.05 y² + 0.002 y⁴ equals -0.2 at ±sqrt(5) and ±sqrt(20). The ray starts past -sqrt(20)
    # and the next two crossings fall inside the radius-3 hole.
    scene = scene_from_dict({
        "sources": [{**CHIEF_ONLY, "position": [-0.2, -2.5, 0], "axis": [0, 1, 0]}],
        "elements": [{"name": "m", "type": "mirror", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "aperture": {"annulus": [6, 10]}, "radius": -10, "conic": -1, "asphere": [0.002]}]})
    result = trace(scene, max_bounces=1)
    assert result.seg_surface[0] == 0
    assert result.seg_end[0] == pytest.approx([-0.2, np.sqrt(20), 0], abs=1e-10)


def test_a_transverse_ray_crosses_a_high_order_asphere_inside_the_aperture():
    from optomech import scene_from_dict, trace

    # x = y^20 reaches 1 mm at the rim but exceeds a kilometre at twice the aperture radius.
    # A search over that bounding sphere steps past both crossings. The first is at y = -0.8.
    x, slope = 0.8**20, 1e-5
    scene = scene_from_dict({
        "sources": [{**CHIEF_ONLY, "position": [x - 0.7 * slope, -1.5, 0], "axis": [slope, 1, 0]}],
        "elements": [{"name": "m", "type": "mirror", "position": [0, 0, 0], "axis": [1, 0, 0],
                      "diameter": 2, "asphere": [0.] * 8 + [1.]}]})
    result = trace(scene, max_bounces=1)
    assert result.seg_end[0] == pytest.approx([x, -0.8, 0], abs=1e-10)


def test_a_wide_asphere_is_searched_inside_the_real_domain_of_the_base_sphere():
    from optomech.engine import kernels as K

    # The ray z = 1.5 r leaves the origin. A8 makes the search sphere over 2 metres wide, but the
    # sag is defined only inside r = 10 mm. The sag/r ratio increases strictly to the second hit.
    _, arrays = _asphere_at_origin(0.1, 0.0, (0.0, 0.0, 1e-7), 9.9)
    direction = np.array([1.0, 0.0, 1.5]) / np.hypot(1, 1.5)
    t, _ = K._surface(0, 0.0, 0.0, 0.0, *direction, 1e-9, *arrays)
    r = t * direction[0]
    assert 9 < r < 9.9
    assert 1.5 * r == pytest.approx(10 - np.sqrt(100 - r*r) + 1e-7 * r**8, abs=1e-10)


def test_exact_newton_fixed_point_still_checks_for_earlier_crossings():
    from optomech.engine import kernels as K

    # z = x^4 at z = 1 has exact roots at ±1. Start Newton on the
    # second crossing. A zero update must not bypass the first-hit search.
    _, (sf, si, sa, sp) = _asphere_at_origin(0., 0., (1.,), 2.)
    t = K._asphere_root(0, -2., 0., 1., 1., 0., 0., 3., np.inf, 1e-9, sf, si, sa)
    assert t == pytest.approx(1., abs=1e-9)


def test_an_ordinary_ray_through_a_catalog_asphere_takes_newtons_root():
    """An oblique ray through a steep moulded asphere (as AL2520-B, NA 0.54): the residual is proved monotone along
    the ray inside the opening, so Newton's root is the one taken; it lies on the sag."""
    from optomech.engine import kernels as K

    asph = (2.361813418595e-05, -1.130307881793e-08, -1.111390564998e-11, -2.398171396799e-14, 3.035790951341e-17,
            1.366081467742e-19, -1.888158702521e-22)
    _, (sf, si, sa, sp) = _asphere_at_origin(1 / 15.54, -1.35, asph, 11.25)
    p = np.array([8.0, -3.0, -10.0])
    d = np.array([-0.2, 0.1, 1.0]) / np.linalg.norm([-0.2, 0.1, 1.0])
    ta, tb = K._asphere_span(0, *p, *d, 1e-9, sf, si, sa)
    lo, hi = K._asphere_slope(0, *p, *d, ta, tb, sf, si, sa)
    assert lo > 0  # one crossing at most on the whole span
    t, _ = K._surface(0, *p, *d, 1e-9, sf, si, sa, sp)
    assert t == K._asphere_root(0, *p, *d, np.inf, np.inf, 1e-9, sf, si, sa)
    hit = p + t * d
    z, _ = K._asphere_terms(0, hit[0] ** 2 + hit[1] ** 2, sf, si, sa)
    assert abs(hit[2] - z) < 1e-12


# A strong polynomial term takes the sag past the base sphere's sheet: radius -10, A4 = -0.001 at r = 9 gives
# -5.6411 - 6.561 = -12.2021, where c (1 + k) z = 1.22 > 1. The sag is still single valued there (the sphere is defined
# for r < 10), so the axial ray lands on it and reflects about its local normal.
def test_a_ray_lands_where_a_polynomial_term_takes_the_sag_past_the_conics_sheet():
    from optomech import scene_from_dict, trace

    y, c, a4 = 9.0, -0.1, -0.001
    scene = scene_from_dict({
        "sources": [{"name": "s", "type": "collimated", "position": [0, y, 0], "axis": [1, 0, 0], "diameter": 0.001,
                     "rays": 1, "wavelength_nm": 633}],
        "elements": [{"name": "m", "type": "mirror", "position": [20, 0, 0], "axis": [-1, 0, 0], "diameter": 19,
                      "radius": 1 / c, "asphere": [a4], "thickness": 30}]})
    r = trace(scene, record_segments=True)
    bounce = np.asarray(r.seg_bounce)
    first, after = int(np.nonzero(bounce == 0)[0][0]), int(np.nonzero(bounce == 1)[0][0])
    root = np.sqrt(1 - c * c * y * y)
    sag = c * y * y / (1 + root) + a4 * y**4  # local z = -x
    assert sag < -1 / abs(c)
    assert np.asarray(r.seg_end[first])[:2] == pytest.approx([20 - sag, y], abs=1e-9)
    slope = c * y / root + 4 * a4 * y**3  # world x(y) = 20 - sag(y): the normal is (1, slope)
    n, v = np.array([1.0, slope]), np.array([1.0, 0.0])
    out = v - 2 * (v @ n) / (n @ n) * n
    d = np.asarray(r.seg_end[after]) - np.asarray(r.seg_start[after])
    assert d[:2] / np.linalg.norm(d) == pytest.approx(out / np.linalg.norm(out), abs=1e-9)


def test_a_ray_where_the_base_conic_is_undefined_misses_a_polynomial_asphere():
    """Radius 10, A4 = 0.001 within an opening of radius 12: an axial ray at r = 9.99 meets the sag, one at 10.01 or 11
    (1 - c^2 r^2 < 0, no sag) meets nothing, from either side."""
    from optomech.engine import kernels as K

    _, (sf, si, sa, sp) = _asphere_at_origin(0.1, 0.0, (0.001,), 12.0)
    for r in (9.99, 10.01, 11.0):
        for dz in (1.0, -1.0):
            t, _ = K._surface(0, r, 0.0, -50.0 * dz, 0.0, 0.0, dz, 1e-9, sf, si, sa, sp)
            assert np.isfinite(t) == (r < 10)
