"""Prisms (scene/prism.py): plane faces of one glass, traced by the plane refraction every lens face uses, against
closed forms: an equilateral prism's minimum deviation, a thin wedge's deviation, a dove prism mirroring the beam
across its axis (losing only its two faces' Fresnel reflection to its total internal reflection), and an anamorphic
prism pair's magnification."""

import math

import numpy as np
import pytest

from optomech import scene_from_dict, summarize, trace
from optomech.engine import kernels as K
from optomech.parts.materials import refractive_index


def _source(wavelength_nm, diameter=2.0, rays=40, yaw=0.0, position=(-60.0, 0.0, 0.0), **extra):
    a = math.radians(yaw)
    return {"name": "src", "type": "collimated", "position": list(position), "axis": [math.cos(a), math.sin(a), 0.0],
            "diameter": diameter, "wavelength_nm": wavelength_nm, "rays": rays, **extra}


def _exits(scene):
    """Per ray that leaves the scene: where it started, a point on its last segment and that segment's direction."""
    res = trace(scene)
    out = []
    for k in np.unique(res.seg_ray):
        rows = np.nonzero(res.seg_ray == k)[0]
        last = rows[-1]
        if res.seg_status[last] != K.ESCAPED:
            continue
        d = res.seg_end[last] - res.seg_start[last]
        out.append((res.seg_start[rows[0]], res.seg_start[last], d / np.linalg.norm(d)))
    return out


def _prism(profile, height, material, **kw):
    return {"name": "P", "type": "prism", "position": [0, 0, 0], "profile": profile, "height": height,
            "material": material, **kw}


@pytest.mark.parametrize(("glass", "nm"), [("N-BK7", 587.6), ("N-SF11", 486.1), ("N-SF11", 900.0)])
def test_an_equilateral_prism_turned_to_its_symmetric_path_deviates_by_the_minimum_deviation(glass, nm):
    """At the symmetric path, D = 2 asin(n sin(A / 2)) - A with A = 60 deg; turning the prism a degree either way
    deviates more."""
    n = refractive_index(glass, nm / 1000)
    apex = math.radians(60)
    d_min = 2 * math.asin(n * math.sin(apex / 2)) - apex
    incidence = math.degrees((d_min + apex) / 2)
    s = 25.0
    h = s * math.sqrt(3) / 2
    profile = [[-s / 2, -h / 3], [s / 2, -h / 3], [0, 2 * h / 3]]  # base along the axis, apex to the left

    def deviation(turn):
        # A beam along the axis meets side 3 at 30 deg; turning the prism by -t makes that 30 + t. The beam is aimed
        # at the middle of side 3, [-s / 4, h / 6] in the prism's frame.
        yaw = math.radians(30 - incidence + turn)
        mid_y = -s / 4 * math.sin(yaw) + h / 6 * math.cos(yaw)
        scene = scene_from_dict({"sources": [_source(nm, diameter=1.0, rays=8, position=(-60.0, mid_y, 0.0))],
                                 "elements": [_prism(profile, 20, glass, yaw_deg=math.degrees(yaw))]})
        dirs = [d for _, _, d in _exits(scene)]
        assert len(dirs) == 8
        return [-math.degrees(math.atan2(d[1], d[0])) for d in dirs]  # toward the base: -y

    assert deviation(0.0) == pytest.approx([math.degrees(d_min)] * 8, abs=1e-9)
    assert min(deviation(-1.0)) > math.degrees(d_min) + 1e-3 and min(deviation(1.0)) > math.degrees(d_min) + 1e-3


@pytest.mark.parametrize("wedge_deg", [0.5, 1.0, 3.0])
def test_a_thin_wedge_deviates_by_n_minus_one_times_its_angle(wedge_deg):
    """Square to the front face, the beam leaves the back face at asin(n sin a): D = asin(n sin a) - a, which is
    (n - 1) a to third order in a, toward the thick edge."""
    n = refractive_index("N-BK7", 0.6328)
    a = math.radians(wedge_deg)
    w, t = 25.4, 5.0
    rise = math.tan(a) * w / 2
    wedge = _prism([[-t / 2, -w / 2], [t / 2 - rise, -w / 2], [t / 2 + rise, w / 2], [-t / 2, w / 2]], w, "N-BK7",
                   ground_faces=[1, 3], yaw_deg=0.0)
    dirs = [d for _, _, d in _exits(scene_from_dict({"sources": [_source(632.8, diameter=8.0)], "elements": [wedge]}))]
    turned = [math.atan2(d[1], d[0]) for d in dirs]  # toward +y, the thick edge
    assert turned == pytest.approx([math.asin(n * math.sin(a)) - a] * len(dirs), abs=1e-12)
    assert turned[0] == pytest.approx((n - 1) * a, rel=(n * n + n) * a * a / 6 * 1.1)


def _dove(n, aperture=10.0):
    """A 45 deg dove prism whose axis (b = 0) maps onto itself: inside, the ray slopes by t = 45 deg - asin(sin 45
    deg / n) toward the base, so a ray entering y above the base leaves L / (1 + cot t) - y above it; the length
    L = A (1 + cot t) mirrors the beam across the middle of the aperture A."""
    t = math.pi / 4 - math.asin(math.sin(math.pi / 4) / n)
    length = aperture * (1 + 1 / math.tan(t))
    a = aperture
    return [[-length / 2, -a / 2], [length / 2, -a / 2], [length / 2 - a, a / 2], [-length / 2 + a, a / 2]]


@pytest.mark.parametrize("roll", [0.0, 90.0])
def test_a_dove_prism_mirrors_the_beam_across_its_axis_and_keeps_its_direction(roll):
    """Each ray leaves parallel to the axis at the mirror image of where it came in: across the axis in the table
    plane at roll 0 (b to -b), up for down at roll 90, the other coordinate kept."""
    n = refractive_index("N-BK7", 0.5876)
    dove = _prism(_dove(n), 10.0, "N-BK7", ground_faces=[3], axis=[1, 0, 0], roll_deg=roll)
    exits = _exits(scene_from_dict({"sources": [_source(587.6, diameter=6.0, rays=60)], "elements": [dove]}))
    assert len(exits) == 60
    for start, point, d in exits:
        assert d == pytest.approx([1, 0, 0], abs=1e-12)
        mirrored = (-start[1], start[2]) if roll == 0 else (start[1], -start[2])
        assert (point[1], point[2]) == pytest.approx(mirrored, abs=1e-9)


def test_a_dove_prism_loses_only_the_fresnel_reflection_of_its_two_faces():
    """The base reflects totally; s and p (in the table plane, the plane of incidence of all three faces) each pass
    T(45 deg) at the entrance and the same T coming out (reciprocity), so unpolarized light passes
    (Ts^2 + Tp^2) / 2."""
    n = refractive_index("N-BK7", 0.5876)
    ci = math.cos(math.pi / 4)
    ct = math.sqrt(1 - (math.sin(math.pi / 4) / n) ** 2)
    rs = ((ci - n * ct) / (ci + n * ct)) ** 2
    rp = ((n * ci - ct) / (n * ci + ct)) ** 2
    dove = _prism(_dove(n), 10.0, "N-BK7", ground_faces=[3], axis=[1, 0, 0])
    det = {"name": "det", "type": "detector", "position": [60, 0, 0], "axis": [1, 0, 0], "diameter": 20}
    scene = scene_from_dict({"sources": [_source(587.6, diameter=6.0, rays=200, polarization="unpolarized")],
                             "elements": [dove, det]})
    power = summarize(scene, trace(scene))["detectors"]["det"]["power"]
    assert power == pytest.approx(((1 - rs) ** 2 + (1 - rp) ** 2) / 2, abs=1e-6)  # the report rounds to 1e-6


def test_an_anamorphic_prism_pair_widens_the_beam_in_one_direction_by_the_product_of_its_two_magnifications():
    """A prism of apex a met at sin(i) = n sin(a) sends the beam out square to its exit face: across, in the plane of
    refraction, the beam grows by M = cos(a) / cos(i) (its footprint on the entrance face is the same on both sides).
    A second prism turned round (roll 180) behind it grows it by M again and undoes the deviation i - a, so the beam
    leaves parallel to where it came from, M^2 wider in the table plane and as tall as it was."""
    nm, glass = 780.0, "N-SF11"
    n = refractive_index(glass, nm / 1000)
    apex = math.radians(30.0)
    i = math.asin(n * math.sin(apex))
    m = math.cos(apex) / math.cos(i)
    w = 10.0
    run = w * math.tan(apex)
    profile = [[-run / 2, -w / 2], [run / 2, -w / 2], [run / 2, w / 2]]  # the long face's middle at [0, 0]
    turn = i - apex
    u = (math.cos(-turn), math.sin(-turn), 0.0)
    exit_point = [run / 2 * c for c in u]  # the chief ray runs along the first prism's axis to its exit face
    second = [p + 30.0 * c for p, c in zip(exit_point, u)]
    elements = [_prism(profile, 12.0, glass, yaw_deg=math.degrees(-turn)),
                {**_prism(profile, 12.0, glass, yaw_deg=0.0, roll_deg=180.0), "name": "P2", "position": second}]
    exits = _exits(scene_from_dict({"sources": [_source(nm, diameter=3.0, rays=60)], "elements": elements}))
    assert len(exits) == 60
    for _, _, d in exits:
        assert d == pytest.approx([1, 0, 0], abs=1e-12)
    starts = np.array([s for s, _, _ in exits])
    ends = np.array([p for _, p, _ in exits])
    # Each ray leaves along x: its y is spread by M^2 about the chief ray's, its z kept.
    gain = np.polyfit(starts[:, 1], ends[:, 1], 1)[0]
    assert gain == pytest.approx(m * m, rel=1e-12)
    assert ends[:, 2] == pytest.approx(starts[:, 2], abs=1e-12)
    assert m * m > 3  # the pair: about 3.3 at 30 deg in N-SF11
