"""Cylindrical and rectangular lenses: line foci, turned axes, a hyperbolic cylinder, a line waist."""

import math

import numpy as np
import pytest
from physics_bench import CHIEF_ONLY, CYL_R, CYL_T, LAM, cylinder_lens, det, gaussian, wave_at

from optomech import SceneError, scene_from_dict, summarize, trace
from optomech.parts.materials import refractive_index


def cylinder_hits(lens, det_x, rays=200, diameter=0.4):
    """Hits of a collimated beam through the lens on a detector at det_x, and of the same rays without the lens."""
    src = {**CHIEF_ONLY, "diameter": diameter, "rays": rays}
    out = []
    for elements in ([lens], []):
        scene = scene_from_dict({"sources": [src], "elements": elements + [
            {"name": "det", "type": "detector", "position": [det_x, 0, 0], "axis": [1, 0, 0], "size": [40, 40]}]})
        hits = trace(scene).detector_hits["det"]
        order = np.argsort(hits["ray"], kind="stable")  # by ray id: rays arrive in the order of their bounces
        out.append({k: v[order] for k, v in hits.items() if k in ("x", "y", "dir", "ray")})
    return out


def test_cylinder_focuses_a_line_at_its_paraxial_focal_length_and_leaves_the_other_axis():
    # f = R / (n - 1), and from the flat back face the focus lies f - t / n further. A ray keeps its height and
    # direction exactly along the cylinder axis (detector y here): the normal has no component there.
    n = refractive_index("N-BK7", np.array([0.5876])).item()
    focus = 50 + CYL_T / 2 + CYL_R / (n - 1) - CYL_T / n
    hit, free = cylinder_hits(cylinder_lens(), focus)
    assert np.array_equal(hit["ray"], free["ray"])
    assert np.array_equal(hit["y"], free["y"]) and np.all(hit["dir"][:, 1] == 0)
    curved = np.abs(free["x"]) > 0.02
    # Where each ray crosses the axis in the curved plane, from its hit and its direction. The spherical aberration
    # moves it by a h^2 (h the ray's height along the curve): the fit's intercept is the paraxial focus.
    h2 = free["x"][curved] ** 2
    crossing = focus - hit["x"][curved] * hit["dir"][curved, 2] / hit["dir"][curved, 0]
    slope, intercept = np.polyfit(h2, crossing, 1)
    assert intercept == pytest.approx(focus, abs=1e-6) and slope < 0  # under-corrected, as a positive lens is
    assert np.abs(hit["x"]).max() < 1e-4


@pytest.mark.parametrize("deg", [90.0, 30.0, -135.0])
def test_cylinder_deg_turns_the_curved_direction_about_the_axis(deg):
    n = refractive_index("N-BK7", np.array([0.5876])).item()
    focus = 50 + CYL_T / 2 + CYL_R / (n - 1) - CYL_T / n
    hit, free = cylinder_hits(cylinder_lens(deg), focus)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    along_curve = lambda h: c * h["x"] + s * h["y"]  # noqa: E731
    along_cylinder = lambda h: -s * h["x"] + c * h["y"]  # noqa: E731
    assert np.abs(along_curve(hit)).max() < 1e-5
    assert along_cylinder(hit) == pytest.approx(along_cylinder(free), abs=1e-12)


def test_a_hyperbolic_cylinder_focuses_every_ray_of_its_plane_on_one_line():
    # Collimated light through the flat face, out through a face of conic -n^2: exact on axis at f = R / (n - 1)
    # beyond the vertex, at every height. The same profile through the asphere path (a zero A4 term) agrees.
    n = refractive_index("N-BK7", np.array([0.5876])).item()
    focus = 50 + CYL_T / 2 + CYL_R / (n - 1)
    for extra in ({}, {"asphere1": [0.0]}):
        lens = cylinder_lens(conic1=-n * n, flip=True, size=[16, 10], **extra)
        hit, free = cylinder_hits(lens, focus, rays=100, diameter=14)
        glass = np.abs(free["y"]) < 4.9  # within the lens's 10 mm along the cylinder; the rest passes by it
        assert glass.sum() > 40 and np.abs(free["x"][glass]).max() > 6
        assert np.abs(hit["x"][glass]).max() < 1e-9, extra
        assert np.array_equal(hit["y"], free["y"]) and np.all(hit["dir"][:, 1] == 0)


def test_a_rectangular_lens_passes_light_inside_its_outline_and_its_sides_stop_rays():
    lens = cylinder_lens(size=[6, 10])  # 6 mm along the curve (detector x), 10 mm along the cylinder (y)
    hit, free = cylinder_hits(lens, 60, rays=300, diameter=14)
    assert np.array_equal(hit["ray"], free["ray"])  # unmounted: what misses the glass passes by
    x, y = np.abs(free["x"]), np.abs(free["y"])
    refracted = hit["x"] != free["x"]
    clear = (x > 0.1) & (np.abs(x - 3) > 0.05) & (np.abs(y - 5) > 0.05)  # off the axis, off the outline
    assert np.array_equal(refracted[clear], ((x <= 3) & (y <= 5))[clear])
    assert refracted[clear].sum() > 20 and (~refracted[clear]).sum() > 100
    # a ray across the lens between its faces meets a flat side of the outline and is stopped there
    for axis, side in (([0, 1, 0], "x"), ([0, 0, 1], "y")):  # world y is the lens's local x, world z its y
        src = {**CHIEF_ONLY, "position": [50, -20 * axis[1], -20 * axis[2]], "axis": axis}
        det_ = {"name": "det", "type": "detector", "position": [50, 20 * axis[1], 20 * axis[2]], "axis": axis,
                "diameter": 5}
        for elements, power in (([lens, det_], 0.0), ([det_], 1.0)):
            scene = scene_from_dict({"sources": [src], "elements": elements})
            assert summarize(scene, trace(scene))["detectors"]["det"]["power"] == pytest.approx(power), side


def test_a_gaussian_beam_through_a_cylinder_has_a_line_waist_by_the_closed_form():
    # Focused axis: 2 w = 2 lambda f / (pi w0) at the focus (w0 at the lens, z_R >> f). The other axis propagates
    # freely: 2 w0 sqrt(1 + (z / z_R)^2), with z_R = pi w0^2 / lambda.
    n = refractive_index("N-BK7", np.array([0.633])).item()
    f, w0 = CYL_R / (n - 1), 1.0
    focus = 50 + CYL_T / 2 + f - CYL_T / n
    wave = wave_at([cylinder_lens(size=[12, 12]), {**det(focus), "diameter": 8}], gaussian(w0, waist_position=50,
                                                                                          rays=500))
    z_r = math.pi * w0 ** 2 / LAM
    assert wave["beam_diameter_mm"][0] == pytest.approx(2 * LAM * f / (math.pi * w0), rel=5e-3)
    assert wave["beam_diameter_mm"][1] == pytest.approx(2 * w0 * math.sqrt(1 + ((focus - 50) / z_r) ** 2), rel=1e-3)
    assert wave["m2"] == pytest.approx([1, 1], abs=5e-3)


@pytest.mark.parametrize("deg", [45.0, 30.0])
def test_a_line_focus_turned_from_the_detector_axes_reads_its_principal_axes(deg):
    # ISO 11146-2 (simple astigmatism): the same beam as above with the cylinder turned about the axis is measured
    # along its own principal axes, at the cylinder's angle: the closed-form widths and M^2 = 1, as at 0 deg.
    # Along the detector's x and y it read 1.4136 mm on both and M^2 6.11 at 45 deg.
    n = refractive_index("N-BK7", np.array([0.633])).item()
    f, w0 = CYL_R / (n - 1), 1.0
    focus = 50 + CYL_T / 2 + f - CYL_T / n
    wave = wave_at([cylinder_lens(deg, size=[12, 12]), {**det(focus), "diameter": 8}],
                   gaussian(w0, waist_position=50, rays=500))
    z_r = math.pi * w0 ** 2 / LAM
    line, free = 2 * LAM * f / (math.pi * w0), 2 * w0 * math.sqrt(1 + ((focus - 50) / z_r) ** 2)
    assert abs(wave["axes_deg"]) == pytest.approx(deg, abs=0.05)
    focused = 0 if abs(wave["beam_diameter_mm"][0] - line) < abs(wave["beam_diameter_mm"][1] - line) else 1
    assert wave["beam_diameter_mm"][focused] == pytest.approx(line, rel=5e-3)
    assert wave["beam_diameter_mm"][1 - focused] == pytest.approx(free, rel=1e-3)
    assert wave["waist_shift_mm"][focused] == pytest.approx(-0.0204, abs=5e-4)
    assert wave["m2"] == pytest.approx([1, 1], abs=5e-3)
    aligned = wave_at([cylinder_lens(size=[12, 12]), {**det(focus), "diameter": 8}],
                      gaussian(w0, waist_position=50, rays=500))
    assert "axes_deg" not in aligned  # on the detector's axes the keys are x and y, as before


def test_a_cemented_cylindrical_lens_is_the_singlet_when_both_glasses_are_one():
    single = cylinder_lens(size=[10, 10], cylinder_deg=90.0)
    cemented = {**{k: v for k, v in single.items() if k not in ("r1", "r2", "thickness", "material")},
                "radii": [CYL_R, -80.0, math.inf], "thicknesses": [2.0, 3.0], "materials": ["N-BK7", "N-BK7"]}
    a, _ = cylinder_hits(single, 100, diameter=6)
    b, _ = cylinder_hits(cemented, 100, diameter=6)
    assert np.array_equal(a["ray"], b["ray"])
    assert a["y"] == pytest.approx(b["y"], abs=1e-9) and a["x"] == pytest.approx(b["x"], abs=1e-9)


@pytest.mark.parametrize("change, words", [
    ({"size": [10, 10]}, "give exactly one of 'diameter' .* or 'size"),
    ({"diameter": None, "size": [60, 10]}, "size 60 x 10 mm is larger than the surface allows"),
    ({"diameter": None, "size": [10, 10], "clear_aperture": 8}, "'clear_aperture' is for a round optic"),
    ({"cylinder_deg": "up"}, "'cylinder_deg' must be a number"),
])
def test_cylindrical_lens_mistakes_are_refused_with_what_to_change(change, words):
    spec = {k: v for k, v in {**cylinder_lens(), **change}.items() if v is not None}
    with pytest.raises(SceneError, match=words):
        scene_from_dict({"sources": [CHIEF_ONLY], "elements": [spec]})
