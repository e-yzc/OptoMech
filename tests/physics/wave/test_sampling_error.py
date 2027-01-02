"""The sampling error of a cut beam's power and centroid against closed-form disk overlaps."""

import math

import numpy as np
import pytest

from optomech import scene_from_dict, trace


def _cut_beam(rays: int, offset_mm: float) -> dict:
    """A 10 mm flat-top beam on a 6 mm round detector whose centre is offset_mm off the beam's axis (and 0.37 of
    that in height): the share that arrives is the overlap of the two disks."""
    return {"sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                         "diameter": 10.0, "wavelength_nm": 633, "rays": rays}],
            "elements": [{"name": "d", "type": "detector", "position": [50, offset_mm, 0.37 * offset_mm],
                          "axis": [1, 0, 0], "diameter": 6.0}]}


def _disk_overlap(big: float, small: float, d: float) -> float:
    """The area two disks (radii big, small; centres d apart) share, over the big one's area."""
    if d <= big - small:
        return small * small / (big * big)
    a = (small * small * math.acos((d * d + small * small - big * big) / (2 * d * small))
         + big * big * math.acos((d * d + big * big - small * small) / (2 * d * big))
         - 0.5 * math.sqrt((-d + small + big) * (d + small - big) * (d - small + big) * (d + small + big)))
    return a / (math.pi * big * big)


@pytest.mark.parametrize("offset", [1.3, 2.5, 3.7])
@pytest.mark.parametrize("rays", [150, 700, 4000])
def test_the_sampling_error_of_a_cut_beams_power_bounds_its_closed_form(offset, rays):
    """analysis.power_uncertainty: the share of a flat-top beam a round detector catches, off its axis, is within the
    estimated sampling error of the disks' overlap (calibration: at most 0.53 of it), and the error falls with rays."""
    from optomech.analysis.report import power_uncertainty
    scene = scene_from_dict(_cut_beam(rays, offset))
    res = trace(scene)
    got = float(res.detector_hits["d"]["power"].sum())
    exact = _disk_overlap(5.0, 3.0, math.hypot(offset, 0.37 * offset))
    u = power_uncertainty(scene, res, "d")
    assert u > 0
    assert abs(got - exact) <= 0.6 * u
    if rays == 4000:
        sparse = scene_from_dict(_cut_beam(150, offset))
        assert u < 0.3 * power_uncertainty(sparse, trace(sparse), "d")


def test_convergence_requires_three_resolved_samples_and_leaves_the_scene_alone():
    from optomech import check_convergence

    scene = scene_from_dict(_cut_beam(150, 0.0))
    result = check_convergence(scene, "d", "power", rays=500, max_rays=2000)
    assert result["converged"]
    assert [row["value"] for row in result["samples"]] == pytest.approx([0.36] * 3)
    assert scene.sources[0].rays == 150
    short = check_convergence(scene, "d", "power", rays=500, max_rays=750)
    assert short["status"] == "max_rays" and short["samples"][-1]["rays"] == 750
    missed = check_convergence(scene_from_dict(_cut_beam(150, 10)), "d", "power", rays=100, max_rays=400)
    assert missed["status"] == "unresolved" and not missed["converged"]


def test_an_uncut_beam_has_no_sampling_error():
    from optomech.analysis.report import power_uncertainty
    data = _cut_beam(300, 0.0)
    data["elements"][0]["diameter"] = 20.0
    scene = scene_from_dict(data)
    assert power_uncertainty(scene, trace(scene), "d") == 0.0


def _overlap_centroid(big: float, small: float, d: float) -> float:
    """How far the centroid of the area two disks share (radii big, small; centres d apart, overlapping in a lens)
    lies from the small disk's centre: the lens is two circular segments, each of area R^2 acos(h/R) - h sqrt(R^2 -
    h^2) with its centroid 2/3 (R^2 - h^2)^3/2 / area from its circle's centre (h: the chord's distance from it).
    0 where the small disk lies inside the big one."""
    if d <= big - small:
        return 0.0
    x0 =(d * d + big * big - small * small) / (2 * d)  # the chord, from the big disk's centre

    def segment(r: float, h: float) -> tuple[float, float]:
        area = r * r * math.acos(h / r) - h * math.sqrt(r * r - h * h)
        return area, 2 / 3 * (r * r - h * h) ** 1.5 / area

    a1, c1 = segment(big, x0)
    a2, c2 = segment(small, d - x0)
    return d - (a1 * c1 + a2 * (d - c2)) / (a1 + a2)


@pytest.mark.parametrize("offset", [1.3, 2.5, 3.7])
@pytest.mark.parametrize("rays", [150, 700, 4000])
def test_the_sampling_error_of_a_cut_beams_centroid_bounds_its_closed_form(offset, rays):
    """analysis.measure_uncertainty: the centroid of the part of a flat-top beam a round detector catches, off its
    axis, is within the estimated sampling error of the closed form (calibration: at most 0.37 of it for these
    cuts), and the error falls with rays."""
    from optomech.analysis.report import measure, measure_uncertainty
    scene = scene_from_dict(_cut_beam(rays, offset))
    h = trace(scene).detector_hits["d"]
    got = float(np.linalg.norm(measure(h, "centroid_mm")))
    exact = _overlap_centroid(5.0, 3.0, math.hypot(offset, 0.37 * offset))
    u = measure_uncertainty(scene, h, "centroid_mm")
    assert abs(got - exact) <= 0.6 * u
    if rays == 4000:
        sparse = scene_from_dict(_cut_beam(150, offset))
        assert u < 0.3 * measure_uncertainty(sparse, trace(sparse).detector_hits["d"], "centroid_mm")


def test_an_uncut_beams_centroid_is_off_only_by_its_launch_pattern():
    """Uncut, a flat-top beam's centroid is on its axis; the sampled one is off by the sunflower's own offset (about
    0.5 R / n with the even weights of a ray source), within the estimate, and the RMS radius R / sqrt(2) within its
    own."""
    from optomech.analysis.report import _edge_uncertainty, measure, measure_uncertainty
    data = _cut_beam(300, 0.0)
    data["elements"][0]["diameter"] = 20.0
    scene = scene_from_dict(data)
    h = trace(scene).detector_hits["d"]
    c = float(np.linalg.norm(measure(h, "centroid_mm")))
    assert 0 < c <= measure_uncertainty(scene, h, "centroid_mm") and c < 0.6 * 5.0 / 300
    assert _edge_uncertainty(scene, h, "centroid_mm", None) == 0.0
    rms = float(measure(h, "rms_radius_mm")[0])
    assert abs(rms - 5.0 / math.sqrt(2)) <= measure_uncertainty(scene, h, "rms_radius_mm")
