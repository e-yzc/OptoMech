"""Optional catalog glass keeps the recorded split and the original part identity."""

import math

import pytest
from physics_bench import CHIEF_ONLY, det

from optomech import scene_from_dict, trace
from optomech.mechanics import parts_list
from optomech.parts.materials import refractive_index
from optomech.scene import SceneError


def _scene(part, wavelength=780, **options):
    splitter = dict(name="pickoff", part=part, position=[50, 0, 0], yaw_deg=225, **options)
    return scene_from_dict(dict(sources=[dict(CHIEF_ONLY, wavelength_nm=wavelength)],
                                elements=[splitter, det(100), det(50, -50, (0, -1, 0), "r")]))


@pytest.mark.parametrize(("part", "wavelength", "delay"), [
    ("BS014", 780, 25.4 * (refractive_index("N-BK7", .78) - 1)),
    ("DMLP650", 780, 3 * (math.sqrt(refractive_index("fused silica", .78)**2 - .5) - math.sqrt(.5))),
])
def test_catalog_glass_adds_delay_without_counting_the_loss_twice(part, wavelength, delay):
    ideal = _scene(part, wavelength)
    glass = _scene(part, wavelength, trace_substrate=True)
    assert parts_list(ideal) == parts_list(glass)
    assert len(ideal.elements[0].surfaces) == 1
    before, after = trace(ideal), trace(glass)
    assert not any(after.surface_wrong_medium)
    for port in ("det", "r"):
        assert after.detector_hits[port]["power"] == pytest.approx(before.detector_hits[port]["power"])
        expected = delay if port == "det" or part == "BS014" else 0.
        assert after.detector_hits[port]["opl"] == pytest.approx([100 + expected], abs=1e-9)


def test_bsn11_requires_orientation_and_keeps_coating_at_the_catalog_datum():
    with pytest.raises(SceneError, match="pickoff.*BSN11.*wedge_azimuth_deg"):
        _scene("BSN11", trace_substrate=True)
    for azimuth in (0, 180):
        sc = _scene("BSN11", trace_substrate=True, wedge_azimuth_deg=azimuth)
        plate = sc.elements[0]
        assert plate.body_thickness == 5 and plate.surfaces[0].origin == (50, 0, 0)
        assert plate.surfaces[0].material_before == "fused silica"
        assert plate.edge.edge_slope[0] == pytest.approx(math.tan(math.radians(-.5 if azimuth == 0 else .5)))
        hits = trace(sc).detector_hits
        assert hits["r"]["power"] == pytest.approx([.1072])
        assert hits["det"]["power"] == pytest.approx([.883])
        assert hits["r"]["opl"] == pytest.approx([100])


@pytest.mark.parametrize("options", [dict(substrate=1.7), dict(trace_substrate="yes"),
                                     dict(trace_substrate=True, thickness=10),
                                     dict(trace_substrate=True, wedge_azimuth_deg=3)])
def test_cube_does_not_accept_glass_overrides(options):
    with pytest.raises(SceneError, match="pickoff"):
        _scene("BS014", **options)
