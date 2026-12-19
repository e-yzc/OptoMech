"""A wedged circular plate obeys Snell at the rear plane, with a cylindrical barrel."""

import math

import pytest
from physics_bench import CHIEF_ONLY, det

from optomech import scene_from_dict, trace
from optomech.scene import SceneError
from optomech.scene.derive import Nominal


def plate(split=False, **changes):
    spec = dict(name="glass", type="beamsplitter" if split else "filter", substrate=1.5,
                thickness=4, diameter=10, transmittance=.8, position=[50, 0, 0],
                yaw_deg=180 if split else 0, wedge_deg=0.5)
    if split:
        spec["reflectance"] = .2
    return {**spec, **changes}


@pytest.mark.parametrize(("split", "azimuth", "angle"), [(False, 0, .5), (True, 0, .5), (False, 90, -1),
                                                        (True, 135, 3)])
def test_deviation_at_normal_entry_and_reciprocal_return(split, azimuth, angle):
    glass = plate(split, wedge_deg=angle, wedge_azimuth_deg=azimuth)
    delta = math.asin(1.5 * math.sin(math.radians(angle))) - math.radians(angle)
    # Front local x is world -y for the splitter, world +y for the filter.
    u = (-1 if split else 1) * math.cos(math.radians(azimuth))
    v = math.sin(math.radians(azimuth))
    direction = [math.cos(delta), u * math.sin(delta), v * math.sin(delta)]
    data = dict(sources=[CHIEF_ONLY], elements=[glass, det(100)])
    hits = trace(scene_from_dict(data)).detector_hits["det"]
    assert hits["dir"][0] == pytest.approx([direction[1], direction[2], direction[0]], abs=1e-12)
    opl = 50 + 4*1.5 + 46 / direction[0]
    assert hits["opl"] == pytest.approx([opl], abs=1e-10)
    assert hits["power"] == pytest.approx([.8])
    returning = dict(CHIEF_ONLY, position=[100, 46*u*math.tan(delta), 46*v*math.tan(delta)],
                     axis=[-d for d in direction])
    data = dict(sources=[returning], elements=[glass, det(0, axis=(-1, 0, 0))])
    back = trace(scene_from_dict(data)).detector_hits["det"]
    assert back["x"] == pytest.approx([0.], abs=1e-10)
    assert back["y"] == pytest.approx([0.], abs=1e-10)
    assert back["opl"] == pytest.approx([opl], abs=1e-10)
    assert back["power"] == pytest.approx([.8])


@pytest.mark.parametrize("split", [False, True])
def test_barrel_follows_the_thick_and_thin_edges(split):
    glass = plate(split, wedge_deg=30.)
    for x, y, stopped in ((55.5, 4.8, True), (53, -4.8, False)):
        src = dict(CHIEF_ONLY, position=[x, -y if split else y, -20], axis=[0, 0, 1])
        result = trace(scene_from_dict(dict(sources=[src], elements=[glass])))
        assert result.surface_hits[-1] == int(stopped)
        assert result.escaped_power == pytest.approx(0 if stopped else 1)


def test_rear_aperture_and_bezel_project_to_circles():
    # Local distance along the slanted face is 4.4/cos(30) > 5, but this ray is inside the 4.5 mm opening.
    glass = plate(wedge_deg=30, clear_aperture=9)
    # The ray bends toward the thick edge, reaching the front from -4.4 but the barrel from +4.4.
    for y, stop in ((-4.4, "det"), (4.4, "rim"), (-4.7, "bezel")):
        src = dict(CHIEF_ONLY, position=[70, y, 0], axis=[-1, 0, 0])
        result = trace(scene_from_dict(dict(sources=[src], elements=[glass, det(40, axis=(-1, 0, 0))])))
        assert result.surface_stopped[1] == int(stop == "bezel")
        assert result.surface_hits[-1] == int(stop == "rim")
        assert ("det" in result.detector_hits) == (stop == "det")


def test_reposed_wedge_and_zero_wedge():
    data = dict(sources=[CHIEF_ONLY], elements=[plate(wedge_azimuth_deg=23)])
    nominal = Nominal(data)
    data["elements"][0].update(position=[10, 1, 3], yaw_deg=30, pitch_deg=25)
    assert nominal.copy(data).traced_surfaces == scene_from_dict(data).traced_surfaces
    data["elements"][0] = plate(wedge_deg=0.)
    zero = scene_from_dict(data)
    del data["elements"][0]["wedge_deg"]
    assert zero.traced_surfaces == scene_from_dict(data).traced_surfaces


@pytest.mark.parametrize("options", [{"wedge_deg": 40}, {"wedge_deg": -45}, {"wedge_deg": True},
                                     {"wedge_azimuth_deg": float("nan")}])
def test_invalid_wedge(options):
    with pytest.raises(SceneError, match="glass.*wedge"):
        scene_from_dict(dict(sources=[CHIEF_ONLY], elements=[plate(**options)]))
