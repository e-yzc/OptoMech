"""An ideal diagonal in homogeneous glass, with four polished ports and two ground ends."""

import math

import pytest
from physics_bench import CHIEF_ONLY, det

from optomech import scene_from_dict, trace
from optomech.parts.materials import refractive_index
from optomech.scene import SceneError
from optomech.scene.derive import Nominal

CUBE = dict(name="cube", type="beamsplitter", position=[50, 0, 0], yaw_deg=45, diameter=10, cube_side=10)


@pytest.mark.parametrize("reverse", [False, True])
def test_both_cube_arms_include_the_full_glass_delay_once(reverse):
    sign = -1 if reverse else 1
    source = dict(CHIEF_ONLY, position=[100 if reverse else 0, 0, 0], axis=[sign, 0, 0])
    ports = [det(0 if reverse else 100, axis=(sign, 0, 0), name="T"), det(50, -50*sign, (0, -sign, 0), "R")]
    cube = dict(CUBE, substrate="N-BK7", reflectance=0.35, face_ar_reflectance=.01)
    data = dict(sources=[source], elements=[cube, *ports])
    result = trace(scene_from_dict(data))
    n = refractive_index("N-BK7", source["wavelength_nm"] / 1000)
    assert not any(result.surface_wrong_medium)
    for port, fraction in (("T", .65), ("R", .35)):
        hits = result.detector_hits[port]
        assert hits["power"] == pytest.approx([fraction * .99**2])
        assert hits["dir"][0] == pytest.approx([0, 0, 1], abs=1e-12)
        assert hits["opl"] == pytest.approx([90 + 10*n], abs=1e-10)
    data["elements"][0] = CUBE
    ideal = trace(scene_from_dict(data))
    for port in ("T", "R"):
        assert ideal.detector_hits[port]["opl"] == pytest.approx([100])


def test_oblique_cube_lateral_shift_at_transmitted_port():
    angle = math.radians(8)
    inner = math.asin(math.sin(angle) / 1.5)
    source = dict(CHIEF_ONLY, position=[0, -45*math.tan(angle), 0], axis=[math.cos(angle), math.sin(angle), 0])
    scene = scene_from_dict(dict(sources=[source], elements=[dict(CUBE, substrate=1.5), det(100)]))
    t = trace(scene).detector_hits["det"]
    assert t["x"] == pytest.approx([10*math.tan(inner) + 45*math.tan(angle)])
    assert t["opl"] == pytest.approx([90/math.cos(angle) + 15/math.cos(inner)])


def test_polarizing_diagonal_keeps_both_branches_in_glass():
    cube = dict(CUBE, substrate=1.5, polarizing=True, extinction_ratio=1000)
    source = dict(CHIEF_ONLY, polarization={"linear_deg": 45})
    scene = scene_from_dict(dict(sources=[source], elements=[cube, det(100), det(50, -50, (0, -1, 0), "R")]))
    result = trace(scene)
    assert not any(result.surface_wrong_medium)
    assert sum(h["power"].sum() for h in result.detector_hits.values()) == pytest.approx(1.)
    for name in ("det", "R"):
        assert result.detector_hits[name]["opl"] == pytest.approx([105.])


def test_cube_moves_all_faces_and_stops_at_ground_ends():
    source = dict(CHIEF_ONLY, position=[50, 0, 20], axis=[0, 0, -1])
    data = dict(sources=[source], elements=[dict(CUBE, substrate=1.5)])
    nominal = Nominal(data)
    assert len(nominal.scene.traced_surfaces) == 7
    assert sum(trace(nominal.scene).surface_hits) == 1
    data["elements"][0].update(position=[20, 30, 40], yaw_deg=33, pitch_deg=22)
    assert nominal.copy(data).traced_surfaces == scene_from_dict(data).traced_surfaces


@pytest.mark.parametrize("values", [{"face_ar_reflectance": .1}, {"substrate": 1.5, "face_ar_reflectance": 1}])
def test_cube_face_coating_requires_an_actual_cube_and_valid_residual(values):
    with pytest.raises(SceneError, match="face_ar_reflectance"):
        scene_from_dict(dict(sources=[CHIEF_ONLY], elements=[dict(CUBE, **values)]))
