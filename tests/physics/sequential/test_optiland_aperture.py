"""Closed-form image F-number and stop reference tests without Optiland."""

import math

import pytest

from optomech.scene import SceneError
from optomech.sequential.exchange import Face, System, from_optiland, system_from_dict, to_optiland
from optomech.sequential.surfaces import SurfaceTrace


def _input():
    system = System("Plano-convex", 8., [486.1, 587.6], [
        Face(thickness=math.inf), Face(50., 4., 1.5), Face(thickness=15.),
        Face(thickness=80., stop=True), Face()
    ], primary=2)
    data = to_optiland(system)
    del data["optomech_aiming"]
    data["aperture"] = dict(type="imageFNO", value=5.)
    return data


def test_image_fno_uses_effective_focal_length_and_tracks_edits():
    data = _input()
    system = from_optiland(data)
    # Power of the single curved interface = (1.5 - 1) / 50 mm.
    assert system.entrance_pupil_mm == pytest.approx(20.)
    assert system.configured({1: {"radius": -25.}}).entrance_pupil_mm == pytest.approx(10.)
    assert to_optiland(system_from_dict(system.data()))["aperture"] == data["aperture"]
    data["surface_group"]["surfaces"][1]["material_post"] = dict(type="Material", name="F5", catalog="schott")
    glass = from_optiland(data)
    assert glass.entrance_pupil_mm == pytest.approx(10 / (glass.surfaces[1].index(587.6) - 1))


@pytest.mark.parametrize("fno", [0, -2, math.nan, math.inf, None, True])
def test_invalid_image_fno(fno):
    data = _input()
    data["aperture"]["value"] = fno
    with pytest.raises(SceneError, match="imageFNO"):
        from_optiland(data)


def test_afocal_image_fno():
    data = _input()
    data["surface_group"]["surfaces"][1]["geometry"]["radius"] = math.inf
    with pytest.raises(SceneError, match="afocal"):
        from_optiland(data)


def test_marginal_target_is_not_a_clipping_mask():
    data = _input()
    system = from_optiland(data, aiming="iterative")
    trace = SurfaceTrace(system, 3)
    # Refraction at the spherical entrance and the flat back surface.
    normal = math.asin(10 / 50)
    theta = normal - math.asin(math.sin(normal) / 1.5)
    sag = 50 * (1 - math.cos(normal))
    radius = 10 - (4 - sag) * math.tan(theta) - 15 * math.tan(math.asin(1.5 * math.sin(theta)))
    assert trace.aiming_radius_mm == pytest.approx(radius, abs=1e-12)
    assert system.surfaces[3].semi_diameter is None
    clipped = SurfaceTrace(system.configured({3: {"semi_diameter": radius * .75}}), 3)
    assert clipped.aiming_radius_mm == pytest.approx(radius, abs=1e-12)
    for i in (0, 1):
        assert clipped.aim(i, (0., 0.), [[0., 1.]])["stop_xy_mm"][0, 1] == pytest.approx(radius)
        assert clipped.sample(i, (0., 0.), [[0., 1.]])[0, 8] == 1
        assert trace.sample(i, (0., 0.), [[0., 1.]])[0, 8] == 0
