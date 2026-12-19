"""`thickness` on an inline flat optic (mirror, plate beamsplitter, filter, grating, phase plate, polarization parts):
the body along its axis, stored on the element; refused where it has no meaning or comes from a part."""

import pytest
from physics_bench import CHIEF_ONLY

from optomech import SceneError, scene_from_dict

FLAT = {
    "mirror": {},
    "beamsplitter": {},
    "filter": {"transmittance": 0.5},
    "grating": {"lines_per_mm": 600, "reflects": True, "order": 1},
    "phase_plate": {"phase": {"zernike": {"radius_mm": 5, "waves": {4: 0.1}}}, "design_wavelength_nm": 633,
                    "reflects": False},
    "polarizer": {"transmission_axis_deg": 0},
    "waveplate": {"retardance": 0.25, "fast_axis_deg": 45},
    "faraday_rotator": {"rotation_deg": 45},
}


def _element(**spec):
    src = {**CHIEF_ONLY, "wavelength_nm": 633}
    return scene_from_dict({"sources": [src], "elements": [
        {"name": "X", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": 25.4, **spec}]}).elements[0]


@pytest.mark.parametrize("kind", sorted(FLAT))
def test_a_flat_optic_takes_its_thickness(kind):
    assert _element(type=kind, thickness=4.5, **FLAT[kind]).body_thickness == 4.5
    assert _element(type=kind, **FLAT[kind]).body_thickness is None


def test_a_thickness_must_be_positive():
    with pytest.raises(SceneError, match="element 'X'.*'thickness'"):
        _element(type="mirror", thickness=0)


def test_a_cube_beamsplitter_takes_no_thickness():
    src = {**CHIEF_ONLY, "wavelength_nm": 633}
    with pytest.raises(SceneError, match="'thickness'.*cube_side"):
        scene_from_dict({"sources": [src], "elements": [
            {"name": "X", "type": "beamsplitter", "cube_side": 12.7, "diameter": 12.7, "thickness": 3,
             "position": [50, 0, 0],
             "yaw_deg": 135}]})


def test_a_catalog_part_keeps_its_own_thickness():
    src = {**CHIEF_ONLY, "wavelength_nm": 633}
    with pytest.raises(SceneError, match=r"\['thickness'\] come from part 'BB1-E02'"):
        scene_from_dict({"sources": [src], "elements": [
            {"name": "X", "part": "BB1-E02", "thickness": 3, "position": [50, 0, 0], "yaw_deg": 135}]})


def test_a_detector_takes_no_thickness():
    with pytest.raises(SceneError, match="thickness"):
        _element(type="detector", thickness=2)


def test_a_convex_mirror_deeper_at_its_rim_than_its_substrate_is_refused():
    """A mirror's body is its thickness behind the vertex: a convex face that falls further back would cross it."""
    def mirror(**kw):
        return scene_from_dict({"sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0],
                                             "axis": [1, 0, 0], "diameter": 1, "wavelength_nm": 633}],
                                "elements": [{"name": "M", "type": "mirror", "position": [50, 0, 0],
                                              "axis": [-1, 0, 0], **kw}]})

    mirror(radius=-20, diameter=25.4)  # rim sag -4.7 mm, within the 6 mm default substrate
    with pytest.raises(SceneError, match="cross itself"):
        mirror(radius=-14, diameter=25.4)  # rim sag -8.2 mm
    mirror(radius=-14, diameter=25.4, thickness=10)
    with pytest.raises(SceneError, match="cross itself"):
        mirror(radius=-20, diameter=25.4, thickness=4)
