"""Finite parallel plates share the mechanical front datum and the lens rim conventions."""

import pytest

from optomech.scene import SceneError, scene_from_dict
from optomech.scene.derive import Nominal


def _data(kind="filter", **extra):
    source = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
              "diameter": 1, "wavelength_nm": 633}
    plate = {"name": "plate", "type": kind, "position": [10, 0, 0], "yaw_deg": 0, "diameter": 10, **extra}
    if kind == "filter":
        plate["transmittance"] = 0.8
    return {"sources": [source], "elements": [plate]}


@pytest.mark.parametrize(("kind", "sign", "front_kind"), [("filter", 1, "filter"), ("beamsplitter", -1, "split")])
def test_signed_plate_datum_and_derived_pose(kind, sign, front_kind):
    data = _data(kind, substrate="N-BK7", thickness=3, clear_aperture=8, rear_ar_reflectance=0.002)
    nominal = Nominal(data)
    plate = nominal.scene.elements[0]
    front, rear = plate.surfaces
    assert (front.kind, rear.kind) == (front_kind, "refract")
    assert front.origin == (10, 0, 0)
    assert rear.origin == (10 + sign * 3, 0, 0)
    media = ("air", "N-BK7") if sign == 1 else ("N-BK7", "air")
    assert (front.material_before, front.material_after) == media
    assert (rear.material_after, rear.material_before) == media
    assert rear.coating_reflectance == 0.002
    assert all((s.aperture_radius, s.stop_radius) == (4, 5) for s in plate.surfaces)
    assert plate.edge.aperture_radius == 5
    assert plate.edge.edge_span == tuple(sorted((0, 3 * sign)))
    data["elements"][0].update(yaw_deg=35, pitch_deg=3, position=[20, 7, 9])
    assert nominal.copy(data).traced_surfaces == scene_from_dict(data).traced_surfaces


def test_scene_glass_and_default_rear_coating():
    data = _data(substrate="custom", thickness=2)
    data["materials"] = {"Custom": {"formula": 5, "coefficients": [1.52, 0.006, -2], "range_nm": [400, 1000]}}
    front, rear = scene_from_dict(data).elements[0].surfaces
    assert front.material_after.startswith("Custom [scene ")
    assert front.material_after == rear.material_before
    assert rear.coating_reflectance == 0.0
    data["sources"][0]["wavelength_nm"] = 1100
    with pytest.raises(SceneError, match="plate.*1100"):
        scene_from_dict(data)


@pytest.mark.parametrize("alias", ["GLASS-X", "glass_x", " Glass   X ", "glassX"])
def test_scene_glasses_cannot_share_the_same_lookup_name(alias):
    data = _data(substrate="Glass-X", thickness=2)
    glass = {"formula": 5, "coefficients": [1.52], "range_nm": [400, 1000]}
    data["materials"] = {"Glass-X": glass, alias: dict(glass, coefficients=[1.8])}
    with pytest.raises(SceneError, match="duplicate material names") as exc:
        scene_from_dict(data)
    assert repr(alias) in str(exc.value) and "'Glass-X'" in str(exc.value)


def test_thickness_alone_remains_an_ideal_plane():
    plate = scene_from_dict(_data(thickness=5)).elements[0]
    assert len(plate.surfaces) == 1 and plate.edge is None and plate.body_thickness == 5


@pytest.mark.parametrize(("values", "message"), [
    ({"substrate": 1.5}, "thickness"),
    ({"rear_ar_reflectance": 0.1}, "substrate"),
    ({"substrate": False, "thickness": 2}, "substrate"),
    ({"substrate": float("inf"), "thickness": 2}, "substrate"),
    ({"substrate": "unknown_glass", "thickness": 2}, "unknown_glass"),
    ({"substrate": 1.5, "thickness": 2, "rear_ar_reflectance": 1}, "rear_ar_reflectance"),
    ({"substrate": 1.5, "thickness": 2, "polarizing": True}, "polarizing"),
    ({"substrate": 1.5, "cube_side": 5, "rear_ar_reflectance": 0.01}, "cube_side"),
])
def test_invalid_plate(values, message):
    with pytest.raises(SceneError, match=message):
        scene_from_dict(_data("beamsplitter", **values))
