"""Catalog pinholes and irises: a block whose record gives a hole that passes light (`hole_diameter`) or a range of
openings the scene sets (`hole_range`, `opening`); both become the element's annulus (parts/catalog.py,
scene/elements.py)."""

from pathlib import Path

import pytest

from optomech import SceneError, scene_from_dict
from optomech.engine.trace import trace
from optomech.parts.catalog import CatalogError, _check_hole


def _scene(element: dict, diameter: float = 4.0) -> dict:
    return {"name": "aperture part",
            "sources": [{"name": "laser", "type": "collimated", "diameter": diameter, "position": [0, 0, 0],
                         "axis": [1, 0, 0], "wavelength_nm": 633, "rays": 2000}],
            "elements": [{"position": [50, 0, 0], "axis": [1, 0, 0], **element},
                         {"name": "det", "type": "detector", "diameter": 20, "position": [100, 0, 0],
                          "axis": [1, 0, 0]}]}


def test_a_pinhole_part_is_a_hole_in_its_disc():
    el = scene_from_dict(_scene({"name": "pin", "part": "GPH25-100"})).elements[0]
    ap = el.surfaces[0].aperture
    assert el.type == "block" and ap.shape == "annulus"
    assert ap.size == pytest.approx((0.05, 12.7))


@pytest.mark.parametrize("opening", [1.0, 2.0, 3.0])
def test_an_iris_passes_its_opening_of_a_uniform_beam(opening):
    """A uniform 4 mm beam through an iris open to d passes (d / 4)^2 of its power (to the sampling of 2000 rays)."""
    scene = scene_from_dict(_scene({"name": "iris", "part": "GID25", "opening": opening}))
    res = trace(scene, record_segments=False)
    assert float(res.detector_hits["det"]["power"].sum()) == pytest.approx((opening / 4.0) ** 2, abs=0.02)


@pytest.mark.parametrize("element, message", [
    ({"name": "iris", "part": "GID25"}, "give its 'opening'"),
    ({"name": "iris", "part": "GID25", "opening": 25.0}, "opens from 0.8 to 20 mm"),
    ({"name": "pin", "part": "GPH25-100", "opening": 1.0}, "has a fixed hole"),
    ({"name": "blk", "type": "block", "diameter": 10, "opening": 1.0}, "aperture: {annulus"),
])
def test_opening_errors_say_what_to_change(element, message):
    with pytest.raises(SceneError, match=message.replace("{", r"\{").replace("(", r"\(")):
        scene_from_dict(_scene(element))


@pytest.mark.parametrize("optical, mech, kind", [
    ({"hole_diameter": 30.0}, {"diameter": 25.4}, "block"),                  # larger than the part
    ({"hole_range": [5.0, 2.0]}, {"diameter": 25.4}, "block"),               # min above max
    ({"hole_diameter": 0.1, "clear_aperture": 20.0}, {"diameter": 25.4}, "block"),
    ({"hole_diameter": 0.1}, {"diameter": 25.4}, "mirror"),
])
def test_a_bad_hole_in_a_record_is_refused(optical, mech, kind):
    with pytest.raises(CatalogError, match="hole"):
        _check_hole(optical, mech, kind, Path("X.yaml"))
