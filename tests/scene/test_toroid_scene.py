"""A toroidal lens face in a scene: [radius_x, radius_y] on r1 or r2, turned by cylinder_deg, flipped as a lens is,
and refused with what to change where it cannot be built."""

import math

import numpy as np
import pytest

from optomech import SceneError, scene_from_dict, trace
from optomech.scene import toroid_sag

SRC = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 12,
       "wavelength_nm": 587.6, "rays": 200}
LENS = {"name": "L", "type": "lens", "position": [50, 0, 0], "axis": [1, 0, 0], "r1": [40.0, 60.0], "r2": math.inf,
        "thickness": 5, "diameter": 25.4, "material": "N-BK7"}


def build(**change):
    spec = {k: v for k, v in {**LENS, **change}.items() if v is not None}
    return scene_from_dict({"sources": [SRC], "elements": [spec, {
        "name": "det", "type": "detector", "position": [150, 0, 0], "axis": [1, 0, 0], "size": [60, 60]}]})


def test_a_toroidal_face_is_built_with_both_curvatures_turned_by_cylinder_deg():
    s1, s2 = build(cylinder_deg=90).elements[0].surfaces
    assert (s1.curvature, s1.curvature_y, s1.cylinder) == (1 / 40, 1 / 60, False)
    assert s2.curvature_y is None and s2.curvature == 0
    assert s1.frame[0] == pytest.approx((0, 0, 1))  # local x, the profile's direction, turned up
    # a plain face beside a toroid is a sphere without cylinder_deg and a cylinder with it
    assert not build(r2=-200.0).elements[0].surfaces[1].cylinder
    assert build(r2=-200.0, cylinder_deg=0).elements[0].surfaces[1].cylinder
    # the edge spans from the front face's rim, which is not at one height, to the flat back
    edge = build().elements[0].edge
    rim = [toroid_sag(1 / 40, 1 / 60, 12.7 * math.cos(a), 12.7 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 65)]
    assert edge.edge_span[0] == pytest.approx(-2.5 + min(rim), abs=1e-9) and edge.edge_span[1] == 2.5


def test_a_flipped_toroidal_lens_is_the_lens_written_the_other_way_round():
    a = trace(build(flip=True)).detector_hits["det"]
    b = trace(build(r1=math.inf, r2=[-40.0, -60.0])).detector_hits["det"]
    assert np.array_equal(a["ray"], b["ray"]) and np.array_equal(a["x"], b["x"]) and np.array_equal(a["y"], b["y"])


@pytest.mark.parametrize("change, words", [
    ({"r1": [40.0, 60.0, 80.0]}, r"'r1' is \[40.0, 60.0, 80.0\]: a toroidal face is \[radius_x, radius_y\]"),
    ({"r1": [40.0, "flat"]}, r"'r1' \[40.0, 'flat'\]: a radius must be a number in mm or '.inf'"),
    ({"r1": [40.0, 10.0]}, r"the toroidal face 'r1' \[40, 10\] mm does not reach the outline .* reduce 'diameter'"),
    ({"r1": [11.0, 60.0]}, r"the toroidal face 'r1' \[11, 60\] mm does not reach the outline"),
    ({"r2": [-30.0, -30.0], "thickness": 2}, r"the glass is -\d+\.\d+ mm thick at local .* increase 'thickness'"),
    ({"r1": None, "r2": None, "thickness": None, "material": None, "radii": [[40.0, 60.0], -50.0, math.inf],
      "thicknesses": [4, 2], "materials": ["N-BK7", "N-SF5"]},
     r"'radii\[0\]' is \[40.0, 60.0\]: the faces of a cemented lens are spheres or planes"),
])
def test_toroidal_face_mistakes_are_refused_with_what_to_change(change, words):
    with pytest.raises(SceneError, match=words):
        build(**change)
