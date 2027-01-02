"""A prism entry (scene/prism.py): its faces closed around one glass, refused where the outline cannot be one, on a
prism table in the mechanics, the parts list and the viewer."""


import pytest

from optomech import mechanics, scene_from_dict, summarize, trace
from optomech.scene import SceneError, prism_corners
from optomech.view.bench.payload import _prism_mesh

TRIANGLE = [[-10.0, -5.0], [10.0, -5.0], [0.0, 12.0]]


def _scene(prism=None, source=None, table=False):
    p = {"name": "P", "type": "prism", "position": [0, 0, 75 if table else 0], "yaw_deg": 0, "profile": TRIANGLE,
         "height": 20, "material": "N-BK7", **(prism or {})}
    src = {"name": "s", "type": "collimated", "position": [-50, 0, 75 if table else 0], "axis": [1, 0, 0],
           "diameter": 2, "wavelength_nm": 633, "rays": 50, **(source or {})}
    data = {"sources": [src], "elements": [p]}
    if table:
        data["table"] = {"part": "GT-4560", "corner": [-112.5, -137.5]}
    return scene_from_dict(data)


def test_the_faces_close_the_glass_their_normals_point_in_and_the_ends_are_ground():
    el = _scene({"ground_faces": [1]}).elements[0]
    assert [s.name for s in el.surfaces] == ["P.s1", "P.s2", "P.s3", "P.top", "P.bottom"]
    assert [s.kind for s in el.surfaces] == ["absorber", "refract", "refract", "absorber", "absorber"]
    centroid = (sum(p[0] for p in TRIANGLE) / 3, sum(p[1] for p in TRIANGLE) / 3, 0.0)  # (a, b) is (x, y) at yaw 0
    for s in el.surfaces:  # local z points into the glass, toward its middle
        assert sum((c - o) * z for c, o, z in zip(centroid, s.origin, s.frame[2])) > 0, s.name
        if s.kind == "refract":
            assert (s.material_before, s.material_after) == ("air", "N-BK7")
    corners = prism_corners(el)
    assert sorted({round(p[2], 9) for p in corners}) == [-10.0, 10.0]
    assert sorted((round(p[0], 9), round(p[1], 9)) for p in corners[:3]) == sorted(map(tuple, TRIANGLE))


@pytest.mark.parametrize(("change", "words"), [
    ({"profile": [[0, 0], [10, 0], [5, 2], [10, 10], [0, 10]]}, "convex"),
    ({"profile": [[0, 0], [10, 0]]}, "at least three"),
    ({"profile": [[0, 0], [0, 0], [10, 0], [5, 5]]}, "the same point"),
    ({"ground_faces": [1, 2, 3]}, "grinds every side"),
    ({"ground_faces": [4]}, "1 to 3"),
    ({"height": 0}, "'height'"),
    ({"material": "N-NOPE"}, "N-NOPE"),
    ({"diameter": 10}, "unknown key"),
])
def test_a_prism_that_cannot_be_built_is_refused_with_what_to_change(change, words):
    with pytest.raises(SceneError, match=words):
        _scene(change)


def test_a_beam_wider_than_the_prism_is_never_met_from_the_wrong_side():
    """Rays over the whole outline and past it, up into the ends: every ray inside the glass leaves it through a face,
    none is found in the wrong medium, and none is said to pass just outside a face it went through."""
    scene = _scene({"yaw_deg": 17.0}, {"diameter": 60, "rays": 4000})
    report = summarize(scene, trace(scene))
    assert not [d for d in report["diagnostics"] if "wrong medium" in d]
    assert report["elements"]["P"]["rays_hit"] > 500


def test_a_prism_stands_on_a_prism_table_under_the_middle_of_its_outline():
    mount = {"optic_mount": "GPT-25", "post": "GP-40", "post_holder": "GH-40", "base": "GB-60"}
    scene = _scene({"mount": mount}, table=True)
    built = mechanics.build(scene)
    assert built["assemblies"]["P"]["reachable"] and not built["diagnostics"]
    table = next(s for s in built["shapes"] if s.role == "mount")
    assert table.center[0] == pytest.approx(0.0) and table.center[1] == pytest.approx(sum(p[1] for p in TRIANGLE) / 3)
    assert table.center[2] + table.size[2] / 2 == pytest.approx(75 - 10)  # the prism rests on it
    report = summarize(scene, trace(scene), collisions="primitives")
    assert report["collisions"] == [] and built["hole_contentions"] == []  # its beam reflects totally inside: said, not a fault
    kinds = {i["part_number"]: i["kind"] for i in mechanics.parts_list(scene)["items"]}
    assert kinds["GPT-25"] == "mount"
    with pytest.raises(SceneError, match="prism table"):
        _scene({"mount": {**mount, "optic_mount": "GLM-25"}}, table=True)


def test_a_catalog_prism_takes_its_roll_from_the_scene_and_nothing_else():
    def dove(**kw):
        return scene_from_dict({"sources": [{"name": "s", "type": "collimated", "position": [-50, 0, 0],
                                             "axis": [1, 0, 0], "diameter": 2, "wavelength_nm": 633, "rays": 10}],
                                "elements": [{"name": "D", "part": "GDV10", "position": [0, 0, 0], "yaw_deg": 0,
                                              **kw}]})
    rolled = dove(roll_deg=90).elements[0]
    assert rolled.turn_deg == 90 and max(abs(p[2]) for p in prism_corners(rolled)) == pytest.approx(5.0)
    with pytest.raises(SceneError, match="cannot be overridden"):
        dove(height=12)


def test_the_viewer_draws_a_prism_as_its_corners():
    el = _scene().elements[0]
    mesh = _prism_mesh(el)
    assert len(mesh["positions"]) == 3 * 6 and len(mesh["index"]) == 3 * (2 * 1 + 2 * 3)
    assert max(mesh["index"]) == 5
