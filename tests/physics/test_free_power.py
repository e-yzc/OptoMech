"""The light that leaves a scene without ending on anything (TraceResult.escaped_power, escaped_light): a splitter's
unused port carries exactly its reflectance, a beam aimed at nothing all of its power, and ghost light none of it."""

import pytest
from physics_bench import CHIEF_ONLY, det, fold, window

from optomech import scene_from_dict, trace

SRC = {**CHIEF_ONLY, "diameter": 4.0, "rays": 200, "power": 2.0}


def _traced(elements, **kw):
    scene = scene_from_dict({"sources": [SRC], "elements": elements})
    return trace(scene, record_segments=False, **kw)


@pytest.mark.parametrize("reflectance", [0.3, 0.5])
def test_the_unused_port_of_a_splitter_carries_its_reflectance(reflectance):
    res = _traced([fold("BS", "beamsplitter", reflectance=reflectance, transmittance=1 - reflectance), det(200)])
    assert res.escaped_power == pytest.approx(2.0 * reflectance, rel=1e-12)
    assert res.escaped_light == [{"source": "src", "element": "BS", "rays": 200,
                                  "power": pytest.approx(2.0 * reflectance, rel=1e-12)}]
    both = _traced([fold("BS", "beamsplitter", reflectance=reflectance, transmittance=1 - reflectance), det(200),
                    det(100, 100, axis=(0, 1, 0), name="R")])
    assert both.escaped_power == 0.0 and both.escaped_light == []


def test_a_beam_aimed_at_nothing_leaves_whole():
    res = _traced([det(100, 50)])
    assert res.escaped == 200 and res.escaped_power == pytest.approx(2.0, rel=1e-12)
    assert res.escaped_light[0]["element"] is None


def test_ghost_light_is_not_free_light():
    # An uncoated window passes 1 - R at each face; its reflections are absorbed in a trace without ghosts and traced
    # as ghost rays with them, which leave the scene backwards: neither counts.
    plain = _traced([window(1.5), det(200)])
    ghosts = _traced([window(1.5), det(200)], ghost_order=2)
    assert plain.escaped_power == ghosts.escaped_power == 0.0
    assert ghosts.ghost_hits or ghosts.escaped > plain.escaped  # the ghosts were traced, and left
