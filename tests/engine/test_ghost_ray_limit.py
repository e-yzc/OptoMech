"""max_rays holds the light: ghost rays give way first (dropped past the limit, with a note that counts them), and a
trace stops only where its light alone passes the limit."""

import numpy as np
import pytest
from physics_bench import gaussian

from optomech import scene_from_dict, summarize
from optomech.engine.trace import trace, trace_many
from optomech.scene import SceneError

SOURCE = {"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 5,
          "wavelength_nm": 587.6, "rays": 100}
LENS = {"name": "L", "type": "lens", "position": [20, 0, 0], "axis": [1, 0, 0], "r1": 50, "r2": -50, "thickness": 4,
        "diameter": 25, "material": 1.5}
DET = {"name": "det", "type": "detector", "position": [80, 0, 0], "axis": [1, 0, 0], "diameter": 20}


@pytest.mark.parametrize("sources, count", [
    ([SOURCE], 100),
    ([SOURCE, {**SOURCE, "name": "linear", "polarization": {"linear_deg": 0}}], 300),
])
def test_max_rays_checks_the_whole_launch_per_scene_before_any_hits(sources, count):
    scene = scene_from_dict({"sources": sources, "elements": [DET]})
    with pytest.raises(SceneError, match=fr"launch {count} rays.*max_rays={count - 1}"):
        trace(scene, max_rays=count - 1)
    for result in trace_many([scene, scene], max_rays=count):
        assert len(result.detector_hits["det"]["power"]) == count


@pytest.mark.parametrize("limit, value", [("max_rays", 200), ("max_bounces", 2)])
def test_an_incomplete_wave_neighbour_trace_is_reported_even_when_the_light_arrives(limit, value):
    # The chief ray misses the splitter by 0.5 nm. Its two neighbours offset towards +y hit it,
    # adding a ray and a bounce in those traces alone. The monitor keeps the rest alive at the split.
    split = {"name": "BS", "type": "beamsplitter", "position": [10, 0.0100005, 0], "axis": [1, 0, 0],
             "diameter": 0.02, "reflectance": 0.5}
    monitor = {**DET, "name": "plane", "type": "monitor", "position": [20, 0, 0]}
    scene = scene_from_dict({"sources": [gaussian(1, rays=200)], "elements": [split, monitor, DET]})
    assert not trace(scene).wave_neighbour_limited
    result = trace(scene, **{limit: value})
    assert result.surface_hits == [0, 200, 200] and result.stopped_at_bounce_limit == 0
    assert result.wave_neighbour_limited
    [note] = result.notes
    assert "wave neighbour" in note and f"{limit}={value}" in note
    report = summarize(scene, result, collisions="primitives")
    assert note in report["diagnostics"]
    assert not any("cut at an aperture edge" in d for d in report["diagnostics"])


def test_ghosts_past_max_rays_are_dropped_and_the_light_is_whole():
    """100 rays through a lens under max_rays=150: its first face makes 100 ghosts, 50 of which are dropped; the light
    at the detector is bit for bit what it is without ghosts."""
    scene = scene_from_dict({"sources": [SOURCE], "elements": [LENS, DET]})
    plain, ghosted = (trace(scene, max_rays=150, ghost_order=g) for g in (0, 1))
    assert plain.notes == []
    for key in ("ray", "power", "x", "y", "dir", "opl"):
        np.testing.assert_array_equal(ghosted.detector_hits["det"][key], plain.detector_hits["det"][key])
    assert len(ghosted.notes) == 1
    assert ghosted.notes[0].startswith("ghost rays dropped: 100 rays of light and 100 ghost rays passed max_rays=150; "
                                       "50 ghost rays were dropped")


def test_light_past_max_rays_stops_the_trace():
    """A 50/50 splitter doubles 100 rays of light: under max_rays=150 the trace stops, ghosts or not."""
    split = {"name": "BS", "type": "beamsplitter", "position": [10, 0, 0], "yaw_deg": 135, "diameter": 25,
             "reflectance": 0.5}
    scene = scene_from_dict({"sources": [SOURCE], "elements": [split, LENS, DET]})
    for g in (0, 1):
        res = trace(scene, max_rays=150, ghost_order=g)
        assert res.notes == ["stopped: ray count exceeded max_rays=150 after beam splitting"]


def test_light_past_max_rays_is_accounted_as_unresolved():
    """The 200 rays the splitter makes of 100 are let go under max_rays=150: their power is all accounted, as untraced
    (pruned) flux, so what the trace accounts for is what was launched (1 W)."""
    from optomech.engine.trace_power import PRUNED

    split = {"name": "BS", "type": "beamsplitter", "position": [10, 0, 0], "yaw_deg": 135, "diameter": 25,
             "reflectance": 0.5}
    scene = scene_from_dict({"sources": [SOURCE], "elements": [split, LENS, DET]})
    events = trace(scene, max_rays=150, record_power=True).power_events
    assert np.all(events["mode"] == PRUNED)
    assert events["power"].sum() == pytest.approx(1.0, rel=1e-12)
