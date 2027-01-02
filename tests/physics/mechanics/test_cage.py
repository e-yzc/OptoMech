"""A horizontal pencil beam meets the near surface of a vertical cage rod."""

import pytest

from optomech.engine.trace import trace
from optomech.scene import scene_from_dict


def test_cage_rod_intercept():
    scene = scene_from_dict({
        "table": {"part": "GT-4560", "corner": [-112.5, -112.5]},
        "cages": {"fold": ["M"]},
        "elements": [{"name": "M", "type": "mirror", "position": [0, 0, 75], "axis": [1, 0, 0], "diameter": 25.4}],
        "sources": [{"name": "probe", "type": "collimated", "position": [-50, 19, 50], "axis": [1, 0, 0],
                     "wavelength_nm": 550, "diameter": 0.1, "rays": 1}],
    })
    result = trace(scene)
    # Rod centre (-18,18), radius 2 and impact parameter 1 mm.
    assert result.seg_end[0] == pytest.approx([-18 - 3**0.5, 19, 50])
    assert result.blockers[result.seg_blocker[0]]["role"] == "cage_rod"
