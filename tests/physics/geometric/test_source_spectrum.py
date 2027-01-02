"""Independent lines share a physical emitter and split its launched power."""
import numpy as np
import pytest

from optomech import scene_from_dict, trace
from optomech.scene import SceneError


def bench(lines):
    return {"sources": [dict(name="lamp", type="collimated", diameter=2, power=6, rays=9,
                             body={"size": [10, 5, 5]}, position=[0, 0, 0], axis=[1, 0, 0], wavelength_nm=lines)],
            "elements": [dict(name="screen", type="detector", diameter=10, position=[20, 0, 0], axis=[1, 0, 0])]}


def test_equal_power_lines_at_unobstructed_detector():
    lines = [450, 532, 635]
    scene = scene_from_dict(bench(lines))
    assert sum(s.body is not None for s in scene.sources) == 1
    hits = trace(scene).detector_hits["screen"]
    for line in lines:
        mask = hits["wavelength_nm"] == line
        assert np.count_nonzero(mask) == 9
        assert hits["power"][mask].sum() == pytest.approx(2)


@pytest.mark.parametrize("lines", [[], [500, 500], [500, 0], [500, True], [500, [600]], [500, np.inf]])
def test_bad_wavelength_arrays(lines):
    with pytest.raises(SceneError, match="wavelength_nm"):
        scene_from_dict(bench(lines))
