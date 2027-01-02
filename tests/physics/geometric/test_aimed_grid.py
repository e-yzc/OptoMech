"""A target-plane grid retains launch identities across wavelength and placement changes."""

import numpy as np
import pytest

from optomech import SceneError, aimed_grid, prepare_scene


def test_aimed_grid_moving_stop():
    source = aimed_grid("beam", [[-1, 0, 0], [2, 0, 0]], "stop", [[0, 0], [0.5, 0]], [530, 550],
                        field_ids=["left", "right"], pupil_ids=["centre", "rim"])
    scene = dict(sources=[source], elements=[
        dict(name="stop", type="monitor", position=[0, 0, 10], axis=[0, 0, 1], diameter=3),
        dict(name="camera", type="detector", position=[0, 0, 20], axis=[0, 0, 1], diameter=14),
    ])
    design = prepare_scene(scene)
    for z in (10, 15):
        trial = design.evaluate({"stop.z": z})
        assert trial.audit_aim("beam").valid.all()
        hits = trial.hits("camera")
        assert hits.field_ids.tolist() == ["left", "left", "right", "right"]
        assert hits.pupil_ids.tolist() == ["centre", "rim"] * 2
        assert hits.chief.tolist() == [True, False] * 2
        # Straight propagation through the monitor to the camera.
        origin = np.array([-1, -1, 2, 2])
        target = np.array([0, 0.5, 0, 0.5])
        np.testing.assert_allclose(hits.world[:, 0], origin + (target - origin) * 20 / z, atol=1e-12)


@pytest.mark.parametrize("origins, xy", [([[0, 1]], [[0, 0]]), ([[0, 0, 0]], [0, 0])])
def test_aimed_grid_requires_explicit_fields_and_pupils(origins, xy):
    with pytest.raises(SceneError, match="aimed_grid"):
        aimed_grid("beam", origins, "stop", xy, 530)
