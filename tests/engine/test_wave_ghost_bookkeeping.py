"""Wave neighbours follow direct light. Ghosts keep the requested history independently."""

from pathlib import Path

import numpy as np
import pytest

from optomech._native import native
from optomech.engine.trace import trace
from optomech.scene import load_scene


def test_focus_neighbours_are_local_to_a_scene_and_use_the_first_match():
    # Two scenes using the same launch ID. The first scene has two main rows
    # with the same key, two matches for role 1, and another path missing role 4.
    ent_geo = np.repeat([0, 1], 5)
    ent_role = np.tile(np.arange(5), 2)
    ent = np.array([0, 0, 0, 0, 5, 1, 1, 2, 3, 4, 6, 7, 8, 9, 1, 2, 3, 0])
    path = np.full(len(ent), 42)
    path[[2, 14, 15, 16]] = 23
    order = np.zeros(len(ent), dtype=np.int64)
    order[3] = 1
    t = np.ones(len(ent))
    t[-1] = np.inf
    main, nbr, found = native.focus_neighbours(t, np.zeros_like(path), path, ent, ent_geo, ent_role, order)
    assert main.tolist() == [0, 1, 2, 4]
    assert found.tolist() == [True, True, False, True]
    assert nbr.tolist() == [[5, 7, 8, 9], [5, 7, 8, 9], [14, 15, 16, -1], [10, 11, 12, 13]]


@pytest.mark.parametrize("paths,power", [(False, False), (False, True), (True, False), (True, True)])
def test_optional_ghost_columns_match_full_history(paths, power):
    scene = load_scene(Path(__file__).parents[2] / "examples" / "fiber_confocal.yaml")
    kwargs = dict(ghost_order=2, ghost_budget=3000)
    full = trace(scene, **kwargs, record_paths=True, record_power=True)
    result = trace(scene, **kwargs, record_paths=paths, record_power=power)
    assert result.notes == full.notes and any("ghost rays stopped" in note for note in result.notes)
    assert result.ghost_segments["ray"].size == 3000
    assert ("power" in result.ghost_segments) == (power or paths)
    assert ("parent" in result.ghost_segments) == paths
    for key, values in result.ghost_segments.items():
        np.testing.assert_array_equal(values, full.ghost_segments[key], strict=True)
    assert result.clipped_power == full.clipped_power
    for name, hits in result.detector_hits.items():
        for key, values in hits.items():
            np.testing.assert_array_equal(values, full.detector_hits[name][key], strict=True)
