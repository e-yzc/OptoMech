"""An earlier candidate in the spatial search and compact ghost recording preserve every path."""

import importlib
from pathlib import Path

import numpy as np

from optomech.engine.trace import trace_many
from optomech.scene import load_scene

tracer = importlib.import_module("optomech.engine.trace")
EXAMPLES = Path(__file__).parents[2] / "examples"


def test_mixed_batch_compact_history_matches_plain_search_and_linked_history(monkeypatch):
    # Different body/surface counts and a launch count that straddles the search runs.
    small = load_scene(EXAMPLES / "achromat.yaml")
    large = load_scene(EXAMPLES / "fiber_confocal.yaml")
    scenes = [small, large, small]
    options = dict(ghost_order=2, ghost_budget=9001)
    draws = trace_many(scenes, **options)
    monkeypatch.setattr(tracer, "INDEX", False)
    linked = trace_many(scenes, **options, record_paths=True, record_power=True)
    for draw, reference in zip(draws, linked, strict=True):
        assert draw.notes == reference.notes
        assert draw.ghost_segments["ray"].size == 9001
        assert draw.surface_clipped == reference.surface_clipped
        assert draw.clipped_power == reference.clipped_power
        assert draw.blockers == reference.blockers
        for key, col in vars(draw).items():
            if key.startswith("seg_"):
                np.testing.assert_array_equal(col, getattr(reference, key), strict=True)
        for key, col in draw.ghost_segments.items():
            np.testing.assert_array_equal(col, reference.ghost_segments[key], strict=True)
        for key in ("detector_hits", "ghost_hits", "reflections"):
            got, expected = getattr(draw, key), getattr(reference, key)
            assert got.keys() == expected.keys()
            for name, hits in got.items():
                assert hits.keys() == expected[name].keys()
                for column, values in hits.items():
                    np.testing.assert_array_equal(values, expected[name][column], strict=True)
