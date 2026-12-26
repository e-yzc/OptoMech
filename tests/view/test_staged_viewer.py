"""A drawing can precede the report, but must never supply a sampled measurement."""

import json
from pathlib import Path

import numpy as np
import pytest

from optomech.view import payload
from optomech.view.documents import StaleVersion, _SceneDoc

MOVE = {"op": "save", "entries": [{"group": "elements", "name": "L1", "changes": {"position": [51, 0, 75]}}]}


@pytest.fixture
def bench(tmp_path):
    path = tmp_path / "test.yaml"
    path.write_bytes((Path(__file__).parents[2] / "examples/beam_expander.yaml").read_bytes())
    return _SceneDoc(path, None, "cpu")


def test_first_frame_cannot_publish_sampled_results(bench, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(payload, "summarize", lambda *a, **k: pytest.fail("report ran before opening drawing"))
        first = bench.opening_drawing()
    assert first["opening"] and first["report"]["pending"]
    assert first["report"]["collisions"] is None
    assert not first["ghost_segments"] and len(first["rays"]) == 9
    json.dumps(first, allow_nan=False)
    assert bench.traced is None and bench.version is None
    saved = bench.current()
    assert saved["version"] == first["version"]
    assert saved["report"]["rays_launched"] == 300 and saved["ghost_segments"]
    assert bench.opening_drawing() is None


def test_preview_cache_distinguishes_visible_layers_and_never_supplies_stale_hits(bench):
    version = bench.current()["version"]
    quick = bench.preview(MOVE, version, draw_rays=True, ray_budget=9)
    direct = bench.preview(MOVE, version, draw_rays=True, include_ghosts=False)
    assert quick.res.rays_launched == 9 and direct.res.rays_launched == 300
    assert direct.res.ghost_order == 0 and not direct.res.ghost_segments
    assert bench.preview(MOVE, version) is direct
    assert bench.preview(MOVE, version, draw_rays=True, include_ghosts=False) is direct
    ghosts = bench.preview(MOVE, version, draw_rays=True)
    assert ghosts.res.ghost_segments and ghosts.res.ghost_order > 0
    assert bench.preview(MOVE, version, draw_rays=True) is ghosts
    np.testing.assert_allclose(direct.res.seg_end, ghosts.res.seg_end, rtol=1e-9, atol=1e-10)
    for detector, hits in direct.res.detector_hits.items():
        for key in ("x", "y", "power"):
            np.testing.assert_allclose(hits[key], ghosts.res.detector_hits[detector][key], rtol=1e-9, atol=1e-10)
    bench.path.write_text(bench.original + "\n# external change\n")
    with pytest.raises(StaleVersion):
        bench.preview(MOVE, version, draw_rays=True)
    bench.release_trace()
    assert bench._drawing is None
