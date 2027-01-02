"""A drawing can precede the report, but must never supply a sampled measurement."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from optomech.view.bench import payload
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
    assert saved["report"]["rays_launched"] == 300 and not saved["ghost_segments"]
    assert bench.opening_drawing() is None


def test_edit_during_solid_check_drops_old_result(bench, monkeypatch):
    started, release = threading.Event(), threading.Event()
    check = payload.collision_check

    def slow(*args):
        started.set()
        assert release.wait(15)
        return check(*args)

    monkeypatch.setattr(payload, "collision_check", slow)
    saved = bench.current(defer_collisions=True)
    assert saved["report"]["collisions"] is None
    assert saved["report"]["mechanics"]["collision_bodies"]["mode"] == "pending"
    assert saved["report"]["detectors"] and saved["editor"]
    with ThreadPoolExecutor() as pool:
        old = pool.submit(bench.checked_payload, saved["version"])
        try:
            assert started.wait(5)
            version = bench.edit(MOVE, saved["version"], defer_collisions=True)
            assert bench.current(defer_collisions=True)["version"] == version
        finally:
            release.set()
        with pytest.raises(StaleVersion):
            old.result()
    pending = bench.current(defer_collisions=True)
    assert pending["report"]["collisions"] is None
    checked = bench.checked_payload(version)
    assert checked["report"]["collisions"] is not None
    assert pending["report"]["collisions"] is None  # previous response stays immutable
    assert checked["report"]["detectors"] is pending["report"]["detectors"]
    assert bench.checked_payload(version) is checked
    assert bench.current()["report"] == checked["report"]


def test_failed_check_does_not_lose_optics_and_can_retry(bench, monkeypatch):
    def fail(*args):
        raise RuntimeError("CAD unavailable")

    saved = bench.current(defer_collisions=True)
    with monkeypatch.context() as patch:
        patch.setattr(payload, "collision_check", fail)
        with pytest.raises(RuntimeError, match="CAD unavailable"):
            bench.checked_payload(saved["version"])
    assert bench.current(defer_collisions=True)["report"] is saved["report"]
    assert bench.current()["report"]["collisions"] is not None


def test_deferred_overlap_matches_synchronous_report_and_inspector(bench):
    bench.path.write_text(bench.path.read_text().replace("[198.371, 0, 75]", "[58, 0, 75]"))
    saved = bench.current(defer_collisions=True)
    checked = bench.checked_payload(saved["version"])
    direct = _SceneDoc(bench.path, None, "cpu").current()
    assert checked["report"]["collisions"] == direct["report"]["collisions"]
    assert checked["report"]["collisions"]
    assert sorted(checked["report"]["diagnostics"]) == sorted(direct["report"]["diagnostics"])
    for item, expected in zip(checked["elements"], direct["elements"]):
        assert sorted(item["diagnostics"]) == sorted(expected["diagnostics"])
    for index, target in checked["diagnostic_targets"].items():
        if target.get("summary") == "Hardware collision":
            assert checked["report"]["diagnostics"][index] in [c["message"] for c in checked["report"]["collisions"]]


def test_preview_cache_distinguishes_visible_layers_and_never_supplies_stale_hits(bench):
    version = bench.current()["version"]
    quick = bench.preview(MOVE, version, draw_rays=True, ray_budget=9)
    direct = bench.preview(MOVE, version, draw_rays=True, include_ghosts=False)
    assert quick.res.rays_launched == 9 and direct.res.rays_launched == 300
    assert direct.res.ghost_order == 0 and not direct.res.ghost_segments
    assert bench.preview(MOVE, version) is direct
    assert bench.preview(MOVE, version, draw_rays=True, include_ghosts=False) is direct
    ghosts = bench.preview(MOVE, version, draw_rays=True, include_ghosts=True)
    assert ghosts.res.ghost_segments and ghosts.res.ghost_order > 0
    assert bench.preview(MOVE, version, draw_rays=True, include_ghosts=True) is ghosts
    np.testing.assert_allclose(direct.res.seg_end, ghosts.res.seg_end, rtol=1e-9, atol=1e-10)
    for detector, hits in direct.res.detector_hits.items():
        for key in ("x", "y", "power"):
            np.testing.assert_allclose(hits[key], ghosts.res.detector_hits[detector][key], rtol=1e-9, atol=1e-10)
    bench.path.write_text(bench.original + "\n# external change\n")
    with pytest.raises(StaleVersion):
        bench.preview(MOVE, version, draw_rays=True)
    bench.release_trace()
    assert bench._drawing is None
