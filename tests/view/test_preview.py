"""Draft analysis must not publish edits or disturb the saved trace."""

from pathlib import Path

import pytest

from optomech.scene import SceneError
from optomech.view import documents, server
from optomech.view.bench.payload import detector_readouts
from optomech.view.bench.profiles import profile
from optomech.view.bench.throughput import throughput
from optomech.view.documents import StaleVersion, _SceneDoc

SCENE = """sources:
  - {name: S, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 1, wavelength_nm: 633, rays: 100, power: 1}
elements:
  - {name: D, type: monitor, position: [50, 0, 0], axis: [1, 0, 0], diameter: 4, direction: forward}
"""
MOVE = {"group": "elements", "name": "D", "changes": {"position": [50, 5, 0]}}
SOURCE = {"group": "sources", "name": "S", "changes": {"position": [0, 5, 0], "power": 2}}


@pytest.fixture
def doc(tmp_path: Path):
    path = tmp_path / "scene.yaml"
    path.write_text(SCENE)
    return _SceneDoc(path, 50, "cpu")


def test_preview_is_temporary_and_matches_save(doc, monkeypatch):
    changed = doc.edit({"op": "edit", **MOVE}, doc.current()["version"])
    version = doc.edit({"op": "undo"}, changed)
    saved = doc.traced_at()
    original = doc.path.read_bytes()
    request = {"op": "save", "entries": [MOVE, SOURCE]}
    with monkeypatch.context() as m:
        m.setattr(documents, "build_payload", lambda *a, **kw: pytest.fail("preview rebuilt report"))
        missed = doc.preview({"op": "save", "entries": [MOVE]}, version)
        assert throughput(missed.scene, missed.res)["rows"][0]["power"] == 0
        draft = doc.preview(request, version)
    assert draft.scene.sources[0].rays == 50
    readings = detector_readouts(draft.scene, draft.res)
    assert readings["launched_power"] == readings["detectors"]["D"]["power"] == 2
    assert profile(draft.scene, draft.res, "D", "S", "forward", "rays")["power"] == pytest.approx(2)
    assert doc.current()["version"] == version
    assert doc.traced_at() is saved and doc.redo and not doc.undo
    assert doc.path.read_bytes() == original
    doc.edit(request, version)
    actual = doc.traced_at()
    assert throughput(draft.scene, draft.res) == throughput(actual.scene, actual.res)


def test_preview_rejects_invalid_and_stale_requests(doc):
    version = doc.current()["version"]
    for request in ({"op": "undo"}, {"op": "save", "entries": []},
                    {"op": "save", "entries": [{**MOVE, "changes": {"axis": [0, 0, 0]}}]}):
        with pytest.raises(SceneError):
            doc.preview(request, version)
    doc.path.write_text("# externally modified\n" + SCENE)
    with pytest.raises(StaleVersion):
        doc.preview({"op": "save", "entries": [MOVE]}, version)
    assert not doc.undo and not doc.redo


def test_moving_field_retains_coherent_interference(tmp_path):
    path = tmp_path / "design.yaml"
    path.write_bytes((Path(__file__).parents[2] / "examples" / "michelson.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    move = {"group": "elements", "name": "M1", "changes": {"position": [200.0003165, 0, 75]}}
    # During motion, defer the profile instead of resampling an interferometer.
    assert doc.preview({"op": "save", "entries": [move]}, version, quick_field=True, moving=True) is None
    draft = doc.preview({"op": "save", "entries": [move]}, version)
    args = (draft.scene, draft.res, "cam", "HeNe", "forward", "field")
    moving = profile(*args, samples=65)
    settled = profile(*args)
    row = throughput(draft.scene, draft.res, "HeNe", model="field", moving=True)["rows"][0]
    assert len(moving["image"]) == 65 and len(settled["image"]) == 181
    assert row["power"] == moving["power"] == settled["wave"]["port_power"]
    assert detector_readouts(draft.scene, draft.res)["detectors"]["cam"]["wave"]["port_power"] == moving["power"]
    assert moving["power"] > 1.9 * moving["ray_power"]


def test_physical_profile_uses_output_window_and_keeps_preview_separate():
    doc = _SceneDoc(Path(__file__).parents[2] / "examples" / "fiber_to_fiber.yaml", None, "cpu")
    version = doc.current()["version"]
    saved = doc.traced_at()
    query = dict(detector="fiber_out", source="fiber_in", model="physical")
    quick = {**query, "field_quality": "fast"}
    saved.scene.physical_field = dict(source="fiber_in", detector="fiber_out", width_mm=12,
                                      output_width_mm=.06, samples=256)
    fast = server._measurement(saved, "profile", quick)
    full = server._measurement(saved, "profile", query)
    assert fast["provisional"] and fast["samples"] == 128
    assert not full.get("provisional") and full["samples"] == 256
    assert full["size_mm"] == [.06, .06] and full["wave"]["coupling"] > 0
    assert server._measurement(saved, "profile", quick) is fast
    assert server._measurement(saved, "profile", {**query, "model": "rays"})["model"] == "rays"
    move = dict(group="elements", name="fiber_out", changes=dict(position=[149.384, .002, 75.002]))
    draft = doc.preview(dict(op="save", entries=[move]), version, draw_rays=True)
    assert server._measurement(draft, "profile", quick)["wave"]["coupling"] < fast["wave"]["coupling"]
    assert server._measurement(saved, "profile", query) is full


def test_field_preview_isolated_from_saved_trace_and_full_profile(tmp_path):
    path = tmp_path / "design.yaml"
    path.write_text(SCENE.replace("collimated", "gaussian").replace("diameter: 1", "waist_diameter: 1")
                    .replace("rays: 100", "rays: 1200"))
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    saved = doc.traced_at()
    query = {"detector": "D"}
    full = server._measurement(saved, "profile", query)
    fast = server._measurement(saved, "profile", {**query, "field_quality": "fast"})
    assert len(fast["image"]) == 91 and fast["provisional"] and fast["ray_limit"] is None
    assert len(full["image"]) == 181 and "provisional" not in full
    assert server._measurement(saved, "profile", query) is full
    request = {"op": "save", "entries": [{**MOVE, "changes": {"position": [51, 0, 0]}}]}
    draft = doc.preview(request, version, quick_field=True, moving=True)
    quick = server._measurement(draft, "profile", {**query, "field_quality": "quick"})
    assert len(quick["image"]) == 65 and quick["provisional"]
    assert quick["ray_limit"] == draft.scene.sources[0].rays == 900
    assert saved.scene.sources[0].rays == 1200 and doc.current()["version"] == version
    drawing = doc.preview(request, version, draw_rays=True)
    assert drawing.scene.sources[0].rays == 1200
    assert doc.preview(request, version, quick_field=True, moving=True) is drawing


def test_draft_drawing_resamples_each_beam_and_preserves_explicit_launches(doc):
    doc.path.write_text(SCENE.replace("elements:", """  - name: explicit
    type: rays
    position: [0, 0, 0]
    axis: [1, 0, 0]
    wavelength_nm: 532
    launch:
      - {direction: [0, 0, 1]}
      - {direction: [0.1, 0, 1]}
elements:"""))
    version = doc.current()["version"]
    request = {"op": "save", "entries": [MOVE]}
    for budget in (1, 12, 128):
        draft = doc.preview(request, version, draw_rays=True, ray_budget=budget)
        count = min(budget, 50)
        assert draft.res.chief_ray_ids == {"S": 0, "explicit": count}
        assert draft.res.rays_launched == count + 2
        assert draft.res.ghost_order == 0
        assert set(draft.res.seg_ray) == set(range(count + 2))
    assert doc.traced_at().res.rays_launched == 52
    with pytest.raises(SceneError):
        doc.preview(request, version, ray_budget=2)


def test_settled_drawing_matches_saved_ray_paths(tmp_path):
    path = tmp_path / "drawing.yaml"
    path.write_text("fresnel: {ghost_order: 2}\n" + SCENE.replace("rays: 100", "rays: 300, diffraction: true").replace(
        "elements:", "elements:\n  - {name: L, part: LA1509-A, position: [20, 0, 0], yaw_deg: 0}"))
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    request = {"op": "save", "entries": [MOVE]}
    fast = doc.preview(request, version, draw_rays=True, ray_budget=16)
    assert fast.res.rays_launched == 200 and fast.res.seg_ray.size > 0
    settled = doc.preview(request, version, draw_rays=True)
    assert settled.res.rays_launched == 300 and settled.res.ghost_segments
    doc.edit(request, version)
    saved = doc.traced_at().res
    assert settled.res.ghost_order == saved.ghost_order
    assert settled.res.seg_end == pytest.approx(saved.seg_end)
    assert settled.res.ghost_segments["end"] == pytest.approx(saved.ghost_segments["end"])


@pytest.mark.parametrize("wave", [False, True])
def test_quick_compass_preview_preserves_saved_trace(tmp_path, wave):
    import numpy as np

    path = tmp_path / "preview.yaml"
    path.write_text(SCENE.replace("rays: 100", "rays: 300, diffraction: true" if wave else "rays: 300"))
    document = _SceneDoc(path, None, "cpu")
    version = document.current()["version"]
    preview = document.preview({"op": "save", "entries": [MOVE]}, version, draw_rays=True, ray_budget=9)
    assert preview.res.rays_launched == 9
    starts = preview.res.seg_start[preview.res.seg_bounce == 0]
    np.testing.assert_allclose(starts[0], [0, 0, 0])
    angles = np.arange(8) * np.pi / 4
    expected = np.column_stack((np.cos(angles), np.sin(angles))) / 2
    np.testing.assert_allclose(starts[1:, 1:], expected, atol=1e-12)
    assert document.traced_at().res.rays_launched == 300
