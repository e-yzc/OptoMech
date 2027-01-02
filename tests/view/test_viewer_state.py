"""What the viewer serves stays that of the scene or step shown: an idle replay poll reads no step file, the session
summary grows with the folder, a note is stored against the scene it was pinned on, a ray is answered from the version
the page shows (or refused), and the drawn rays are sampled before the deduplication of a polarized trace's copies."""

from __future__ import annotations

import multiprocessing
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from optomech.engine.trace import trace
from optomech.scene import scene_from_dict
from optomech.view import recording
from optomech.view import server as viewer
from optomech.view.documents import StaleVersion
from optomech.view.shared import notes


def _record(folder, k: int, tool: str = "get_part", ok: bool = True) -> None:
    """Step k as `recording.call` leaves it: the step file first, then the count in session.json."""
    recording._write(folder / "steps" / f"{k}.json", {"k": k, "tool": tool, "ok": ok, "scene_yaml": None})
    meta = recording._read(folder / "session.json")
    meta["steps"] = k
    recording._write(folder / "session.json", meta)


def test_the_session_summary_reads_only_the_steps_added(tmp_path, monkeypatch):
    folder = tmp_path / "s"
    recording.start(folder, "t", "do it")
    _record(folder, 1, "list_parts")
    _record(folder, 2, "get_part", ok=False)
    s = recording.Session(folder)
    assert s.summary()["calls"] == [{"tool": "list_parts", "ok": True}, {"tool": "get_part", "ok": False}]
    read = []
    step = recording.Session.step
    monkeypatch.setattr(recording.Session, "step", lambda self, k: read.append(k) or step(self, k))
    _record(folder, 3, "trace_scene")
    s.refresh()
    assert s.summary()["calls"][-1] == {"tool": "trace_scene", "ok": True} and read == [3]


def test_an_idle_replay_poll_reads_no_step(tmp_path, monkeypatch):
    folder = tmp_path / "s"
    recording.start(folder, "t", "do it")
    _record(folder, 1)
    doc = viewer._SessionDoc(folder, None, "auto")
    shown = doc.current(1)
    monkeypatch.setattr(recording.Session, "step", lambda self, k: pytest.fail(f"step {k} read on an idle poll"))
    assert doc.current(1, have=shown["version"]) == {"version": shown["version"], "unchanged": True}


def _other_viewer(path, started, finished):
    started.set()
    notes.apply(path, "bench.yaml", {"op": "create", "note": {"text": "second", "anchor": {"element": "D"}}})
    finished.set()


def test_another_viewer_reads_after_the_first_edit_is_published(tmp_path):
    path = tmp_path / "bench.notes.yaml"
    ctx = multiprocessing.get_context("spawn")
    started, finished = ctx.Event(), ctx.Event()
    other = ctx.Process(target=_other_viewer, args=(path, started, finished))
    with notes._exclusive(path):
        old = notes.read(path)
        other.start()
        assert started.wait(30)
        assert not finished.wait(0.3)
        notes._replace(path, "bench.yaml", [{"id": "n1", "text": "first", "anchor": {"element": "D"}}], old)
    other.join(30)
    assert other.exitcode == 0 and finished.is_set()
    assert [(n["id"], n["text"]) for n in notes.read(path)["notes"]] == [("n1", "first"), ("n2", "second")]


def test_session_notes_are_portable_but_never_carried_into_a_different_recording(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = Path("run")
    meta = recording.start(folder, "t", "do it")
    create = {"op": "create", "note": {"text": "pin", "anchor": {"point_mm": [1, 2, 3]}}}
    viewer._edit_notes(viewer._SessionDoc(folder, None, "auto"), create, 0)
    assert notes.read(folder / "session.notes.yaml")["scene"] == "session:" + meta["session_id"]
    moved = folder.rename(tmp_path / "renamed")
    doc = viewer._SessionDoc(moved, None, "auto")
    assert viewer._notes_for(doc, 0)[0]["text"] == "pin"
    other = recording.start(tmp_path / "other", "t", "do it")
    recording._write(moved / "session.json", {**meta, "session_id": other["session_id"]})
    with pytest.raises(notes.NoteError, match="belongs to"):
        viewer._edit_notes(viewer._SessionDoc(moved, None, "auto"), create, 0)


@pytest.mark.parametrize("location", ["relative", "moved", "copied"])
def test_migrate_old_session_notes_on_the_next_edit(tmp_path, monkeypatch, location):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "run"
    meta = recording.start(folder, "t", "do it")
    del meta["session_id"]  # an old recording
    recording._write(folder / "session.json", meta)
    label = "run" if location == "relative" else str(folder)
    notes.write(folder / "session.notes.yaml", label, [{"id": "n4", "text": "old", "anchor": {"element": "D"},
                                                       "step": 0}])
    dest = tmp_path / "elsewhere"
    dest.mkdir()
    monkeypatch.chdir(dest)
    if location != "relative":
        folder = folder.rename(dest / "run")
    if location == "copied":
        Path(label).mkdir()  # ambiguous: another folder still exists under the recorded name
    doc = viewer._SessionDoc(folder, None, "auto")
    if location == "copied":
        with pytest.raises(notes.NoteError, match="belongs to"):
            viewer._notes_for(doc, 0)
        return
    assert viewer._notes_for(doc, 0)[0]["text"] == "old"
    viewer._edit_notes(doc, {"op": "create", "note": {"text": "new", "anchor": {"point_mm": [0, 0, 0]}}}, 0)
    assert notes.read(doc.notes_path)["scene"].startswith("session:legacy-")
    _record(folder, 1)
    recording.finish(folder, "done")
    assert [n["text"] for n in viewer._notes_for(doc, 0)] == ["old", "new"]


_BENCH = {"sources": [{"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 1,
                       "wavelength_nm": 633, "rays": 3}],
          "elements": [{"name": "D", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0], "diameter": 5}]}


def test_a_note_is_stored_against_the_scene_it_was_pinned_on(tmp_path):
    scene_file = tmp_path / "bench.yaml"
    scene_file.write_text(yaml.safe_dump(_BENCH))
    doc = viewer._SceneDoc(scene_file, None, "auto")
    pinned = doc.current()["version"]
    note = {"text": "here", "anchor": {"element": "D", "at_mm": [50, 0, 3]}}
    time.sleep(0.02)
    moved = {**_BENCH, "elements": [{**_BENCH["elements"][0], "position": [80, 0, 0]}]}
    scene_file.write_text(yaml.safe_dump(moved))
    with pytest.raises(notes.NoteError, match="changed after this note was pinned"):
        viewer._edit_notes(doc, {"op": "create", "note": dict(note)}, None, pinned)
    stored = viewer._edit_notes(doc, {"op": "create", "note": dict(note)}, None, doc.current()["version"])
    edit = {"op": "update", "note": {"id": stored["id"], "revision": stored["revision"], "text": "there"}}
    with pytest.raises(StaleVersion):
        viewer._edit_notes(doc, edit, None, pinned)
    viewer._edit_notes(doc, edit, None, doc.current()["version"])
    assert notes.read(doc.notes_path)["notes"][0]["text"] == "there"


def test_a_ray_is_answered_from_the_version_shown_never_from_a_newer_file(tmp_path):
    scene_file = tmp_path / "bench.yaml"
    scene_file.write_text(yaml.safe_dump(_BENCH))
    doc = viewer._SceneDoc(scene_file, None, "auto")
    shown = doc.current()["version"]
    length = lambda t: viewer.ray_path(t.scene, t.res, 0)["segments"][0]["length_mm"]
    time.sleep(0.02)
    scene_file.write_text(yaml.safe_dump({**_BENCH, "elements": [{**_BENCH["elements"][0], "position": [80, 0, 0]}]}))
    assert length(doc.traced_at(None, shown)) == pytest.approx(50)  # the file changed, the page still shows `shown`
    newer = doc.current()["version"]
    with pytest.raises(StaleVersion, match="scene changed"):
        doc.traced_at(None, shown)
    with pytest.raises(StaleVersion):
        viewer._notes_for(doc, None, shown)
    assert length(doc.traced_at(None, newer)) == pytest.approx(80)
    time.sleep(0.02)
    scene_file.write_text("sources: [")  # a version that cannot be traced: the page keeps drawing `newer`
    assert "error" in doc.current() and length(doc.traced_at(None, newer)) == pytest.approx(80)


def test_a_step_keeps_its_version_while_steps_are_added_not_once_another_session_starts(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "do it")
    _record(folder, 1)
    recording._write(folder / "steps" / "2.json", {"k": 2, "tool": "check_scene", "ok": True,
                                                   "scene_yaml": yaml.safe_dump(_BENCH)})
    recording._write(folder / "session.json", recording._read(folder / "session.json") | {"steps": 2})
    doc = viewer._SessionDoc(folder, None, "auto")
    shown = doc.current(2)["version"]
    traced = doc.traced_at(2, shown)
    viewer._edit_notes(doc, {"op": "create", "note": {"text": "no bench", "anchor": {"point_mm": [0, 0, 0]}}}, 1)
    assert [n["here"] for n in viewer._notes_for(doc, 1, doc.current(1)["version"])] == [True]  # a step without a bench
    time.sleep(0.02)
    _record(folder, 3)  # the session grows: step 2's bench is the same
    assert doc.traced_at(2, shown) is traced
    with pytest.raises(StaleVersion):
        doc.traced_at(1, shown)  # another step's version
    time.sleep(0.02)
    recording._write(folder / "session.json", recording._read(folder / "session.json") | {"started": "later"})
    with pytest.raises(StaleVersion, match="session changed"):
        doc.traced_at(2, shown)


def test_a_late_step_invalidates_the_version_of_its_fallback_bench(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "do it")
    recording._write(folder / "steps" / "1.json", {"k": 1, "scene_yaml": yaml.safe_dump(_BENCH)})
    _record(folder, 3)  # step 2 has not arrived
    doc = viewer._SessionDoc(folder, None, "auto")
    fallback = doc.current(3)
    assert fallback["session"]["bench_step"] == 1
    shown = fallback["version"]
    moved = {**_BENCH, "elements": [{**_BENCH["elements"][0], "position": [80, 0, 0]}]}
    recording._write(folder / "steps" / "2.json", {"k": 2, "scene_yaml": yaml.safe_dump(moved)})
    with pytest.raises(StaleVersion):
        doc.traced_at(3, shown)
    with pytest.raises(notes.NoteError):
        viewer._edit_notes(doc, {"op": "create", "note": {"anchor": {"element": "D"}}}, 3, shown)
    newer = doc.current(3, have=shown)
    assert newer["version"] != shown and newer["session"]["bench_step"] == 2
    assert newer["bench_version"] != fallback["bench_version"]
    assert doc.traced_at(3, newer["version"]).frames["D"][0] == [80, 0, 0]


def test_a_late_tool_result_refreshes_the_timeline_without_invalidating_the_trace(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "do it")
    recording._write(folder / "steps" / "1.json", {"k": 1, "scene_yaml": yaml.safe_dump(_BENCH)})
    recording._write(folder / "session.json", recording._read(folder / "session.json") | {"steps": 2})
    doc = viewer._SessionDoc(folder, None, "auto")
    before = doc.current(2)
    assert before["session"]["result"] is None
    traced = doc.traced_at(2, before["version"])
    recording._write(folder / "steps" / "2.json", {"k": 2, "tool": "get_part", "ok": True, "result": "part"})
    after = doc.current(2, have=before["version"])
    assert after["version"] != before["version"] and after["session"]["result"] == "part"
    assert after["bench_version"] == before["bench_version"]
    assert after["session"]["calls"][1] == {"tool": "get_part", "ok": True}
    assert doc.traced_at(2, before["version"]) is traced
    assert doc.current(2, have=after["version"])["unchanged"]


def test_a_polarized_copy_is_drawn_once_and_an_unpolarized_trace_has_none():
    polarized = {**_BENCH, "sources": [{**_BENCH["sources"][0], "polarization": "unpolarized"}]}
    for raw, copies in ((polarized, True), (_BENCH, False)):
        scene = scene_from_dict(yaml.safe_load(yaml.safe_dump(raw)))
        res = trace(scene)
        assert (res.seg_field.shape[0] > 0) == copies
        p = viewer.build_payload(scene, res, raw=raw)
        rows = [tuple(i) + tuple(s) for i, s in zip(p["seg_info"], p["segments"], strict=True)]
        assert len(rows) == len(set(rows)) == np.unique(res.seg_ray).size  # one segment per ray, each once
