"""Recorded agent sessions (optomech.view.recording): each call runs the MCP tool and is kept with the bench it
looked at, paths stay inside the folder, and the viewer shows the bench as it stood at each step."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from physics_bench import EXAMPLE

from optomech import mcp_server
from optomech.scene import scene_from_dict
from optomech.view import recording
from optomech.view import server as viewer

ROOT = EXAMPLE.parents[1]


def test_calls_are_recorded_with_their_bench(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "expand the beam", scene=EXAMPLE, agent="test")
    assert (folder / EXAMPLE.name).read_text() == EXAMPLE.read_text()
    ok, got = recording.call(folder, "check_scene", {"scene_path": EXAMPLE.name}, "checking")
    assert ok and got == mcp_server.check_scene(scene_path=str(EXAMPLE))
    ok, got = recording.call(folder, "get_part", {"part_number": "NOPE"}, "a typo")
    assert not ok and "unknown part 'NOPE'" in got
    ok, got = recording.call(folder, "get_part", {"nope": 1}, "a wrong argument")
    assert not ok and "nope" in got
    step = json.loads((folder / "steps" / "1.json").read_text())
    assert step["say"] == "checking" and step["scene_yaml"] == EXAMPLE.read_text()
    assert json.loads((folder / "steps" / "2.json").read_text())["scene_yaml"] is None
    s = recording.Session(folder)
    assert s.count == 3 and [c["ok"] for c in s.summary()["calls"]] == [True, False, False]
    assert s.bench_at(3)[0] == 1 and s.bench_at(0)[0] == 0
    # A scene the tool refuses is kept as the step's bench: what the agent tried stays to be seen.
    (folder / "broken.yaml").write_text("sources: []\nelements: [{name: L1, part: NOPE}]\n")
    ok, _ = recording.call(folder, "trace_scene", {"scene_path": "broken.yaml"}, "trying")
    assert not ok and s.bench_at(4) == (4, (folder / "broken.yaml").read_text())
    recording.finish(folder, "done")
    with pytest.raises(recording.RecordingError, match="finished"):
        recording.call(folder, "scene_guide", {}, "too late")


def test_paths_stay_inside_the_folder(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "x")
    for value in ("/etc/hosts", "../outside.yaml"):
        with pytest.raises(recording.RecordingError, match="outside the session folder"):
            recording.call(folder, "check_scene", {"scene_path": value}, "x")
    with pytest.raises(recording.RecordingError, match="unknown tool 'view_scene'"):
        recording.call(folder, "view_scene", {"scene_path": "x.yaml"}, "x")
    with pytest.raises(recording.RecordingError, match="already holds a session"):
        recording.start(folder, "t", "x")


def test_tools_text_names_every_offered_tool():
    text = recording.tools_text()
    assert all(f"## {name}(" in text for name in recording.TOOLS)


@pytest.mark.parametrize("tool, key, output", [
    ("save_scene", "path", "session.notes.yaml"), ("optimize_scene", "output_path", "session.notes.yaml"),
    ("save_scene", "path", "steps/extra.yaml"), ("beam_profile", "png_path", "steps/diagram.png"),
    ("save_scene", "path", "session.json"), ("save_scene", "path", "alias.yaml"),
    ("save_scene", "path", "hardlink.yaml"),
])
def test_tool_outputs_respect_recording_files(tmp_path, tool, key, output):
    recording.start(tmp_path, "t", "x")
    notes = tmp_path / "session.notes.yaml"
    notes.write_text("original notes")
    (tmp_path / "alias.yaml").symlink_to(notes)
    (tmp_path / "hardlink.yaml").hardlink_to(notes)
    with pytest.raises(recording.RecordingError, match="reserved|link"):
        recording.call(tmp_path, tool, {"scene_yaml": EXAMPLE.read_text(), key: output}, "saving")
    assert notes.read_text() == "original notes"
    assert not list((tmp_path / "steps").iterdir())
    assert recording.Session(tmp_path).count == 0


def test_replay_honours_the_explicit_memory_override(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from optomech import cli
    from optomech.scene import build

    folder = tmp_path / "demo"
    recording.start(folder, "t", "x", scene=EXAMPLE)
    monkeypatch.setattr(build, "TRACE_BYTES_MAX", 1e5)
    docs = []
    cls = viewer._SessionDoc

    def capture(*args, **kwargs):
        docs.append(cls(*args, **kwargs))
        return docs[-1]

    monkeypatch.setattr(viewer, "_SessionDoc", capture)
    monkeypatch.setattr(viewer, "_LoopbackServer", Mock(return_value=Mock(server_address=("127.0.0.1", 0))))
    args = ["view", "--session", str(folder), "--rays", "20"]
    assert cli.main(args) == 0
    assert "--allow-large" in docs[-1].current()["error"]
    assert cli.main([*args, "--allow-large"]) == 0
    assert docs[-1].current()["report"]["rays_launched"] == 20


def test_session_document_shows_the_bench_of_each_step(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "build it")
    recording.call(folder, "list_parts", {"kind": "breadboard"}, "looking for a board")
    shutil.copy(EXAMPLE, folder / "bench.yaml")
    recording.call(folder, "check_scene", {"scene_path": "bench.yaml"}, "checking my scene")
    doc = viewer._SessionDoc(folder, None, "auto")
    first = doc.current(1)
    assert first["session"]["call"]["tool"] == "list_parts" and "no bench yet" in first["error"]
    last = doc.current()
    assert last["session"]["step"] == 2 and last["session"]["bench_step"] == 2 and "error" not in last
    assert {e["name"] for e in last["elements"]} >= {"L1", "L2"}
    note = viewer._edit_notes(doc, {"op": "create", "note": {"text": "here", "anchor": {"point_mm": [0, 0, 0]}}}, 2)
    assert note["step"] == 2 and (folder / "session.notes.yaml").exists()


def test_returned_paths_are_relative_to_the_folder(tmp_path):
    folder = tmp_path / "s"
    recording.start(folder, "t", "x")
    ok, got = recording.call(folder, "save_scene", {"scene_yaml": EXAMPLE.read_text(), "path": "out/a.yaml"}, "saving")
    assert ok and got["saved"] == "out/a.yaml" and (folder / "out" / "a.yaml").exists()
    ok, got = recording.call(folder, "check_scene", {"scene_path": "missing.yaml"}, "a file that is not there")
    assert not ok and "missing.yaml" in got
    ok, _ = recording.call(folder, "check_scene", {"scene_path": str(folder / "out" / "a.yaml")}, "by its full path")
    assert ok
    for step in (folder / "steps").glob("*.json"):
        assert str(tmp_path.resolve()) not in step.read_text()  # the arguments as well as the results
    home = str(Path.home())
    assert recording.relative({"file": home + "/.cache/x.step"}, folder)["file"].startswith(("~", "<vendor cache>"))


SESSIONS = sorted(p.parent for p in (EXAMPLE.parent / "sessions").glob("*/session.json"))


@pytest.mark.parametrize("folder", SESSIONS, ids=[p.name for p in SESSIONS])
def test_stored_sessions_are_portable_and_their_benches_build(folder):
    """The demos in examples/sessions name no path of the machine they were recorded on, and every bench a call
    worked on still builds: a change to the scene format that breaks them shows here."""
    for path in [folder / "session.json", *(folder / "steps").glob("*.json")]:
        text = path.read_text(encoding="utf-8")
        assert str(ROOT) not in text and "/Users/" not in text, path
        # These three recorded benches use unpriced vendor parts. Totals can survive in free text.
        if folder.name in {"confocal_camera_arm", "fiber_coupling", "michelson_dark"}:
            assert not re.search(r"(?i)(?:\$|\bUSD)\s*\d|\d\s*USD\b|list price from", text), path
        step = json.loads(text)
        if step.get("scene_yaml") and step.get("ok", True):
            scene_from_dict(yaml.safe_load(step["scene_yaml"]))


@pytest.mark.parametrize("name", [EXAMPLE.name, "session.json", "steps/0.json", "steps/1.json"])
def test_start_preserves_existing_destinations(tmp_path, name):
    folder = tmp_path / "recording"
    saved = folder / name
    saved.parent.mkdir(parents=True)
    saved.write_text("keep me")
    with pytest.raises(recording.RecordingError, match="already|exists"):
        recording.start(folder, "t", "x", scene=EXAMPLE)
    assert saved.read_text() == "keep me"
    assert [p for p in folder.rglob("*") if p.is_file()] == [saved]


def test_start_refuses_a_dangling_scene_link(tmp_path):
    folder = tmp_path / "recording"
    folder.mkdir()
    destination = tmp_path / "outside.yaml"
    (folder / EXAMPLE.name).symlink_to(destination)
    with pytest.raises(recording.RecordingError, match="already|exists"):
        recording.start(folder, "t", "x", scene=EXAMPLE)
    assert not destination.exists()


def test_session_writes_leave_unrelated_temporary_files_alone(tmp_path):
    saved = tmp_path / "session.tmp"
    saved.write_text("keep me")
    recording.start(tmp_path, "t", "x")
    recording.finish(tmp_path, "done")
    assert saved.read_text() == "keep me"


def test_recorded_steps_are_never_replaced(tmp_path):
    recording.start(tmp_path, "t", "x")
    step = tmp_path / "steps/1.json"
    step.write_text("keep me")
    with pytest.raises(recording.RecordingError, match="already exists"):
        recording.call(tmp_path, "save_scene", {"scene_yaml": EXAMPLE.read_text(), "path": "output.yaml"}, "saving")
    assert not (tmp_path / "output.yaml").exists()
    assert step.read_text() == "keep me"
    assert recording.Session(tmp_path).count == 0


def test_video_frames_cannot_replace_a_recording(tmp_path, monkeypatch):
    # A recording can itself live at the old predictable frame path. A render that fails
    # after starting must clean up only the frames it created.
    import importlib.util

    spec = importlib.util.spec_from_file_location("session_video", ROOT / "scripts/docs/session_video.py")
    assert spec and spec.loader
    video = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(video)
    folder = tmp_path / ".cache/session_video/demo"
    recording.start(folder, "t", "x", scene=EXAMPLE)
    monkeypatch.setattr(video, "ROOT", tmp_path)
    monkeypatch.setattr(video.shutil, "which", lambda name: name)
    frames = []

    def stop(path, *args):
        frames.append(path.parent)
        path.write_text("frame")
        raise RuntimeError("render interrupted")

    monkeypatch.setattr(video, "card", stop)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="render interrupted"):
            video.main([str(folder)])
        assert (folder / EXAMPLE.name).read_text() == EXAMPLE.read_text()
        assert recording.Session(folder).bench_at(0) == (0, EXAMPLE.read_text())
        assert not frames[-1].exists()
    assert frames[0] != frames[1]
