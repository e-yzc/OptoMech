"""One workbench serves several independent scene documents."""

import json
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

import pytest

from optomech.cli import main
from optomech.scene import SceneError
from optomech.view import server
from optomech.view.workspace import Workspace


@pytest.mark.parametrize("command", ["gui", "view"])
def test_busy_viewer_port(command, tmp_path, capsys):
    scene = Path(__file__).resolve().parents[2] / "examples/beam_expander.yaml"
    args = ["--workspace", str(tmp_path), "--no-browser"] if command == "gui" else [str(scene)]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = str(listener.getsockname()[1])
        assert main([command, *args, "--port", port]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert port in error and "--port 0" in error


@pytest.mark.parametrize("name", ["../escape", "/tmp/a", ".hidden", "scene.notes", "a/b", "a\\b", ""])
def test_invalid_design_names(tmp_path, name):
    library = Workspace(tmp_path)
    with pytest.raises(SceneError):
        library.create({"name": name})
    assert not list(tmp_path.iterdir())


def test_library_does_not_overwrite_or_follow_symlinks(tmp_path):
    library = Workspace(tmp_path)
    library.create({"name": "First"})
    (tmp_path / "First.notes.yaml").write_text("notes: []")
    (tmp_path / "link.yaml").symlink_to(tmp_path / "First.yaml")
    assert [d["file"] for d in library.listing()["designs"]] == ["First.yaml"]
    with pytest.raises(SceneError):
        library.document("link.yaml")
    with pytest.raises(SceneError):
        library.create({"name": "first"})
    with pytest.raises(SceneError):
        library.create({"name": "Bad", "yaml": "sources: ["})
    assert not (tmp_path / "Bad.yaml").exists()


def test_one_server_two_designs(tmp_path):
    port, ready = [], threading.Event()
    threading.Thread(target=server.serve, args=(None,), kwargs={"workspace": tmp_path, "port": 0,
                     "on_port": port.append, "on_ready": ready.set}, daemon=True).start()
    assert ready.wait(10)
    base = f"http://127.0.0.1:{port[0]}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def api(route, data=None):
        req = urllib.request.Request(base + route, data=json.dumps(data).encode() if data else None,
                                     headers={"Content-Type": "application/json", "Origin": base})
        with client.open(req, timeout=60) as response:
            return json.load(response)

    with client.open(base + "/") as home:
        assert b"Start a design" in home.read()
    a = api("/api/designs", {"name": "Bench #1", "wavelength": 532})["file"]
    b = api("/api/designs", {"name": "Focus", "template": "focus"})["file"]
    assert len(api("/api/designs")["designs"]) == 2
    first, second = ("/design/" + quote(name) + "/api/" for name in (a, b))
    blank = api(first + "scene")
    assert blank["sources"][0]["wavelength_nm"] == 532 and not blank["elements"]
    focus = api(second + "scene")
    assert "Camera" in focus["report"]["detectors"]
    assert not api(first + "throughput")["rows"]
    camera = api(second + "throughput?reference=Camera&version=" + focus["version"])["rows"][0]
    assert camera["name"] == "Camera" and camera["throughput"] == pytest.approx(1)
    draft = api(second + "preview?version=" + focus["version"], {
        "entries": [{"group": "elements", "name": "Camera", "changes": {"position": [200, 50, 75]}}],
        "profile": {"detector": "Camera", "model": "rays"}, "throughput": {}, "moving": True})
    assert draft["profile"]["position"] == [200, 50, 75]
    assert draft["profile"]["power"] == draft["throughput"]["rows"][0]["power"] == 0
    miss = api(second + "preview?version=" + focus["version"], {
        "entries": [{"group": "elements", "name": "Camera", "changes": {"position": [200, 50, 75]}}],
        "ray_quality": "full"})["readouts"]
    assert miss["detectors"]["Camera"]["power"] == 0
    assert "centroid_mm" not in miss["detectors"]["Camera"]
    assert not miss["spots"].get("Camera", {}).get("x")
    for quality, count in [("quick", 24), ("medium", 120), ("full", 300)]:
        body = {"entries": [{"group": "sources", "name": "Laser", "changes": {"position": [0, 1, 75]}}],
                "ray_quality": quality}
        drawing = api(second + "preview?version=" + focus["version"], body)
        assert drawing["rays_launched"] == count
        readings = drawing["readouts"]
        assert readings["launched_power"] == 1
        assert readings["detectors"]["Camera"]["power"] > 0
        assert readings["detectors"]["Camera"]["rms_radius_mm"] > 0
        assert readings["spots"]["Camera"]["x"]
        assert drawing["schematic_rays"][0][:3] == drawing["segments"][0][:3] == [0, 1, 75]
    picked = api(second + "preview?version=" + focus["version"], {**body, "ray_id": 0})
    assert picked["segments"][0]["from_mm"] == [0, 1, 75]
    add = {"op": "add", "part": "LA1509-A", "name": "L", "position": [40, 0, 75], "yaw_deg": 0}
    version = api(first + "edit?version=" + blank["version"], add)["version"]
    with pytest.raises(urllib.error.HTTPError) as stale:
        api(first + "throughput?version=" + blank["version"])
    assert stale.value.code == 409
    assert api(first + "scene")["elements"][0]["name"] == "L"
    assert api(second + "scene")["version"] == focus["version"]
    assert not api(second + "scene")["editor"]["undo"]
    original = (tmp_path / b).read_bytes()
    assert {part["vendor"] for part in api(second + "mount-parts")} >= {"Generic", "Thorlabs"}
    proposal = api(second + "mounts?version=" + focus["version"], {"names": None, "entries": []})
    assert {item["name"] for item in proposal["items"] if item["mount"]} == {"L1", "Camera"}
    assert proposal["board"]["part"] == proposal["table"]["part"]
    assert {shape["owner"] for shape in proposal["shapes"] if shape["role"] == "post"} == {"L1", "Camera"}
    assert not proposal["collisions"]
    assert (tmp_path / b).read_bytes() == original
    request = {"op": "mounts", "table": proposal["table"],
               "items": [{"name": row["name"], "mount": row["mount"], "locks": []} for row in proposal["items"]]}
    mounted = api(second + "edit?version=" + focus["version"], request)["version"]
    assert api(second + "scene")["version"] == mounted
    with pytest.raises(urllib.error.HTTPError) as stale_plan:
        api(second + "mounts?version=" + focus["version"], {"names": ["L1"]})
    assert stale_plan.value.code == 409
    moved = {"entries": [{"group": "elements", "name": "L1", "changes": {"position": [50, 0, 85]}}]}
    for quality in ("quick", "full"):
        layout = api(second + "preview?version=" + mounted, {**moved, "ray_quality": quality})["hardware"]
        assert layout["assemblies"]["L1"]["beam_height_mm"] == 85
    assert layout["assemblies"]["L1"]["reachable"]
    assert layout["updates"]["items"][0]["mount"] != proposal["items"][0]["mount"]
    api(second + "edit?version=" + mounted, {"op": "undo"})
    assert (tmp_path / b).read_bytes() == original
    api(first + "edit?version=" + version, {"op": "undo"})
    assert not api(first + "scene")["elements"]
    assert api(first + "notes")["file"] != api(second + "notes")["file"]
    with pytest.raises(urllib.error.HTTPError) as denied:
        api("/design/..%2Fescape.yaml/api/scene")
    assert denied.value.code == 400
    raw = "# initial comment\n" + (tmp_path / a).read_text()
    imported = api("/api/designs", {"name": "Copy", "yaml": raw})["file"]
    assert (tmp_path / imported).read_text() == raw


def test_reopen_after_trace_eviction_preserves_undo(tmp_path):
    library = Workspace(tmp_path)
    filename = library.create({"name": "Saved"})["file"]
    doc = library.document(filename)
    doc.edit({"op": "edit", "group": "sources", "name": "Laser", "changes": {"diameter": 3}},
             doc.current()["version"])
    for i in range(4):
        library.document(library.create({"name": f"Other {i}"})["file"])
    assert doc.traced is None
    reopened = library.document(filename)
    assert reopened.current()["editor"]["undo"]
    reopened.edit({"op": "undo"}, reopened.current()["version"])
    assert reopened.current()["sources"][0]["diameter"] == 2


def test_gui_reopens_same_workspace(tmp_path, monkeypatch):
    import webbrowser

    from optomech.cli import main

    port, ready = [], threading.Event()
    threading.Thread(target=server.serve, args=(None,), kwargs={"workspace": tmp_path, "port": 0,
                     "on_port": port.append, "on_ready": ready.set}, daemon=True).start()
    assert ready.wait(10)
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    assert main(["gui", "--workspace", str(tmp_path), "--port", str(port[0])]) == 0
    assert opened == [f"http://localhost:{port[0]}"]
