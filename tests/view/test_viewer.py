"""The viewer's server side without a browser: the payload the inspector reads, ray paths, the notes sidecar, and
the HTTP endpoints."""

from __future__ import annotations

import json
import math
import shutil
import socket
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import yaml
from physics_bench import EXAMPLE

from optomech.engine.trace import ghost_orders, trace
from optomech.scene import scene_from_dict
from optomech.view import server as viewer
from optomech.view.shared import notes

CLIPPED = EXAMPLE.with_name("clipped_beam.yaml")
ISOLATOR = EXAMPLE.with_name("isolator.yaml")


def traced(path: Path):
    raw = yaml.safe_load(path.read_text())
    scene = scene_from_dict(raw)
    return raw, scene, trace(scene, ghost_order=ghost_orders(scene))


@pytest.fixture(scope="module")
def expander():
    return traced(EXAMPLE)


@pytest.fixture(scope="module")
def expander_payload(expander):
    raw, scene, res = expander
    return viewer.build_payload(scene, res, raw=raw)


def test_schematic_without_cad(expander, expander_payload, monkeypatch):
    from optomech.view.bench import payload

    monkeypatch.setattr(payload.analysis, "cad_available", lambda: False)
    monkeypatch.setattr(payload, "_has_body", lambda _: pytest.fail("unexpected vendor body lookup"))
    raw, scene, res = expander
    drawing = viewer.build_payload(scene, res, raw=raw, defer_collisions=True)
    assert not drawing["cad_available"]
    assert not any(s["vendor"] for s in drawing["shapes"])
    assert drawing["schematic_rays"] == expander_payload["schematic_rays"]
    assert drawing["report"]["detectors"] == expander_payload["report"]["detectors"]
    bodies = payload.complete_collisions(scene, drawing)["report"]["mechanics"]["collision_bodies"]
    assert bodies["mode"] == "primitives"
    assert "approximate" in bodies["note"]


def test_payload_carries_what_the_inspector_shows(expander_payload):
    p = expander_payload
    json.dumps(p, allow_nan=False)
    l2 = next(e for e in p["elements"] if e["name"] == "L2")
    assert l2["entry"]["flip"] is True and l2["entry"]["part"] == "LA1509-A"  # as written in the file
    assert l2["record"]["vendor"] == "Thorlabs" and l2["record"]["focal_length_mm"] == pytest.approx(99.7)
    assert l2["record"]["price_usd"] is None and l2["record"]["record_file"].endswith("LA1509-A.yaml")
    assert l2["record"]["optical"]["r2"] == "inf"  # infinities as text: the payload is strict JSON
    assert set(l2["stack"]["parts"]) == {"optic_mount", "post", "post_holder", "base"}
    assert l2["stack"]["parts"]["optic_mount"]["part_number"] == "LMR1/M"
    kinds = [s["kind"] for s in l2["surfaces"]]
    assert kinds == ["refract", "refract", "edge"]
    assert l2["surfaces"][0]["rays_hit"] == 300 and l2["surfaces"][0]["material_after"] == "N-BK7"
    assert l2["yaw_deg"] == 0 and l2["pitch_deg"] == 0
    m1 = next(e for e in p["elements"] if e["name"] == "M1")
    assert m1["yaw_deg"] == pytest.approx(135)
    assert p["sources"][0]["entry"]["name"] == "HeNe" and p["sources"][0]["first_ray"] == 0
    assert len(p["seg_info"]) == len(p["segments"])
    assert {v[1] for v in p["rays"].values()} == {"arriving"}
    assert len(p["ghost_info"]) == len(p["ghost_segments"])
    assert p["segments"] and p["spots"]["cam_reflected"]["x"]
    assert p["report"]["detectors"]["cam_reflected"]["collimated"] is True
    # every hardware shape says where its part frame sits, so the page can place a vendor body there
    post = next(s for s in p["shapes"] if s["owner"] == "L1" and s["role"] == "post")
    assert post["anchor"] == pytest.approx([50.0, 0.0, 22.9]) and isinstance(post["vendor"], bool)
    assert {s["role"] for s in p["shapes"]} == {"base", "post_holder", "post", "mount", "laser", "stand", "camera",
                                                "adapter"}


def test_rays_stopped_by_hardware_are_told_apart():
    raw, scene, res = traced(CLIPPED)
    p = viewer.build_payload(scene, res, raw=raw)
    fates = [v[1] for v in p["rays"].values()]
    assert "stopped" in fates and "arriving" in fates
    blocked = next(r for r, v in p["rays"].items() if v[1] == "stopped")
    path = viewer.ray_path(scene, res, blocked)
    assert path["status"] == "stopped" and path["arrivals"] == []
    assert path["segments"][-1]["ends"] in ("blocked", "stopped", "detector back")


def test_ray_path_optical_path_matches_the_tracer(expander):
    _, scene, res = expander
    path = viewer.ray_path(scene, res, 0)
    assert path["chief"] and path["source"] == "HeNe" and path["status"] == "arriving"
    assert [s["bounce"] for s in path["segments"]] == sorted(s["bounce"] for s in path["segments"])
    glass = [s for s in path["segments"] if s.get("medium") == "N-BK7"]
    assert len(glass) == 2 and all(1.5 < s["index"] < 1.52 for s in glass)  # inside L1 and L2
    # The splitter makes two branches; the n.L summed along each equals the optical path the tracer recorded there.
    arrived = {a["detector"]: a["opl_mm"] for a in path["arrivals"]}
    assert set(arrived) == {"cam_transmitted", "cam_reflected"}
    for s in path["segments"]:
        if s["ends"] == "arrives":
            assert s["path_opl_mm"] == pytest.approx(arrived[s["element"]], abs=1e-3)
    point = viewer.ray_point(res, 0, 0, 0.5)
    assert point[0] > 0 and point[2] == pytest.approx(75)


def test_names_in_matches_whole_names():
    assert viewer.names_in("'L1' clips 3 rays", "L1")
    assert not viewer.names_in("'L10' clips 3 rays", "L1")
    assert not viewer.names_in("cam_transmitted is dark", "cam")


def test_notes_round_trip(tmp_path):
    scene_file = tmp_path / "bench.yaml"
    path = notes.sidecar_path(scene_file)
    assert path.name == "bench.notes.yaml"
    assert notes.read(path) == {"scene": None, "notes": []}

    def edit(op, **note):
        return notes.apply(path, scene_file.name, {"op": op, "note": note})

    a = edit("create", text="too close", anchor={"element": "L1", "offset_mm": [0, 0, 5]}, point_mm=[50, 0, 80])
    b = edit("create", text="here", anchor={"point_mm": [1, 2, 3]})
    c = edit("create", text="ray", anchor={"ray": {"id": 4, "bounce": 2, "t": 0.25}})
    assert [a["id"], b["id"], c["id"]] == ["n1", "n2", "n3"]
    edit("update", id="n1", revision=a["revision"], resolved=True, text="fixed")
    edit("delete", id="n2", revision=b["revision"])
    assert "offset_mm: [0.0, 0.0, 5.0]" in path.read_text()  # vectors on one line, as a person writes them
    back = notes.read(path)
    assert back["scene"] == "bench.yaml" and [n["id"] for n in back["notes"]] == ["n1", "n3"]
    n1 = back["notes"][0]
    assert n1["text"] == "fixed" and n1["resolved"] is True and n1["created"].endswith("Z")
    with pytest.raises(notes.NoteError):
        edit("update", id="n9", text="x")
    with pytest.raises(notes.NoteError):
        edit("create", text="x", anchor={})
    assert edit("create", text="x", anchor={"point_mm": [0, 0, 0]})["id"] == "n4"  # one past the highest


@pytest.mark.parametrize("other", ["", "x: 1", "[]", "notes: []", "scene: bench.yaml", "scene: bench.yml\nnotes: []",
                                  "scene: bench.yaml\nnotes: []\nother: 1", "scene: bench.yaml\nnotes: [1]"])
def test_only_a_matching_notes_file_can_be_replaced(tmp_path, other):
    path = notes.sidecar_path(tmp_path / "bench.yaml")
    path.write_text(other)
    with pytest.raises(notes.NoteError):
        notes.apply(path, "bench.yaml", {"op": "create", "note": {"anchor": {"point_mm": [1, 2, 3]}}})
    with pytest.raises(notes.NoteError):
        notes.write(path, "bench.yaml", [])
    assert path.read_text() == other


def test_old_notes_retire_deleted_ids_and_detect_hand_edits(tmp_path):
    path = tmp_path / "bench.notes.yaml"
    path.write_text("scene: bench.yaml\nnotes: [{id: n8, text: first, anchor: {element: L1}}]\n")
    old = notes.read(path)["notes"][0]
    delete = {"op": "delete", "note": {"id": "n8", "revision": notes.revision(old)}}
    path.write_text(path.read_text().replace("first", "second"))
    with pytest.raises(notes.StaleNote):
        notes.apply(path, "bench.yaml", delete)
    delete["note"]["revision"] = notes.revision(notes.read(path)["notes"][0])
    notes.apply(path, "bench.yaml", delete)
    assert notes.apply(path, "bench.yaml", {"op": "create", "note": {"anchor": {"element": "L2"}}})["id"] == "n9"
    with pytest.raises(notes.StaleNote):
        notes.apply(path, "bench.yaml", delete)


def test_a_note_follows_its_element(expander):
    _, scene, _ = expander
    frames = notes.element_frames(scene)
    world = [198.371, 3.0, 95.0]
    offset = notes.local_offset(frames, "L2", world)
    note = {"id": "n1", "text": "", "anchor": {"element": "L2", "offset_mm": offset}, "point_mm": world}
    assert notes.place([note], frames)[0]["at_mm"] == pytest.approx(world, abs=1e-3)
    moved = dict(frames)
    pos, R = frames["L2"]
    moved["L2"] = ([pos[0] + 10, pos[1], pos[2]], R)  # the scene moved L2 by 10 mm along x
    assert notes.place([note], moved)[0]["at_mm"] == pytest.approx([208.371, 3.0, 95.0], abs=1e-3)
    gone = {k: v for k, v in frames.items() if k != "L2"}
    placed = notes.place([note], gone)[0]
    assert placed["orphaned"] and placed["at_mm"] == pytest.approx(world)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@pytest.fixture
def expander_server(tmp_path):
    scene_file = tmp_path / "beam_expander.yaml"
    shutil.copy(EXAMPLE, scene_file)
    port = _free_port()
    ready = threading.Event()
    threading.Thread(target=viewer.serve, args=(str(scene_file),), kwargs={"port": port, "on_ready": ready.set},
                     daemon=True).start()
    assert ready.wait(10)
    return scene_file, port


def test_loopback_server_never_needs_reverse_dns(monkeypatch):
    monkeypatch.setattr(socket, "getfqdn", lambda *_: pytest.fail("unexpected reverse lookup"))
    with viewer._LoopbackServer(("127.0.0.1", 0), viewer.BaseHTTPRequestHandler) as server:
        assert server.server_name == "localhost"
        assert server.server_port == server.socket.getsockname()[1] != 0


def test_server_endpoints(expander_server):
    scene_file, port = expander_server
    base = f"http://127.0.0.1:{port}"
    urlopen = _direct.open  # never through HTTP_PROXY

    def get(path):
        with urlopen(base + path, timeout=120) as r:
            return json.loads(r.read())

    data = get("/api/scene")
    assert data["mode"] == "scene" and data["elements"][0]["entry"]["name"] == "L1"
    assert get(f"/api/lens-foci?part=LA1131-A&version={data['version']}")["offsets"] == data["elements"][0]["focal_offsets"]
    assert get(f"/api/scene?have={data['version']}") == {"version": data["version"], "unchanged": True}
    assert get("/api/ray?id=0")["chief"] is True
    assert not data["ghost_segments"] and "ghost_order" not in data["report"]
    layer = get(f"/api/ghosts?layer=1&version={data['version']}")
    assert layer["ghosts_drawn"]["in_trace"] == 9989
    assert get("/api/ray?id=7&ghosts=1")["ghosts"]
    assert get("/api/scene") == data
    req = urllib.request.Request(base + "/api/notes", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"op": "create", "note": {"text": "pin", "anchor": {
                                     "element": "M1", "at_mm": [300, 0, 95]}}}).encode())
    with urlopen(req, timeout=60) as r:
        out = json.loads(r.read())
    assert out["note"]["anchor"]["element"] == "M1" and out["notes"][0]["at_mm"] == pytest.approx([300, 0, 95])
    assert scene_file.with_suffix(".notes.yaml").exists()
    assert scene_file.read_text() == EXAMPLE.read_text()  # the scene itself is never written
    assert get("/api/notes")["notes"][0]["text"] == "pin"
    def post(op, **note):
        req = urllib.request.Request(base + "/api/notes", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"op": op, "note": note}).encode())
        with urlopen(req, timeout=60) as r:
            return json.loads(r.read())["note"]

    ref = {"id": out["note"]["id"], "revision": out["notes"][0]["revision"]}
    updated = post("update", **ref, text="changed")
    assert updated["revision"] != ref["revision"]
    for op in ("update", "delete"):
        for stale in (ref, {"id": ref["id"]}):
            with pytest.raises(urllib.error.HTTPError) as conflict:
                post(op, **stale, resolved=True)
            assert conflict.value.code == 409
    assert not get("/api/notes")["notes"][0]["resolved"]
    assert post("delete", id=updated["id"], revision=updated["revision"])["deleted"]
    assert post("create", anchor={"point_mm": [0, 0, 0]})["id"] != ref["id"]
    with pytest.raises(urllib.error.HTTPError) as e:  # no traced field there: a message, not a crash
        urlopen(base + "/api/beam?detector=cam_reflected", timeout=60)
    assert e.value.code == 400 and "no traced field" in json.loads(e.value.read())["error"]
    page = urlopen(base + "/", timeout=10).read().decode()
    assert "/api/notes" in page
    imports = json.loads(page.split('<script type="importmap">')[1].split("</script>")[0])["imports"]
    assert "three" in imports
    for path in imports.values():
        assert path.startswith("./three/")
        with urlopen(base + path[1:], timeout=10) as response:
            assert response.headers.get_content_type() == "text/javascript"
            assert response.read()


def test_the_server_takes_notes_from_its_own_page_only(expander_server):
    """A page elsewhere cannot write notes (which agents read): a cross-site POST names another Origin, or is sent as
    text/plain to skip the CORS preflight; a DNS-rebinding page names another Host. Each is refused with 403 and
    the notes file is not written."""
    scene_file, port = expander_server
    body = json.dumps({"op": "create", "note": {"text": "x", "anchor": {"element": "M1", "at_mm": [0, 0, 0]}}})

    def status(method="POST", **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/notes", method=method, headers=headers,
                                     data=body.encode() if method == "POST" else None)
        try:
            with _direct.open(req, timeout=60) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    assert status(**{"Content-Type": "application/json", "Origin": "https://evil.example"}) == 403
    assert status(**{"Content-Type": "text/plain", "Origin": f"http://localhost:{port}"}) == 403
    assert status(**{"Content-Type": "text/plain"}) == 403
    assert status(**{"Content-Type": "application/json", "Host": f"evil.example:{port}"}) == 403
    assert status("GET", Host=f"evil.example:{port}") == 403
    assert not scene_file.with_suffix(".notes.yaml").exists()
    assert status(**{"Content-Type": "application/json", "Origin": f"http://localhost:{port}"}) == 200
    assert status(**{"Content-Type": "application/json; charset=utf-8", "Origin": f"http://127.0.0.1:{port}"}) == 200


def test_ghost_segments_are_capped_and_counted(expander):
    """The payload sends at most max_ghosts ghost segments, whole ghost trees of every k-th ray, and says how many it
    left out; /api/ghosts (ghost_path) gives one ray's in full. beam_expander at ghost order 2: 949 kB before."""
    raw, scene, _ = expander
    res = trace(scene, ghost_order=2)
    g = res.ghost_segments
    p = viewer.build_payload(scene, res, raw=raw)
    d = p["ghosts_drawn"]
    assert len(p["ghost_segments"]) == len(p["ghost_info"]) == d["segments"] <= d["cap"] == 2000
    assert d["of"] == d["in_trace"] == g["ray"].size == 9989  # all 300 rays are drawn: their ghosts are all there
    assert d["left_out"] == d["of"] - d["segments"] > 0
    assert sum(v[0] for v in d["by_order"].values()) == d["segments"]
    assert sum(v[1] for v in d["by_order"].values()) == d["of"] and set(d["by_order"]) == {"1", "2"}
    assert all(v[0] > 0 for v in d["by_order"].values())  # every order keeps a share
    drawn = {r for r, _ in p["ghost_info"]}
    assert d["rays"][0] == len(drawn) and d["rays"][1] == 300
    for r in drawn:  # a drawn ray has every one of its ghost segments
        assert sum(1 for x, _ in p["ghost_info"] if x == r) == int((g["ray"] == r).sum())
    assert len(json.dumps(p)) < 450_000
    full = viewer.build_payload(scene, res, raw=raw, max_ghosts=10**6)
    assert len(full["ghost_segments"]) == 9989 and full["ghosts_drawn"]["left_out"] == 0
    one = viewer.ghost_path(res, 7)
    assert len(one["segments"]) == len(one["surfaces"]) == int((g["ray"] == 7).sum()) > 0
    assert viewer.build_payload(*traced(ISOLATOR)[1:])["ghosts_drawn"] is None  # no lens: no ghosts


def test_a_faraday_rotator_is_drawn_about_its_plane():
    """A rotator's housing is centred on its plane, as long as its record says (GFR5-832: 34 mm), as the collision
    box takes it; a polarizer's plate lies on the side the light leaves to."""
    from optomech import mechanics
    from optomech.parts import catalog

    _, scene, _ = traced(ISOLATOR)
    rot = next(e for e in scene.elements if e.name == "rotator")
    pol = next(e for e in scene.elements if e.name == "polarizer")
    assert viewer._span(rot) == (-17.0, 17.0)
    zs = [z for _, z in viewer._profile(rot)]
    assert min(zs) == -17.0 and max(zs) == 17.0
    box = mechanics.optic_envelope(rot)
    assert max(box.size) == pytest.approx(34.0)  # the axis in the table plane: the box's long side is the housing
    t = catalog.load_part(pol.part)["mechanical"].get("thickness", 2.0)
    assert viewer._span(pol) == (0.0, t) and viewer._depth(pol) == t


def test_a_ray_note_stays_on_its_ray_when_the_ray_count_changes(tmp_path):
    """A note pinned to a ray keeps the ray's launch; with another ray count the ids move, and the note goes to the
    ray launched nearest to it. A note without a launch (an older file) still loads and goes by its id."""
    scene_file = tmp_path / "bench.yaml"
    raw = yaml.safe_load(EXAMPLE.read_text())
    scene_file.write_text(yaml.safe_dump(raw))
    doc = viewer._SceneDoc(scene_file, None, "auto")
    note = viewer._edit_notes(doc, {"op": "create", "note": {"text": "this one", "anchor": {
        "ray": {"id": 290, "bounce": 1, "t": 0.5}}}}, None)
    launch = note["anchor"]["ray"]["launch"]
    assert launch["source"] == "HeNe" and launch["wavelength_nm"] == raw["sources"][0]["wavelength_nm"]
    before = viewer._notes_for(doc, None)[0]
    assert "ray_now" not in before and not before["orphaned"]
    # An older note on the same ray, without its launch:
    data = notes.read(doc.notes_path)
    data["notes"].append({"id": "n9", "text": "old", "anchor": {"ray": {"id": 290, "bounce": 1, "t": 0.5}}})
    notes.write(doc.notes_path, "bench.yaml", data["notes"])

    time.sleep(0.02)
    raw["sources"][0]["rays"] = 1000
    scene_file.write_text(yaml.safe_dump(raw))
    new, old = viewer._notes_for(doc, None)
    res = doc.traced_at(None).res
    assert new["ray_now"] != 290 and not new["orphaned"]
    assert math.dist(new["at_mm"], before["at_mm"]) < 0.1 < math.dist(old["at_mm"], before["at_mm"])
    assert old["at_mm"] == pytest.approx(viewer.ray_point(res, 290, 1, 0.5), abs=1e-3)  # by id: now another ray
    gone = notes.place([new], doc.traced_at(None).frames, lambda *a: [0, 0, 0], match_ray=lambda launch, i: None)[0]
    assert gone["orphaned"] and gone["at_mm"] == new.get("point_mm")


def test_the_page_reports_a_malformed_edit_instead_of_the_old_scene(tmp_path, monkeypatch):
    """A saved edit that breaks the scene shows its error, naming the element and key, not the scene before the edit;
    a fault of the engine is shown too, as one."""
    from optomech.view import documents

    scene_file = tmp_path / "bench.yaml"
    text = yaml.safe_dump({"sources": [{"name": "src", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                                        "diameter": 1, "wavelength_nm": 633, "rays": 3}],
                           "elements": [{"name": "D", "type": "detector", "position": [50, 0, 0], "axis": [1, 0, 0],
                                         "diameter": 5}]})
    scene_file.write_text(text)
    doc = viewer._SceneDoc(scene_file, None, "auto")
    assert "error" not in doc.current()
    time.sleep(0.02)
    scene_file.write_text(text.replace("- 50", "- .nan"))
    assert "element 'D': 'position'" in doc.current()["error"]
    monkeypatch.setattr(documents, "_trace_yaml", lambda *a, **kw: [][0])  # an IndexError from inside the engine
    time.sleep(0.02)
    scene_file.write_text(text)
    assert "IndexError" in doc.current()["error"]


def test_save_requires_local_origin_and_current_version(expander_server):
    path, port = expander_server
    base = f"http://127.0.0.1:{port}"
    with _direct.open(base + "/api/scene", timeout=60) as response:
        version = json.load(response)["version"]
    before = path.read_bytes()
    change = {"op": "edit", "group": "elements", "name": "M1", "changes": {"yaw_deg": 135.1}}

    def save(origin):
        request = urllib.request.Request(f"{base}/api/edit?version={version}", data=json.dumps(change).encode(),
                                         headers={"Content-Type": "application/json", "Origin": origin})
        with _direct.open(request, timeout=60) as response:
            return json.load(response)

    with pytest.raises(urllib.error.HTTPError) as denied:
        save("https://example.org")
    assert denied.value.code == 403
    assert path.read_bytes() == before
    assert save(base)["version"] != version
    assert path.read_bytes() == before.replace(b"yaw_deg: 135 ", b"yaw_deg: 135.1 ")
    with pytest.raises(urllib.error.HTTPError) as stale:
        save(base)
    assert stale.value.code == 409
