from pathlib import Path

import pytest

from optomech.scene import SceneError
from optomech.view.bench.editing import change_structure, patch_scene
from optomech.view.documents import StaleVersion, _SceneDoc

SCENE = """# μm
sources:
  - {name: S, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 1, wavelength_nm: 633, rays: 10}
elements:
  - name: D
    type: detector
    diameter: 5
    position: [50, 0.00, 0] # sensor
    axis: [1, 0, 0]
""".replace("\n", "\r\n")
MOVE = {"op": "edit", "group": "elements", "name": "D", "changes": {"position": [70, 0, 0]}}


def test_set_implicit_ray_budget():
    text = SCENE.replace(", rays: 10", "")
    result = patch_scene(text, {"group": "sources", "name": "S", "changes": {"rays": 600, "diameter": 2}})
    assert "rays: 600" in result and "diameter: 2" in result
    with pytest.raises(SceneError):
        patch_scene(text.replace("collimated", "rays"), {"group": "sources", "name": "S", "changes": {"rays": 600}})


def test_save_history_and_external_change(tmp_path: Path):
    path = tmp_path / "scene.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    v = doc.current()["version"]
    new = doc.edit(MOVE, v)
    assert path.read_bytes() == SCENE.replace("50,", "70,").encode()
    assert doc.current()["elements"][0]["position"][0] == 70
    with pytest.raises(StaleVersion):
        doc.edit(MOVE, v)
    undone = doc.edit({"op": "undo"}, new)
    assert path.read_bytes() == SCENE.encode()
    redone = doc.edit({"op": "redo"}, undone)
    assert doc.current()["elements"][0]["position"][0] == 70
    path.write_text("# external\n" + SCENE)
    with pytest.raises(StaleVersion):
        doc.edit({"op": "undo"}, redone)
    assert path.read_text().startswith("# external")
    assert not doc.current()["editor"]["undo"]


@pytest.mark.parametrize("changes", [{"axis": [0, 0, 0]}, {"position": [1, 2]}, {"name": "other"},
                                     {"position": ["1", 2, 3]}, {"diameter": float("inf")}])
def test_failed_edits_leave_scene_intact(tmp_path, changes):
    path = tmp_path / "scene.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    with pytest.raises(SceneError):
        doc.edit({**MOVE, "changes": changes}, doc.current()["version"])
    assert path.read_bytes() == SCENE.encode()
    assert not doc.current()["editor"]["undo"]


def test_shared_values_are_not_edited():
    with pytest.raises(SceneError, match="aliases"):
        patch_scene("a: &a [0, 0, 0]\nelements: [{name: D, position: *a}]", MOVE)


def test_add_tilted_optic(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    request = {"op": "add", "name": "L", "part": "LA1509-A", "position": [25, 0, 0],
               "yaw_deg": 90, "pitch_deg": 30}
    doc.edit(request, doc.current()["version"])
    assert doc.current()["elements"][0]["axis"] == pytest.approx([0, 3**0.5 / 2, 0.5])
    with pytest.raises(SceneError, match="pitch"):
        change_structure(SCENE, {**request, "pitch_deg": float("nan")})


def test_grating_fields_and_catalog():
    from optomech.scene import scene_from_dict
    from optomech.scene.yaml_input import load_yaml
    from optomech.view.bench.editing import catalog_items, change_structure

    gratings = [item for item in catalog_items() if item["kind"] == "grating"]
    assert gratings
    for part in gratings:
        assert part["size"] and part["coating"] and part["lines_per_mm"]
        request = {"op": "add", "name": "G", "position": [20, 0, 0], "part": part["part_number"]}
        for settings in ({}, {"order": -1, "groove_deg": 45}, {"order": 0}):
            data = load_yaml(change_structure(SCENE, {**request, **settings}))
            assert data["elements"][0]["order"] == settings.get("order", 1)
            scene_from_dict(data)


@pytest.mark.parametrize("kind,field", [("collimated", "diameter"), ("point", "half_angle_deg"),
                                        ("gaussian", "waist_diameter")])
def test_add_source_and_paste(tmp_path, kind, field):
    path = tmp_path / "bench.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    request = {"op": "add", "group": "sources", "name": "second", "type": kind, "position": [0, 1, 0],
               "wavelength_nm": 532, "rays": 300, "power": 0.5, field: 1}
    version = doc.edit(request, doc.current()["version"])
    source = doc.current()["sources"][0]["entry"]
    assert source["name"] == "second" and source[field] == 1
    doc.edit({"op": "paste", "group": "sources", "name": "copy", "entry": source, "position": [0, 2, 0]}, version)
    assert doc.current()["sources"][0]["entry"] == {**source, "name": "copy", "position": [0, 2, 0]}


def test_paste_selection_is_atomic_and_one_history_step(tmp_path):
    path = tmp_path / "assembly.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    original = doc.current()
    source = {"group": "sources", "name": "S_copy", "entry": original["sources"][0]["entry"],
              "position": [0, 10, 0]}
    camera = {"group": "elements", "name": "D_copy", "entry": original["elements"][0]["entry"],
              "position": [50, 10, 0]}
    screen = {**camera, "name": "M_copy", "position": [25, 10, 0],
              "entry": {**camera["entry"], "type": "monitor"}}
    for invalid in ([], [source, None], [source, {**camera, "group": "other"}],
                    [source, {**camera, "name": "D"}], [source, {**camera, "position": [0, 1]}]):
        with pytest.raises(SceneError):
            doc.edit({"op": "paste", "items": invalid}, original["version"])
        assert path.read_bytes() == SCENE.encode()
        assert not doc.current()["editor"]["undo"]

    version = doc.edit({"op": "paste", "items": [source, screen, camera]}, original["version"])
    copied = path.read_bytes()
    assert b"# sensor\r\n" in copied and b"\n" not in copied.replace(b"\r\n", b"")
    assert [e["name"] for e in doc.current()["elements"]] == ["M_copy", "D_copy", "D"]
    assert [s["name"] for s in doc.current()["sources"]] == ["S_copy", "S"]
    assert doc.current()["elements"][1]["position"] == [50, 10, 0]
    version = doc.edit({"op": "undo"}, version)
    assert path.read_bytes() == SCENE.encode() and not doc.current()["editor"]["undo"]
    doc.edit({"op": "redo"}, version)
    assert path.read_bytes() == copied


def test_mount_inserts_table_and_replaces_hardware(tmp_path):
    from optomech.view.workspace import Workspace

    library = Workspace(tmp_path)
    doc = library.document(library.create({"name": "Focus", "template": "focus"})["file"])
    original = doc.path.read_bytes()
    request = {"op": "mount", "name": "L1", "board": "MB4560/M",
               "mount": {"optic_mount": "LMR1/M", "post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}}
    version = doc.edit(request, doc.current()["version"])
    assert doc.current()["table"]["part"] == "MB4560/M"
    assert doc.current()["elements"][0]["stack"]["post"] == "TR30/M"
    request["mount"]["post"] = "TR50/M"
    version = doc.edit(request, version)
    assert doc.current()["elements"][0]["entry"]["mount"]["post"] == "TR50/M"
    assert doc.path.read_text().count("table:") == 1
    doc.edit({"op": "undo"}, doc.edit({"op": "undo"}, version))
    assert doc.path.read_bytes() == original


BOARD = {"part": "MB4560/M", "corner": [-112.5, -137.5]}
SUPPORT = {"post": "TR30/M", "post_holder": "PH30/M", "base": "BA1S/M"}
LENS_MOUNT = {"name": "L1", "mount": {"optic_mount": "LMR1/M", **SUPPORT}, "locks": ["optic_mount"]}
CAMERA_MOUNT = {"name": "Camera", "mount": {"adapter": "AE4M6M", **SUPPORT}, "locks": ["adapter"]}


def test_automatic_mount_transaction_and_live_resolution(tmp_path):
    from optomech.view.workspace import Workspace

    library = Workspace(tmp_path)
    doc = library.document(library.create({"name": "Focus", "template": "focus"})["file"])
    initial = doc.path.read_bytes()
    version = doc.current()["version"]
    mount = {"op": "mounts", "items": [LENS_MOUNT, CAMERA_MOUNT], "table": BOARD}
    generic = {"name": "L1", "mount": {"optic_mount": "GLM-25", "post": "GP-25", "post_holder": "GH-40"}}
    with pytest.raises(SceneError, match="one vendor"):
        doc.edit({**mount, "items": [generic]}, version)
    with pytest.raises(SceneError, match="named element"):
        doc.edit({**mount, "items": [LENS_MOUNT, {**CAMERA_MOUNT, "name": "absent"}]}, version)
    assert doc.path.read_bytes() == initial
    assert doc.preview(mount, version).scene.elements[0].mount_locks == ("optic_mount",)
    version = doc.edit(mount, version)
    mounted = doc.path.read_bytes()
    move = {"op": "save", "entries": [{"group": "elements", "name": "L1", "changes": {"position": [50, 0, 100]}}]}
    draft = doc.preview(move, version)
    lens = draft.scene.elements[0]
    assert draft.mount_updates is not None
    assert draft.mount_updates["items"][0]["name"] == lens.name
    assert lens.mount != LENS_MOUNT["mount"]
    assert lens.mount["optic_mount"] == "LMR1/M"
    assert doc.path.read_bytes() == mounted
    version = doc.edit(move, version)
    assert doc.traced_at().scene.elements[0].mount == lens.mount
    assert doc.traced_at().scene.elements[1].mount == CAMERA_MOUNT["mount"]
    version = doc.edit({"op": "undo"}, version)
    assert doc.path.read_bytes() == mounted
    version = doc.edit({"op": "mounts", "items": [{"name": "L1", "mount": None}]}, version)
    assert doc.traced_at().scene.elements[0].mount is None
    assert doc.traced_at().scene.elements[0].mount_locks is None
    version = doc.edit({"op": "undo"}, version)
    assert doc.path.read_bytes() == mounted
    doc.edit({"op": "undo"}, version)
    assert doc.path.read_bytes() == initial


@pytest.mark.parametrize("entry", [
    "  - {mount: {optic_mount: LMR1/M, post: TR30/M, post_holder: PH30/M, base: BA1S/M}, "
    "mount_locks: [], base_deg: 90, name: L1, part: LA1509-A, axis: [1, 0, 0], position: [50, 0, 75]}",
    """  - mount:
      optic_mount: LMR1/M
      post: TR30/M
      post_holder: PH30/M
      base: BA1S/M
    # Keep this comment.
    mount_locks:
      - base
    base_deg: 90
    name: L1
    part: LA1509-A
    axis: [1, 0, 0]
    position: [50, 0, 75]""",
])
def test_remove_mount_removes_its_orientation_and_locks(entry):
    from optomech.scene.yaml_input import load_yaml

    original = f"elements:\n{entry}\n  # Remaining elements.\n  - {{name: Other}}\n"
    edited = change_structure(original, {"op": "mounts", "items": [{"name": "L1", "mount": None}]})
    past = load_yaml(original)["elements"]
    current = load_yaml(edited)["elements"]
    assert current[0] == {k: v for k, v in past[0].items() if k not in {"mount", "mount_locks", "base_deg"}}
    assert current[1] == past[1]
    assert "# Remaining elements." in edited
    if "# Keep this comment." in original:
        assert "# Keep this comment." in edited


def test_locked_optional_omission_does_not_inherit_mount_defaults(tmp_path):
    from optomech.view.workspace import Workspace

    library = Workspace(tmp_path)
    doc = library.document(library.create({"name": "Focus", "template": "focus"})["file"])
    doc.path.write_bytes(b"mount_defaults: {base: BA1S/M}\n" + doc.path.read_bytes())
    mount = {role: part for role, part in LENS_MOUNT["mount"].items() if role != "base"}
    version = doc.edit({"op": "mounts", "table": BOARD,
                        "items": [{"name": "L1", "mount": mount, "locks": ["base"]}]},
                       doc.current()["version"])
    lens = doc.mount_scene({"op": "save"}, version).elements[0]
    assert "base" not in lens.mount
    assert lens.mount_locks == ("base",)
    version = doc.edit({"op": "mount", "name": "L1", "mount": mount}, version)
    lens = doc.mount_scene({"op": "save"}, version).elements[0]
    assert lens.mount["base"] == "BA1S/M"
    assert lens.mount_locks is None


def test_save_all_is_one_validated_edit(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    source = {"group": "sources", "name": "S", "changes": {"diameter": 2}}
    with pytest.raises(SceneError):
        doc.edit({"op": "save", "entries": [MOVE, {**source, "changes": {"axis": [0, 0, 0]}}]}, version)
    assert path.read_bytes() == SCENE.encode()
    version = doc.edit({"op": "save", "entries": [MOVE, source]}, version)
    assert doc.current()["elements"][0]["position"][0] == 70
    assert doc.current()["sources"][0]["diameter"] == 2
    scope = {"action": "saved changes to", "names": ["D", "S"]}
    assert doc.current()["editor"]["undo_scope"] == scope
    doc.edit({"op": "undo"}, version)
    assert doc.current()["editor"]["redo_scope"] == scope
    assert path.read_bytes() == SCENE.encode()


def test_delete_selection_one_history_entry(tmp_path):
    path = tmp_path / "scene.yaml"
    text = SCENE.replace("elements:", """  - {name: B, type: point, position: [0, 0, 0], axis: [1, 0, 0], half_angle_deg: 1, wavelength_nm: 633}
elements:""")
    path.write_bytes(text.encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    names = ["B", "D"]
    doc.check_delete(names, version)
    assert path.read_bytes() == text.encode() and not doc.undo
    deleted = doc.edit({"op": "delete", "names": names}, version)
    assert not doc.current()["elements"] and len(doc.current()["sources"]) == 1
    assert b"# \xce\xbcm\r\n" in path.read_bytes()
    with pytest.raises(StaleVersion):
        doc.edit({"op": "delete", "names": names}, version)
    restored = doc.edit({"op": "undo"}, deleted)
    assert path.read_bytes() == text.encode()
    doc.edit({"op": "redo"}, restored)
    assert not doc.current()["elements"]


def test_delete_rejects_dependencies_and_invalid_targets(tmp_path):
    path = tmp_path / "scene.yaml"
    text = SCENE + "optimize:\n  variables: [{of: D, vary: x, min: 1, max: 90}]\n  targets: [{at: D, measure: power, target: 1}]\n"
    path.write_bytes(text.encode())
    doc = _SceneDoc(path, None, "cpu")
    current = doc.current()
    assert "error" not in current
    for names in (["S"], ["missing"], ["D"], [], ["missing", "D"]):
        with pytest.raises(SceneError):
            doc.check_delete(names, current["version"])
        with pytest.raises(SceneError):
            doc.edit({"op": "delete", "names": names}, current["version"])
    assert path.read_bytes() == text.encode() and not doc.undo


def test_delete_preserves_unrelated_yaml():
    from optomech.view.bench.editing import delete_components

    text = "elements: [{name: A}, {name: B}, {name: C}] # keep\n"
    assert delete_components(text, ["A", "C"]) == "elements: [ {name: B}, ] # keep\n"
    text = "elements:\n- name: A\n  position: [1,2,3]\n# keep\n- {name: B}\n"
    assert delete_components(text, ["A"]) == "elements:\n# keep\n- {name: B}\n"


def test_replace_catalog_part_preserves_placement_and_history(tmp_path):
    path = tmp_path / "scene.yaml"
    scene = SCENE.replace("  - name: D", "  - {name: L, part: LA1509-A, flip: true, position: [15, 0, 0], "
                          "axis: [1, 0, 0]} # focus\r\n  - name: D")
    path.write_bytes(scene.encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    request = {"op": "replace", "name": "L", "part": "AC254-100-A"}
    with pytest.raises(SceneError, match="same category"):
        doc.edit(dict(request, part="BB1-E02"), version)
    assert path.read_bytes() == scene.encode()
    version = doc.edit(request, version)
    assert path.read_bytes() == scene.replace("LA1509-A", "AC254-100-A").encode()
    doc.edit({"op": "undo"}, version)
    assert path.read_bytes() == scene.encode()


def test_replace_custom_detector_removes_old_aperture(tmp_path):
    path = tmp_path / "scene.yaml"
    path.write_bytes(SCENE.encode())
    doc = _SceneDoc(path, None, "cpu")
    doc.edit({"op": "replace", "name": "D", "part": "CS165MU/M"}, doc.current()["version"])
    assert "diameter: 5" not in path.read_text()
    assert "0.00, 0] # sensor" in path.read_text()
    assert doc.current()["elements"][0]["part"] == "CS165MU/M"


def test_optimizer_preview_apply_and_undo(tmp_path):
    path = tmp_path / "focus.yaml"
    scene = SCENE.replace("  - name: D", "  - {name: L, part: LA1509-A, position: [15, 0, 0], "
                          "axis: [1, 0, 0]}\r\n  - name: D").replace("50, 0.00", "110, 0.00") + "...\r\n"
    path.write_bytes(scene.encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    result = doc.optimize({"move": "D", "vary": "x", "range": 10, "detector": "D"}, version)
    assert path.read_bytes() == scene.encode()
    with pytest.raises(SceneError, match="again"):
        doc.edit({"op": "optimize", "token": "stale"}, version)
    new = doc.edit({"op": "optimize", "token": result["token"]}, version)
    assert path.read_bytes() != scene.encode()
    assert "optimize:" not in path.read_text() and "# sensor" in path.read_text()
    with pytest.raises(StaleVersion):
        doc.edit({"op": "optimize", "token": result["token"]}, version)
    doc.edit({"op": "undo"}, new)
    assert path.read_bytes() == scene.encode()


def test_configured_optimizer_uses_saved_constraints(tmp_path):
    path = tmp_path / "fields.yaml"
    path.write_bytes((Path(__file__).parents[2] / "examples/worst_field.yaml").read_bytes())
    doc = _SceneDoc(path, None, "cpu")
    saved = doc.current()
    result = doc.optimize({"iterations": 40}, saved["version"])
    assert result["valid"] and result["feasible"] and result["converged"]
    assert result["objective"] < result["initial_objective"]
    assert doc.current()["version"] == saved["version"]
    doc.edit({"op": "optimize", "token": result["token"]}, saved["version"])
    assert doc.current()["optimization"] == saved["optimization"]


@pytest.mark.parametrize("flow", [True, False])
def test_replace_pinhole_and_iris_applies_compatible_opening_and_undo(tmp_path, flow):
    path = tmp_path / "stops.yaml"
    entry = ("  - {name: stop, part: P500K, position: [10, 0, 0], axis: [1, 0, 0]}" if flow else
             "  - name: stop\r\n    part: P500K\r\n    position: [10, 0, 0]\r\n    axis: [1, 0, 0]")
    path.write_bytes(SCENE.replace("  - name: D", entry + "\r\n  - name: D").encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    swap = {"op": "replace", "name": "stop", "part": "ID12/M"}
    with pytest.raises(SceneError, match="opening"):
        doc.edit(dict(swap, opening=13), version)
    version = doc.edit(swap, version)
    assert doc.current()["elements"][0]["entry"]["opening"] == 12
    version = doc.edit(dict(swap, part="ID8/M", opening=4.5), version)
    assert doc.current()["elements"][0]["entry"]["opening"] == 4.5
    version = doc.edit(swap, version)
    assert doc.current()["elements"][0]["entry"]["opening"] == 4.5
    iris = path.read_bytes()
    version = doc.edit(dict(swap, part="P500K"), version)
    assert "opening" not in path.read_text()
    assert doc.current()["elements"][0]["part"] == "P500K"
    doc.edit({"op": "undo"}, version)
    assert path.read_bytes() == iris


def test_preview_replacement_reports_reset_without_writing(tmp_path):
    path = tmp_path / "preview.yaml"
    path.write_bytes(SCENE.replace("  - name: D", "  - {name: stop, part: ID12/M, opening: 11, "
                                   "position: [10, 0, 0], axis: [1, 0, 0]}\r\n  - name: D").encode())
    doc = _SceneDoc(path, None, "cpu")
    version = doc.current()["version"]
    original = path.read_bytes()
    request = {"name": "stop", "part": "ID8/M"}
    changes = doc.preview_replacement(request, version)
    assert changes == [{"field": "opening", "before": 11, "after": 8, "requires_ack": True},
                       {"field": "part", "before": "ID12/M", "after": "ID8/M", "requires_ack": False}]
    assert doc.preview_replacement(dict(request, part="P500K"), version)[0]["after"] is None
    assert path.read_bytes() == original
    assert not doc.undo
    with pytest.raises(StaleVersion):
        doc.preview_replacement(request, "stale")
