"""Scene text must have the same meaning in the viewer, tools and optimizer."""

import json
from pathlib import Path

import pytest
import yaml
from physics_bench import EXAMPLE, call

from optomech import SceneError, cli, load_scene
from optomech.optimize.solver import optimize
from optomech.scene import load_prescription
from optomech.scene.yaml_input import load_yaml
from optomech.view import documents, recording
from optomech.view.shared import notes

_SCENE = """\
sources:
  - {name: src, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 4, wavelength_nm: 633, rays: 30}
elements:
  - {name: L, type: ideal_lens, focal_length: 100, diameter: 10, position: [10, 0, 0], axis: [1, 0, 0]}
  - name: det
    type: detector
    diameter: 5
    position: [104, 0, 0]
    axis: [1, 0, 0]
optimize:
  variables: [{of: det, vary: x, range: 20}]
  targets: [{at: det, measure: rms_radius_mm}]
"""


def test_duplicate_positions_are_rejected_everywhere_before_tracing_or_saving(tmp_path, capsys):
    text = _SCENE.replace("    axis:", "    'position': [119, 0, 0]\n    axis:")
    path = tmp_path / "draft.yaml"
    path.write_text(text)
    message = "duplicate key 'position' at line 9, column 5 (first defined at line 8, column 5)"
    for fn, arg in [(load_scene, path), (optimize, text)]:
        with pytest.raises(SceneError) as exc:
            fn(arg)
        assert message in str(exc.value)

    folder = tmp_path / "session"
    recording.start(folder, "draft", "trace", scene=path)
    for doc in (documents._SceneDoc(path, None, "auto"), documents._SessionDoc(folder, None, "auto")):
        assert message in doc.current()["error"]

    out = tmp_path / "saved.yaml"
    assert cli.main(["trace", str(path)]) == 2
    assert message in json.loads(capsys.readouterr().out)["error"]
    for tool, args in [("check_scene", {}), ("save_scene", {"path": str(out)}),
                       ("optimize_scene", {"output_path": str(out)})]:
        # The MCP SDK remembers stderr on first import for its later stdio subprocesses.
        with capsys.disabled():
            result = call(tool, {"scene_yaml": text, **args})
        assert result.is_error and message in result.content[0].text
    assert not out.exists()


def test_duplicate_fields_in_sequential_prescriptions(tmp_path, capsys):
    path = tmp_path / "pair.yaml"
    text = (EXAMPLE.parent / "sequential/pair.yaml").read_text().replace("r1: 50", "r1: 40, r1: 50", 1)
    path.write_text(text)
    with pytest.raises(SceneError, match="duplicate key 'r1'"):
        load_prescription(path)
    assert cli.main(["sequential", str(path)]) == 2
    assert "duplicate key 'r1'" in json.loads(capsys.readouterr().out)["error"]
    with capsys.disabled():
        result = call("sequential_design", {"scene_yaml": text, "export_only": True})
    assert result.is_error and "duplicate key 'r1'" in result.content[0].text


def test_duplicate_notes_cannot_discard_saved_data(tmp_path):
    path = tmp_path / "bench.notes.yaml"
    text = "scene: bench.yaml\nnotes: [{id: n1}]\nnotes: []\n"
    path.write_text(text)
    with pytest.raises(notes.NoteError, match="duplicate key 'notes'"):
        notes.write(path, "bench.yaml", [])
    assert path.read_text() == text


@pytest.mark.parametrize("text", [
    "sources: []\nsources: []",
    "a: {<<: {power: 1, power: 2}, power: 3}",
    "a: {<<: {x: 1}, <<: {y: 2}}",
    "a: {1: x, 01: y}",
    "a: {true: x, yes: y}",
    "a: &key name\nname: b\n*key: c",
])
def test_explicit_duplicate_keys_are_rejected_even_in_merges(text):
    with pytest.raises(yaml.YAMLError, match="duplicate key.*line.*first defined at line"):
        load_yaml(text)


def test_yaml_merge_and_alias_semantics():
    text = """\
a: &a {x: 1, y: 2}
b: &b {x: 3, z: 4}
c: &c {<<: [*a, *b], y: 5}
d: {z: 6, <<: *c}
"""
    assert load_yaml(text)["d"] == {"x": 1, "y": 5, "z": 6}
    with pytest.raises(yaml.YAMLError, match="recursive YAML alias"):
        load_yaml("&a {<<: *a}")
    with pytest.raises(yaml.YAMLError):
        load_yaml("x: !!python/tuple [1, 2]")
    with pytest.raises(yaml.YAMLError, match="unhashable mapping key at line 1"):
        load_yaml("!!seq x: 1")


def test_top_level_merge_cannot_be_edited_as_plain_yaml(tmp_path):
    text = "<<:\n" + "".join("  " + line for line in _SCENE.splitlines(keepends=True))
    path = tmp_path / "merged.yaml"
    path.write_text(text)
    assert load_scene(path).optimize is not None
    with pytest.raises(SceneError, match="YAML merge key"):
        optimize(text)


@pytest.mark.parametrize("problem", ["folder", "bad_parent", "symlink", "hardlink", "missing_parent"])
def test_solved_output_preflight_precedes_the_solve_and_plot(tmp_path, capsys, monkeypatch, problem):
    path = tmp_path / "bench.yaml"
    path.write_text(_SCENE)
    plot, output = tmp_path / "plot.png", tmp_path / "out.yaml"
    plot.write_bytes(b"previous plot")
    if problem == "folder":
        output.mkdir()
    elif problem == "bad_parent":
        output = path / "out.yaml"
    elif problem == "missing_parent":
        output = tmp_path / "missing/out.yaml"
    elif problem == "symlink":
        output.symlink_to(path)
    else:
        output.hardlink_to(path)

    def unexpected(*args, **kwargs):
        pytest.fail("solver ran before the path check")

    monkeypatch.setattr("optomech.optimize.solver.optimize", unexpected)
    assert cli.main(["optimize", str(path), "-o", str(output), "--png", str(plot)]) == 2
    message = f"cannot write solved scene to '{output}'"
    assert message in json.loads(capsys.readouterr().out)["error"]
    if problem != "missing_parent":  # MCP creates missing parent directories.
        with capsys.disabled():
            result = call("optimize_scene", {"scene_path": str(path), "output_path": str(output)})
        assert result.is_error and message in result.content[0].text
    assert path.read_text() == _SCENE and plot.read_bytes() == b"previous plot"


def test_interrupted_yaml_write_preserves_scene_and_plot(tmp_path, capsys, monkeypatch):
    source, output, plot = tmp_path / "bench.yaml", tmp_path / "out.yaml", tmp_path / "plot.png"
    source.write_text(_SCENE)
    output.write_text("previous solution")
    plot.write_bytes(b"previous plot")
    write = Path.write_text

    def interrupted(path, *args, **kwargs):
        write(path, "partial")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", interrupted)
    assert cli.main(["optimize", str(source), "-o", str(output), "--png", str(plot)]) == 2
    assert "disk full" in json.loads(capsys.readouterr().out)["error"]
    with capsys.disabled():
        result = call("optimize_scene", {"scene_path": str(source), "output_path": str(output)})
        assert result.is_error and "disk full" in result.content[0].text
        result = call("save_scene", {"scene_yaml": _SCENE, "path": str(output)})
    assert result.is_error and "disk full" in result.content[0].text
    assert output.read_text() == "previous solution" and plot.read_bytes() == b"previous plot"
    assert set(tmp_path.iterdir()) == {source, output, plot}


def test_solved_outputs_replace_ordinary_files_and_report_final_names(tmp_path, capsys):
    source, output, plot = tmp_path / "bench.yaml", tmp_path / "out.yaml", tmp_path / "plot.png"
    source.write_text(_SCENE)
    output.write_text("previous solution")
    plot.write_bytes(b"previous plot")
    assert cli.main(["optimize", str(source), "-o", str(output), "--png", str(plot)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["solved_scene"] == str(output) and result["png"] == str(plot)
    assert output.read_text() == _SCENE.replace("[104,", "[110,")
    assert plot.read_bytes().startswith(b"\x89PNG")
    nested = tmp_path / "more/solved.yaml"
    with capsys.disabled():
        saved = call("optimize_scene", {"scene_path": str(source), "output_path": str(nested)})
    assert not saved.is_error and nested.read_text() == output.read_text()


@pytest.mark.parametrize("problem", ["symlink", "dangling", "hardlink", "read-only", "directory"])
def test_save_scene_refuses_unsafe_destinations(tmp_path, problem):
    source, output = tmp_path / "existing.yaml", tmp_path / "bench.yaml"
    source.write_text("original")
    if problem == "symlink":
        output.symlink_to(source)
    elif problem == "dangling":
        output.symlink_to(tmp_path / "missing")
    elif problem == "hardlink":
        output.hardlink_to(source)
    elif problem == "read-only":
        output.write_text("original")
        output.chmod(0o444)
    else:
        output.mkdir()
    result = call("save_scene", {"scene_yaml": _SCENE, "path": str(output)})
    assert result.is_error and "cannot write scene" in result.content[0].text
    assert source.read_text() == "original"
    if problem in {"symlink", "dangling"}:
        assert output.is_symlink() and not (tmp_path / "missing").exists()
    elif problem != "directory":
        assert output.read_text() == "original"


def test_save_scene_replaces_a_regular_file_preserving_permissions(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_text("previous")
    path.chmod(0o640)
    result = call("save_scene", {"scene_yaml": _SCENE.rstrip(), "path": str(path)})
    assert not result.is_error and path.read_text() == _SCENE
    assert path.stat().st_mode & 0o777 == 0o640


def test_read_only_plot_prevents_in_place_optimization_before_solving(tmp_path, capsys, monkeypatch):
    scene, plot = tmp_path / "bench.yaml", tmp_path / "plot.png"
    scene.write_text(_SCENE)
    plot.write_bytes(b"original")
    plot.chmod(0o444)

    def unexpected(*args, **kwargs):
        pytest.fail("optimizer ran for a read-only PNG")

    monkeypatch.setattr("optomech.optimize.solver.optimize", unexpected)
    assert cli.main(["optimize", str(scene), "-o", str(scene), "--png", str(plot)]) == 2
    assert "read-only" in json.loads(capsys.readouterr().out)["error"]
    assert scene.read_text() == _SCENE and plot.read_bytes() == b"original"


@pytest.mark.parametrize("failure", ["png", "yaml", "new_png", "concurrent_edit"])
def test_late_optimization_output_errors_preserve_both_originals(tmp_path, capsys, monkeypatch, failure):
    scene, plot = tmp_path / "bench.yaml", tmp_path / "plot.png"
    scene.write_text(_SCENE)
    if failure != "new_png":
        plot.write_bytes(b"previous plot")
    replace = Path.replace

    def fail_publish(self, target):
        if target == (plot if failure == "png" else scene):
            if failure == "concurrent_edit":
                plot.write_bytes(b"another edit")
            raise OSError("rename failed")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_publish)
    assert cli.main(["optimize", str(scene), "-o", str(scene), "--png", str(plot)]) == 2
    assert "rename failed" in json.loads(capsys.readouterr().out)["error"]
    assert scene.read_text() == _SCENE
    if failure == "new_png":
        assert not plot.exists()
    else:
        assert plot.read_bytes() == (b"another edit" if failure == "concurrent_edit" else b"previous plot")


@pytest.mark.parametrize("when", ["after_plot", "before_scene", "after_scene"])
@pytest.mark.parametrize("existing_plot", [True, False])
def test_interrupted_publication_keeps_matching_scene_and_plot(tmp_path, monkeypatch, when, existing_plot):
    from optomech.scene.output import scene_output

    scene, plot = tmp_path / "bench.yaml", tmp_path / "plot.png"
    scene.write_text(_SCENE)
    if existing_plot:
        plot.write_bytes(b"original")
    replace = Path.replace

    def interrupt(self, target):
        if target == scene and when == "before_scene":
            raise KeyboardInterrupt
        result = replace(self, target)
        if (self.name == "image.png" and when == "after_plot") or (target == scene and when == "after_scene"):
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        with scene_output(scene, png=plot) as (staged, image):
            staged.write_text("solved")
            image.write_bytes(b"new")
    committed = when == "after_scene"
    assert scene.read_text() == ("solved" if committed else _SCENE)
    if committed or existing_plot:
        assert plot.read_bytes() == (b"new" if committed else b"original")
    else:
        assert not plot.exists()


@pytest.mark.parametrize("interrupted", [False, True])
def test_failed_plot_rollback_keeps_the_previous_image_for_recovery(tmp_path, monkeypatch, interrupted):
    from optomech.scene.output import scene_output

    scene, plot = tmp_path / "bench.yaml", tmp_path / "plot.png"
    scene.write_text(_SCENE)
    plot.write_bytes(b"original")
    replace = Path.replace

    def fail_rename(self, target):
        if target == scene or self.name == "previous.png":
            if interrupted:
                raise KeyboardInterrupt
            raise OSError("rename failed")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_rename)
    with pytest.raises(KeyboardInterrupt if interrupted else SceneError) as error:
        with scene_output(scene, png=plot) as (staged, image):
            staged.write_text("new")
            image.write_bytes(b"new")
    backup, = tmp_path.glob("*/previous.png")
    if not interrupted:
        assert "original image" in str(error.value) and str(backup) in str(error.value)
    assert backup.read_bytes() == b"original"
    assert scene.read_text() == _SCENE


def test_concurrent_scene_edit_during_plot_publication_survives(tmp_path, monkeypatch):
    from optomech.scene.output import scene_output

    scene, plot = tmp_path / "bench.yaml", tmp_path / "plot.png"
    scene.write_text(_SCENE)
    plot.write_bytes(b"original")
    replace = Path.replace

    def edit_scene(self, target):
        result = replace(self, target)
        if target == plot and self.name == "image.png":
            scene.write_text("concurrent edit")
        return result

    monkeypatch.setattr(Path, "replace", edit_scene)
    with pytest.raises(SceneError, match="file changed"):
        with scene_output(scene, png=plot) as (staged, image):
            staged.write_text("new")
            image.write_bytes(b"new")
    assert scene.read_text() == "concurrent edit" and plot.read_bytes() == b"original"


def test_cli_collision_modes_keep_hardware_blocking(monkeypatch, capsys):
    args = ["trace", str(EXAMPLE.parent / "clipped_beam.yaml")]
    monkeypatch.setattr("optomech.analysis.report.cad_available", lambda: pytest.fail("unexpected CAD probe"))
    assert cli.main([*args, "--no-cad"]) == 0
    approximate = json.loads(capsys.readouterr().out)
    assert approximate["mechanics"]["collision_bodies"]["mode"] == "primitives"
    assert isinstance(approximate["collisions"], list)

    monkeypatch.setattr("optomech.analysis.report.collision_check", lambda *a, **kw: pytest.fail("unexpected check"))
    assert cli.main(args) == 0
    skipped = json.loads(capsys.readouterr().out)
    assert skipped["mechanics"]["collision_bodies"]["mode"] == "skipped"
    assert skipped["collisions"] is None
    assert skipped["blocked"] and skipped["blocked"] == approximate["blocked"]
