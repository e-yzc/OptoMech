"""The MCP server: its tools return what the CLI and engine return, and its errors say what to change."""

import json

from physics_bench import EXAMPLE, call

from optomech import load_scene as load_scene_file
from optomech import summarize, trace, trace_report
from optomech.parts import catalog

SCENE_PATH = {"scene_path": str(EXAMPLE)}


def test_mcp_server_offers_the_engine_as_tools():
    import asyncio

    from mcp import Client

    from optomech.mcp_server import server

    async def go():
        async with Client(server) as client:
            return client.instructions, (await client.list_tools()).tools, await client.read_resource("optomech://scene-guide")

    instructions, tools, guide = asyncio.run(go())
    assert {t.name for t in tools} == {"scene_guide", "audit_dimensions", "list_parts", "get_part", "check_scene", "check_convergence", "trace_scene", "beam_profile", "parts_list",
                                       "suggest_mounts", "save_scene", "export_step", "view_scene", "fetch_vendor_files", "audit_parts",
                                       "optimize_scene", "sequential_design", "convert_sequential", "detector_irradiance", "physical_optics",
                                       "pupil_diffraction", "fiber_scan", "audit_lens_file", "import_lens_file"}
    assert all(t.description and len(t.description) > 40 for t in tools)  # an agent chooses tools by these
    assert "scene_guide" in instructions and guide.contents[0].text.startswith("# Scene format")
    assert 'scene_guide(topic="design")' in instructions
    for tool in tools:
        if tool.name in {"scene_guide", "trace_scene", "optimize_scene"}:
            assert "design" in tool.description
    # Every topic file is registered, listed in SCENE.md and served.
    from optomech.mcp_server import _GUIDE, _GUIDE_TOPICS
    assert sorted(_GUIDE_TOPICS) == sorted(p.stem for p in (_GUIDE.parent / "guide").glob("*.md"))
    scene_md = _GUIDE.read_text(encoding="utf-8")
    for name in _GUIDE_TOPICS:
        assert f"`guide/{name}.md`" in scene_md, name
        assert (_GUIDE.parent / "guide" / f"{name}.md").read_text(encoding="utf-8") in guide.contents[0].text, name
    # Polarization is modelled: the instructions say how to turn it on and what it gives, not that there is none.
    assert "There is no polarization" not in instructions
    assert all(w in instructions for w in ("polarization", "waveplate", "faraday_rotator", "polarizing: true",
                                           "two incoherent copies", "stokes_s1"))
    trace_tool = next(t for t in tools if t.name == "trace_scene")
    assert set(trace_tool.input_schema["properties"]) == {"scene_yaml", "scene_path", "rays", "blocking", "vendor_bodies",
                                                                 "ghosts", "min_child_power", "allow_large", "power_balance",
                                                                 "field_quality", "collisions"}


def test_mcp_trace_matches_the_engine():
    scene = load_scene_file(EXAMPLE)
    direct = summarize(scene, trace(scene))
    expected = json.loads(json.dumps(direct))
    assert trace_report(scene) == direct
    for arguments in ({"scene_yaml": EXAMPLE.read_text()}, SCENE_PATH):
        got = call("trace_scene", {**arguments, "collisions": "auto"})
        assert not got.is_error and got.structured_content == expected
    fewer = call("trace_scene", {**SCENE_PATH, "rays": 20}).structured_content
    assert fewer["rays_launched"] == 20
    ghosted = summarize(scene, trace(scene, ghost_order=2))
    assert call("trace_scene", {**SCENE_PATH, "ghosts": 2, "collisions": "auto"}).structured_content == json.loads(json.dumps(ghosted))
    scene.ghost_order = 1
    assert trace_report(scene) == summarize(scene, trace(scene, ghost_order=1))
    assert trace_report(scene, ghosts=2) == ghosted
    assert trace_report(scene, ghosts=0) == direct


def test_progressive_field_previews(tmp_path, capsys, monkeypatch):
    import asyncio

    import yaml
    from mcp import Client
    from physics_bench import det, gaussian

    from optomech import cli
    from optomech.analysis import report
    from optomech.mcp_server import server

    path = tmp_path / "beam.yaml"
    path.write_text(yaml.safe_dump({"sources": [gaussian(.5, rays=200)], "elements": [det(100)]}))
    scene = load_scene_file(path)
    full = trace_report(scene, collisions="skipped")

    def unexpected_fit(*_):
        raise AssertionError("Fast field reports must not compute beam fits.")

    with monkeypatch.context() as patch:
        patch.setattr(report, "measured_beam", unexpected_fit)
        fast = trace_report(scene, field_quality="fast", collisions="skipped")
    assert fast["provisional"] and fast["field_quality"] == "fast"
    assert fast["detectors"]["det"]["wave"]["deferred_moments"]
    assert "m2" in full["detectors"]["det"]["wave"]
    previews = []
    assert trace_report(scene, field_quality="progressive", on_preview=previews.append, collisions="skipped") == full
    assert previews == [fast]  # completing the fit must not mutate a saved preview

    async def compare(tool, args, **kwargs):
        messages = []

        async def receive(progress, total, message):
            messages.append(json.loads(message))

        assert cli.main([*args, "--field-quality", "progressive"]) == 0
        output = capsys.readouterr()
        async with Client(server) as client:
            result = await client.call_tool(tool, dict(scene_path=str(path), field_quality="progressive", **kwargs),
                                            progress_callback=receive)
        assert messages == [json.loads(output.err)]
        assert result.structured_content == json.loads(output.out)
        return result.structured_content

    assert asyncio.run(compare("trace_scene", ["trace", str(path)])) == json.loads(json.dumps(full))
    beam = asyncio.run(compare("beam_profile", ["beam", str(path), "det", "--batch-size", "17"], detector="det", batch_size=17))
    assert beam["wave"] == full["detectors"]["det"]["wave"]


def test_mcp_errors_say_what_to_change():
    text = EXAMPLE.read_text()
    unknown = call("trace_scene", {"scene_yaml": text.replace("LA1131-A", "LA9999")})
    assert unknown.is_error and "unknown part 'LA9999'" in unknown.content[0].text and "LA1509" in unknown.content[0].text
    neither = call("trace_scene")
    assert neither.is_error and "exactly one of 'scene_yaml'" in neither.content[0].text
    assert "not valid YAML" in call("check_scene", {"scene_yaml": "sources: [\n"}).content[0].text
    assert "Kinds in the catalog" in call("list_parts", {"kind": "laser"}).content[0].text
    # a collision is a diagnostic in a result, not an error: the report's own check is
    # test_cad.py::test_report_and_export_share_the_collision_check, and results pass through MCP whole
    # (test_mcp_trace_matches_the_engine)


def test_mount_suggestions_match_cli(tmp_path, capsys):
    from optomech.cli import main
    from optomech.view.workspace import Workspace

    path = tmp_path / Workspace(tmp_path).create({"name": "Focus", "template": "focus"})["file"]
    before = path.read_bytes()
    assert main(["mounts", str(path), "Camera"]) == 0
    cli = json.loads(capsys.readouterr().out)
    suggested = call("suggest_mounts", {"scene_path": str(path), "names": ["Camera"]})
    assert suggested.structured_content == cli
    assert cli["items"][0]["mount"]["adapter"] == "AE4M6M"
    assert path.read_bytes() == before


def test_mcp_catalog_and_parts_list():
    lenses = []
    offset = 0
    while offset is not None:
        page = call("list_parts", {"kind": "lens", "vendor": "thorlabs", "offset": offset}).structured_content
        assert len(page["parts"]) <= 20
        lenses.extend(page["parts"])
        offset = page["next_offset"]
    assert len(lenses) == page["total"]
    listed = {p["part_number"] for p in lenses}  # the vendor's lenses and nothing else, whatever the catalog holds
    assert listed == {r["part_number"] for r in catalog.list_parts("lens", "Thorlabs")}
    assert {"LA1131", "LA1131-A", "LC1715-C", "AC254-030-A", "LJ1821L1-A", "AL1225-B"} <= listed
    assert all(p["orderable"] for p in lenses)
    generated = call("list_parts", {"kind": "mount", "vendor": "Generic"}).structured_content["parts"]
    assert {p["part_number"] for p in generated} == {
        "GLM-25", "GLM-12", "GKM-25", "GKM-12", "GCM-25", "GCH-25", "GRM-25", "GHC-25", "GCM-12",
        "GKM-25T", "GKM-50", "GPT-25", "GXY-12", "GXY-25", "GAX-12", "GXYZ-12", "GXYZ-25", "GLM-50", "GRM-12",
    }
    assert not any(p["orderable"] for p in generated)
    error = call("list_parts", {"vendor": "Acme"})
    assert error.is_error and error.content[0].text.endswith("Vendors in the catalog: " + ", ".join(catalog.vendors()))
    la1131 = next(p for p in lenses if p["part_number"] == "LA1131")
    assert la1131["specs"]["efl"] == 49.8 and la1131["specs"]["r2"] == "inf" and "step" not in la1131["specs"]
    assert call("get_part", {"part_number": "km100"}).structured_content["specs"]["adjust_range_deg"] == 4.0
    items = call("parts_list", SCENE_PATH).structured_content["items"]
    assert {i["part_number"]: i["quantity"] for i in items}["CS165MU/M"] == 2
    checked = call("check_scene", SCENE_PATH).structured_content
    assert checked["ok"] and checked["table"] == "MB4560/M" and len(checked["elements"]) == 6


def test_mcp_save_scene_checks_before_writing(tmp_path):
    target = tmp_path / "bench" / "scene.yaml"
    bad = call("save_scene", {"scene_yaml": "sources: []\nelements: []\n", "path": str(target)})
    assert bad.is_error and "no sources" in bad.content[0].text and not target.exists()
    text = EXAMPLE.read_text()
    assert call("save_scene", {"scene_yaml": text, "path": str(tmp_path / "scene.txt")}).is_error
    saved = call("save_scene", {"scene_yaml": text, "path": str(target)})
    assert not saved.is_error and target.read_text() == text
    assert call("trace_scene", {"scene_path": str(target)}).structured_content["diagnostics"] == []


def test_mcp_view_scene_serves_the_page(capsys):
    import socket
    import urllib.request

    from optomech import mcp_server

    with socket.socket() as s:  # a port nothing else is using
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = mcp_server.view_scene(str(EXAMPLE), port=port)
    assert out == {"url": f"http://localhost:{port}", "watching": str(EXAMPLE.resolve()), "already_open": False}
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through HTTP_PROXY
    page = direct.open(out["url"], timeout=10).read().decode()
    assert "OptoMech viewer" in page
    assert capsys.readouterr().out == ""  # stdout is the server's JSON-RPC channel: the viewer says nothing on it
    assert mcp_server.view_scene(str(EXAMPLE), port=port)["already_open"] is True
    fast = mcp_server.view_scene(str(EXAMPLE), port=port, field_quality="fast")
    assert fast == {**out, "already_open": True, "url": out["url"] + "/?field_quality=fast"}


def test_mcp_view_scene_on_port_0_gives_the_port_bound_and_refuses_ports_it_cannot_open(tmp_path):
    import shutil
    import socket
    import urllib.request

    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    from optomech import mcp_server

    scene = tmp_path / "bench.yaml"
    shutil.copy(EXAMPLE, scene)
    out = mcp_server.view_scene(str(scene), port=0)
    port = int(out["url"].rsplit(":", 1)[1])
    assert port > 0 and out["already_open"] is False
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    assert direct.open(out["url"], timeout=10).status == 200
    assert mcp_server.view_scene(str(scene), port=0) == {**out, "already_open": True}
    large = mcp_server.view_scene(str(scene), port=0, allow_large=True)
    assert large["url"] != out["url"] and not large["already_open"]
    assert mcp_server.view_scene(str(scene), port=0, allow_large=True) == {**large, "already_open": True}
    assert mcp_server.view_scene(str(scene), port=0) == {**out, "already_open": True}
    with pytest.raises(ToolError, match="allow_large=False"):
        mcp_server.view_scene(str(scene), port=port, allow_large=True)
    with pytest.raises(ToolError, match="allow_large=True"):
        mcp_server.view_scene(str(scene), port=int(large["url"].rsplit(":", 1)[1]))
    other = tmp_path / "other.yaml"
    shutil.copy(EXAMPLE, other)
    with pytest.raises(ToolError, match="already shows"):
        mcp_server.view_scene(str(other), port=port)
    for bad in (-1, 65536):
        with pytest.raises(ToolError, match="'port' must be"):
            mcp_server.view_scene(str(other), port=bad)
    with socket.socket() as s:  # a port another program holds
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(ToolError, match=rf"could not open the viewer on port {s.getsockname()[1]}"):
            mcp_server.view_scene(str(other), port=s.getsockname()[1])


def test_mcp_server_works_over_stdio():
    got = call("trace_scene", {**SCENE_PATH, "rays": 20}, over_stdio=True)
    assert not got.is_error and got.structured_content["diagnostics"] == []
    assert got.structured_content["detectors"]["cam_reflected"]["collimated"] is True


def test_mcp_optimize_scene(tmp_path):
    scene = """\
sources:
  - {name: src, type: collimated, position: [0, 0, 0], axis: [1, 0, 0], diameter: 4, wavelength_nm: 633, rays: 100}
elements:
  - {name: O, type: ideal_lens, focal_length: 100, diameter: 10, position: [10, 0, 0], axis: [1, 0, 0]}
  - {name: det, type: detector, diameter: 5, position: [104, 0, 0], axis: [1, 0, 0]}
"""
    block = "optimize:\n  variables: [{of: det, vary: x, range: 20}]\n  targets: [{at: det, measure: rms_radius_mm}]\n"
    target = tmp_path / "solved.yaml"
    got = call("optimize_scene", {"scene_yaml": scene + block, "output_path": str(target)})
    assert not got.is_error and got.structured_content["all_targets_met"]
    assert got.structured_content["scene_yaml"] == target.read_text() == (scene + block).replace("[104, 0, 0]", "[110, 0, 0]")
    missing = call("optimize_scene", {"scene_yaml": scene})
    assert missing.is_error and "has no 'optimize' block" in missing.content[0].text


def test_mcp_design_guide_examples(capsys):
    """An installed MCP client can obtain the examples without a checkout."""
    import re
    import runpy

    import pytest

    base = EXAMPLE.parent
    guide = call("scene_guide", {"topic": "design"}).content[0].text
    scene, = re.findall(r"```yaml\n(.*?)```", guide, re.S)
    custom, _ = re.findall(r"```python\n(.*?)```", guide, re.S)
    assert scene == (base / "worst_field.yaml").read_text()
    assert custom == (base / "custom_focus.py").read_text()
    solved = call("optimize_scene", {"scene_yaml": scene, "search_report": True}).structured_content
    assert solved["search"]["history"][-1]["rays"] == solved["rays_traced"]
    assert solved["converged"] and solved["feasible"] and solved["valid"]
    assert solved["objective"] == pytest.approx(0.21773, abs=5e-6)
    report = call("trace_scene", {"scene_yaml": solved["scene_yaml"]}).structured_content
    assert report["rays_launched"] == 6
    assert report["detectors"]["camera"]["rms_radius_mm"] == pytest.approx(2.011817, abs=1e-6)
    runpy.run_path(str(base / "custom_focus.py"), run_name="__main__")
    output = capsys.readouterr().out
    assert "11.2000 mm" in output and "10.8169 mm" in output


def test_sequential_design_export_and_errors():
    from pathlib import Path

    import yaml

    from optomech import scene_from_dict

    example = Path(__file__).parents[2] / "examples/sequential/pair.yaml"
    for args in ({"scene_yaml": example.read_text()}, {"scene_path": str(example)}):
        traced = call("sequential_design", {**args, "rays": 31, "batch_size": 7})
        assert traced.structured_content["rays_per_wavelength"] == 31
        assert len(traced.structured_content["by_source"]) == 3
        result = call("sequential_design", {**args, "export_only": True})
        assert not result.is_error
        bench = scene_from_dict(yaml.safe_load(result.structured_content["bench_yaml"]))
        assert bench.elements[-1].position[0] == 56
    design = call("sequential_design", {"scene_path": str(example), "optimize": True, "imaging": True,
                                        "samples": 64, "defocus_mm": [0.], "weights": [0, 1, 0]}).structured_content
    assert yaml.safe_load(design["prescription_yaml"])["lenses"][-1]["gap_after"] == design["image_gap_mm"]
    assert design["imaging"]["through_focus"][0]["defocus_mm"] == 0
    assert call("sequential_design", {"scene_yaml": "bad: ["}).is_error


def test_cli_answers_a_malformed_value_with_json_and_exit_2(tmp_path, capsys):
    from optomech import cli

    bad = tmp_path / "bad.yaml"
    bad.write_text(EXAMPLE.read_text().replace("position: [50, 0, 75]", "position: [50, .nan, 75]", 1))
    assert cli.main(["trace", str(bad)]) == 2
    assert "element 'L1': 'position'" in json.loads(capsys.readouterr().out)["error"]
    for argv in (["trace", str(tmp_path)], ["trace", str(EXAMPLE), "--max-bounces", "-3"]):  # a folder; no bounces
        assert cli.main(argv) == 2 and "error" in json.loads(capsys.readouterr().out)


def test_a_trace_too_large_is_refused_unless_allowed(monkeypatch, capsys):
    """Above the memory a trace takes without asking, the CLI and the tool refuse it, naming the source, the rays and
    the estimate and how to go ahead; --allow-large and allow_large trace it. The limit is lowered so that 20 rays
    are over it, and the trace is a stand-in that reports the rays it was given."""
    from optomech import cli
    from optomech.cli import analysis as cli_analysis
    from optomech.mcp import analysis as mcp_analysis
    from optomech.scene import build

    monkeypatch.setattr(build, "TRACE_BYTES_MAX", 1e5)
    for module in (cli_analysis, mcp_analysis):
        monkeypatch.setattr(module, "trace", lambda scene, **kw: scene)
        monkeypatch.setattr(module, "summarize", lambda scene, res, **kw: {"rays_launched": sum(s.rays for s in res.sources)})
    assert cli.main(["trace", str(EXAMPLE), "--rays", "20"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert all(w in error for w in ("source 'HeNe'", "20 rays", "GB", "--allow-large", "allow_large: true"))
    assert cli.main(["trace", str(EXAMPLE), "--rays", "20", "--allow-large"]) == 0
    assert json.loads(capsys.readouterr().out)["rays_launched"] == 20
    refused = call("trace_scene", {**SCENE_PATH, "rays": 20})
    assert refused.is_error and "allow_large: true" in refused.content[0].text
    allowed = call("trace_scene", {**SCENE_PATH, "rays": 20, "allow_large": True})
    assert not allowed.is_error and allowed.structured_content["rays_launched"] == 20


def test_mcp_reads_the_same_home_relative_path_it_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    path = "~/bench.yaml"
    assert not call("save_scene", {"scene_yaml": EXAMPLE.read_text(), "path": path}).is_error
    assert (tmp_path / "bench.yaml").exists()
    for tool in ("check_scene", "trace_scene", "parts_list"):
        result = call(tool, {"scene_path": path})
        assert not result.is_error, result.content


def test_step_output_cannot_replace_input_yaml(tmp_path, capsys):
    from optomech import cli

    scene = tmp_path / "bench.yaml"
    scene.write_text(EXAMPLE.read_text())
    link = tmp_path / "alias.step"
    link.symlink_to(scene)
    for target in (scene, link):
        assert cli.main(["step", str(scene), "-o", str(target)]) == 2
        assert "step" in json.loads(capsys.readouterr().out)["error"].lower()
        result = call("export_step", {"scene_path": str(scene), "output_path": str(target)})
        assert result.is_error and "step" in result.content[0].text.lower()
        assert scene.read_text() == EXAMPLE.read_text()


def test_catalog_search_and_guide_topics():
    page = call("list_parts", {"search": "la1131", "limit": 1}).structured_content
    assert page["total"] >= 2 and page["next_offset"] == len(page["parts"]) == 1
    assert "LA1131" in page["parts"][0]["part_number"]
    assert call("list_parts", {"limit": 0}).is_error
    assert call("list_parts", {"offset": -1}).is_error
    main = call("scene_guide").content[0].text
    detail = call("scene_guide", {"topic": "report"}).content[0].text
    full = call("scene_guide", {"topic": "all"}).content[0].text
    assert full.startswith(main) and detail in full and detail not in main
    assert call("scene_guide", {"topic": "../report"}).is_error


def test_mcp_folded_guide_example(capsys):
    import re
    import runpy

    script = EXAMPLE.parent / "folded_imaging.py"
    guide = call("scene_guide", {"topic": "folded"}).content[0].text
    example, = re.findall(r"```python\n(.*?)```", guide, re.S)
    assert example == script.read_text()
    runpy.run_path(str(script), run_name="__main__")
    output = capsys.readouterr().out
    assert output.count("15 image hits") == 2
    assert "134.3484 mm" in output and "0.00556 mm" in output


def test_mcp_convex_support_guide():
    import re

    guide = call("scene_guide", {"topic": "aiming"}).content[0].text
    example, = re.findall(r"```yaml\n(.*?)```", guide, re.S)
    trace_result = call("trace_scene", {"scene_yaml": example})
    assert not trace_result.is_error, trace_result.content
    assert trace_result.structured_content["detectors"]["camera"]["power"] == 0.5


def test_sequential_surface_focus():
    from pathlib import Path

    example = Path(__file__).parents[2] / "examples/sequential/doublet.yaml"
    result = call("sequential_design", {"scene_path": str(example), "optimize": True, "focus_gap_mm": [10, 200]})
    assert not result.is_error
    report = result.structured_content
    assert "bench_yaml" not in report
    assert "sequential-surfaces" in report["prescription_yaml"]
    assert report["optimization"]["rms_mm"] < 0.01


def test_surface_aiming_and_imaging_mcp():
    from pathlib import Path

    example = Path(__file__).parents[2] / "examples/sequential/doublet.yaml"
    result = call("sequential_design", {"scene_path": str(example), "optimize": True, "focus_gap_mm": [10, 200],
                                        "aiming": "iterative", "imaging": True, "samples": 96, "field_deg": [1, -2]})
    assert not result.is_error
    report = result.structured_content
    assert report["fields"][0]["by_source"]["source_1"]["aiming"]["failed"] == 0
    assert report["imaging"]["field_deg"] == [1, -2]
    assert "aiming: iterative" in report["prescription_yaml"]
