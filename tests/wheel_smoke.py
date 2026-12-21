"""Run against an installed wheel, from outside the checkout (CI's wheel job): the package data is there and a
scene traces. Not collected by pytest."""

import asyncio
import json
import subprocess
import sys
from importlib.metadata import metadata
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from mcp import Client, StdioServerParameters

import optomech
from optomech import scene_from_dict, trace_report
from optomech.parts import catalog

root = files("optomech")
assert "site-packages" in str(root), f"not an installed package: {root}"
for name in ("scene/SCENE.md", "scene/guide/polarization.md", "view/static/index.html", "view/static/catalog.html",
             "view/static/three/three.module.min.js", "view/static/three/LICENSE",
             "view/static/three/OrbitControls.js", "view/static/three/CSS2DRenderer.js",
             "view/static/mounts.js", "view/static/mounts.css", "parts/materials.yaml"):
    assert root.joinpath(name).is_file(), name
vendors = {v: len(catalog.list_parts(vendor=v)) for v in catalog.vendors()}
assert vendors.get("Thorlabs", 0) > 500 and vendors.get("Generic", 0) > 900, vendors
data = {
    "sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 5,
                 "wavelength_nm": 633, "rays": 50}],
    "elements": [{"name": "lens", "part": "LA1509-A", "position": [50, 0, 0], "axis": [1, 0, 0]},
                 {"name": "screen", "type": "detector", "position": [150, 0, 0], "axis": [1, 0, 0], "diameter": 10}]}
scene = scene_from_dict(data)
report = trace_report(scene)
assert report["ghost_order"] == 2
if find_spec("build123d") is None:
    assert report["mechanics"]["collision_bodies"]["mode"] == "primitives"
    assert any("CAD is unavailable" in msg for msg in report["diagnostics"])
    pair = scene_from_dict({
        "sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0],
                     "diameter": 1, "wavelength_nm": 633, "rays": 5}],
        "elements": [{"name": name, "type": "detector", "position": [10, a, a], "axis": [1, 0, 0],
                      "diameter": 10} for name, a in (("d1", 0), ("d2", 8))]})
    overlapping = trace_report(pair)
    assert overlapping["mechanics"]["collision_bodies"]["mode"] == "primitives"
    assert len(overlapping["collisions"]) == 1
else:
    from optomech.parts.audit import part_audit

    assert report["mechanics"]["collision_bodies"]["mode"] == "cad"
    preview = part_audit("KM100", meshes=True)
    assert preview.get("meshes", {}).get("model", {}).get("indices"), preview.get("preview")
assert report["detectors"]["screen"]["rays"] == 50, report["detectors"]["screen"]

# Launch the installed entry point exactly as a stdio client would, without importing the checkout.
checkout = Path(__file__).resolve().parents[1]
manifest = json.loads((checkout / "server.json").read_text())
package, = manifest["packages"]
installed = metadata("optomech")
assert installed["Version"] == manifest["version"] == package["version"]
assert f"<!-- mcp-name: {manifest['name']} -->" in installed.get_payload()
assert f"/v{manifest['version']}/examples/beam_expander.yaml" in installed.get_payload()
assert package["registryType"] == "pypi" and package["transport"]["type"] == "stdio"
assert package["identifier"] == "optomech"
executable = str(Path(sys.executable).with_name(package["identifier"]))


async def check_stdio(directory):
    args = [arg["value"] for arg in package["packageArguments"]]
    async with Client(StdioServerParameters(command=executable, args=args)) as client:
        assert "trace_scene" in {tool.name for tool in (await client.list_tools()).tools}
        guide = await client.read_resource("optomech://scene-guide")
        assert guide.contents[0].text.startswith("# Scene format")
        for name in ("beam_expander", "clipped_beam"):
            path = Path(directory) / f"{name}.yaml"
            path.write_bytes((checkout / "examples" / path.name).read_bytes())
            if name == "clipped_beam":
                skill_scene = checkout / "skills/optomech/assets" / path.name
                assert yaml.safe_load(skill_scene.read_text()) == yaml.safe_load(path.read_text())
            cli = json.loads(subprocess.check_output([executable, "trace", str(path)], timeout=120))
            result = await client.call_tool("trace_scene", {"scene_yaml": path.read_text()})
            assert not result.is_error, result.content
            assert result.structured_content["detectors"] == cli["detectors"]
            if name == "beam_expander":
                assert set(cli["detectors"]) == {"cam_transmitted", "cam_reflected"}
            else:
                assert 0.42 < cli["detectors"]["screen"]["power"] < 0.43


with TemporaryDirectory() as directory:
    asyncio.run(check_stdio(directory))
print("wheel ok:", optomech.__name__, vendors)
