"""Run against an installed wheel, from outside the checkout (CI's wheel job): the package data is there and a
scene traces. Not collected by pytest."""

import asyncio
import json
import re
import subprocess
import sys
from importlib.metadata import metadata
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import _optomech_native
import numpy as np
import yaml
from mcp import Client, StdioServerParameters

import optomech
from optomech import scene_from_dict, trace_report
from optomech.parts import catalog


def check_ordered_image():
    # Exercise each platform's scheduler. The small batches cross strip boundaries.
    faces = np.array([[0., .01, 4., 1., 1.5], [4., -.01, 5., 1.5, 1.], [50., 0., 5., 1., 1.]])
    edges = np.linspace(-1., 1., 9)

    def render(batch, workers):
        pixels = np.zeros((8, 8))
        image = (2, 73, 4077, 589., 1, edges, edges, True, True, pixels)
        result = _optomech_native.ordered_trace(faces, -10., 10., 1., 589., 4099, batch, workers, 61, False, image)
        assert result[1] > 0 and result[-2] > 0 and pixels.sum() > 0
        return result[:4], np.asarray(result[4:-1]).tobytes(), pixels.tobytes()

    assert render(31, 1) == render(1024, 4) == render(4099, 2)


check_ordered_image()
root = files("optomech")
assert "site-packages" in str(root), f"not an installed package: {root}"
assert Path(_optomech_native.__file__).parent == Path(str(root)).parent
assert all(find_spec(package) is None for package in ("numba", "llvmlite"))
assert not root.joinpath("engine/frozen").is_dir()
assert root.joinpath("parts/catalog/snapshot.json").is_file()
assert _optomech_native.read_catalog(str(catalog.CATALOG_DIR)) == catalog._sources()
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
with TemporaryDirectory() as directory:
    path = Path(directory) / "lens.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    spot = optomech.geometric_trace(path, ghosts=2)["detectors"]["screen"]
    assert spot["ghosts"]["order_traced"] == 2
    assert spot["rays"] == 50 and round(spot["power"], 6) == report["detectors"]["screen"]["power"]
assert "ghost_order" not in report and "ghosts" not in report["detectors"]["screen"]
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
assert {"native/LICENSE.buchdahl", "THIRD_PARTY_NOTICES.md"} <= set(installed.get_all("License-File", []))
assert installed["Version"] == manifest["version"] == package["version"]
description = installed["Description"] or installed.get_payload()
# The tagged skill and tutorials should launch the version being tested.
for doc in [checkout / "skills/optomech/SKILL.md", checkout / "docs/commands.md", *(checkout / "docs/site").glob("*.md")]:
    for pin in re.findall(r"optomech(?:\[cad\])?==([\w.+-]+)", doc.read_text(encoding="utf-8")):
        assert pin == installed["Version"], f"{doc} pins OptoMech {pin}"
assert f"<!-- mcp-name: {manifest['name']} -->" in description
assert f"/v{manifest['version']}/examples/beam_expander.yaml" in description
assert package["registryType"] == "pypi" and package["transport"]["type"] == "stdio"
assert package["identifier"] == "optomech"
executable = str(Path(sys.executable).with_name(package["identifier"] + (".exe" if sys.platform == "win32" else "")))


async def check_stdio(directory):
    args = [arg["value"] for arg in package["packageArguments"]]
    async with Client(StdioServerParameters(command=executable, args=args)) as client:
        assert "trace_scene" in {tool.name for tool in (await client.list_tools()).tools}
        guide = await client.read_resource("optomech://scene-guide")
        assert guide.contents[0].text.startswith("# Scene format")
        for name in ("beam_expander", "clipped_beam"):
            path = Path(directory) / f"{name}.yaml"
            example = checkout / "examples" / path.name
            source = example
            if name == "clipped_beam":
                source = checkout / "skills/optomech/assets" / path.name
                assert yaml.safe_load(source.read_text(encoding="utf-8")) == yaml.safe_load(example.read_text(encoding="utf-8"))
            path.write_bytes(source.read_bytes())
            command = [executable, "trace", path.name]
            cli = json.loads(subprocess.check_output(command, cwd=directory, timeout=120))
            result = await client.call_tool("trace_scene", {"scene_yaml": path.read_text(encoding="utf-8")})
            assert not result.is_error, result.content
            assert result.structured_content["detectors"] == cli["detectors"]
            if name == "beam_expander":
                assert set(cli["detectors"]) == {"cam_transmitted", "cam_reflected"}
            else:
                assert 0.42 < cli["detectors"]["screen"]["power"] < 0.43
                assert {(b["element"], b["part"]) for b in cli["blocked"]} == {
                    ("L1", "LMR1/M"), ("high_mirror", "TR75/M")
                }
                assert result.structured_content["blocked"] == cli["blocked"]


with TemporaryDirectory() as directory:
    asyncio.run(check_stdio(directory))
print("wheel ok:", optomech.__name__, vendors)
