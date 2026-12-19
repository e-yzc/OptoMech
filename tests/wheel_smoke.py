"""Run against an installed wheel, from outside the checkout (CI's wheel job): the package data is there and a
scene traces. Not collected by pytest."""

from importlib.resources import files
from importlib.util import find_spec

import optomech
from optomech import scene_from_dict, trace_report
from optomech.parts import catalog

root = files("optomech")
assert "site-packages" in str(root), f"not an installed package: {root}"
for name in ("scene/SCENE.md", "scene/guide/polarization.md", "view/static/index.html", "view/static/catalog.html",
             "parts/materials.yaml"):
    assert root.joinpath(name).is_file(), name
vendors = {v: len(catalog.list_parts(vendor=v)) for v in catalog.vendors()}
assert vendors.get("Thorlabs", 0) > 500 and vendors.get("Generic", 0) > 900, vendors
scene = scene_from_dict({
    "sources": [{"name": "s", "type": "collimated", "position": [0, 0, 0], "axis": [1, 0, 0], "diameter": 5,
                 "wavelength_nm": 633, "rays": 50}],
    "elements": [{"name": "lens", "part": "LA1509-A", "position": [50, 0, 0], "axis": [1, 0, 0]},
                 {"name": "screen", "type": "detector", "position": [150, 0, 0], "axis": [1, 0, 0], "diameter": 10}]})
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
assert report["detectors"]["screen"]["rays"] == 50, report["detectors"]["screen"]
print("wheel ok:", optomech.__name__, vendors)
