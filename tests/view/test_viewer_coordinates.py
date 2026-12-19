"""Physical bench coordinates for viewer geometry, notes and measurements."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import yaml
from physics_bench import CHIEF_ONLY, EXAMPLE

from optomech import scene_from_dict
from optomech.view import server as viewer


def _optic(**spec):
    source = {**CHIEF_ONLY, "wavelength_nm": 785}
    return scene_from_dict({"sources": [source], "elements": [
        {"name": "X", "position": [50, 0, 0], "axis": [1, 0, 0], **spec}]}).elements[0]


@pytest.mark.parametrize("spec, thickness", [
    ({"type": "beamsplitter", "diameter": 25, "thickness": 4.5}, 4.5), ({"part": "BSW05"}, 3.0),
])
def test_viewer_draws_the_full_splitter_substrate_behind_its_face(spec, thickness):
    plate = _optic(**spec)
    assert viewer._span(plate) == (-thickness, 0.0)
    assert min(z for r, z in viewer._profile(plate)) == -thickness


def test_cylindrical_lens_mesh_extends_beyond_the_clear_aperture():
    lens = _optic(type="lens", diameter=20, clear_aperture=12, thickness=4, material=1.5, r1=50, r2=0, cylinder_deg=0)
    mesh = np.array(viewer._lens_mesh(lens)["positions"]).reshape(-1, 3)
    assert lens.surfaces[0].aperture_radius == 6
    assert np.ptp(mesh[:, :2], axis=0) == pytest.approx([20, 20])


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_schematic_measurements_and_note_pins_use_world_coordinates():
    """Run the page's tool handlers without WebGL, stubbing the 3D vector and form controls they use."""
    html = viewer._PAGE.read_text(encoding="utf-8")

    def function(name):
        start = html.index(f"function {name}(")
        return html[start:html.index("\n}", start) + 2]

    bench = yaml.safe_load(EXAMPLE.read_text())
    script = "\n".join(function(f) for f in ("num", "schematicPlace", "physicalPick", "measurePick",
                                              "clearMeasures", "showBench", "startNote"))
    constants = next(line for line in html.splitlines() if line.startswith("const SCHEMATIC_ZONE"))
    script += "\n" + constants + "\nconst bench = " + json.dumps(bench) + ";\n"
    script += """
const assert = require('assert').strict;
class Vector3 {
  constructor(x, y, z) { Object.assign(this, {x, y, z}); }
  toArray() { return [this.x, this.y, this.z]; }
  clone() { return new Vector3(...this.toArray()); }
  sub(b) { return new Vector3(this.x - b.x, this.y - b.y, this.z - b.z); }
  length() { return Math.hypot(this.x, this.y, this.z); }
}
const THREE = { Vector3, MathUtils: { radToDeg: x => x * 180 / Math.PI } };
const noop = () => {}, drawMeasures = noop, switchTab = noop, setMode = noop, stepped = noop;
const h = () => ({focus: noop}), $ = () => ({replaceChildren: noop});
let view = 'schematic', mode = 'distance', pending = [], measures = [], snapCentre = false;
let lastData, shownVersion, down, draft, shown;
showBench({...bench, version: 'v1'});
const place = schematicPlace(bench);
const picks = bench.elements.slice(0, 2).map(e => ({
  kind: 'element', name: e.name, point: new Vector3(...place(e.position))
}));
const [l1, l2] = picks;
assert.ok(l2.point.x - l1.point.x < 43);
const free = {kind: 'point', point: new Vector3(0, 0, 0)};
measurePick(free); startNote(free);
assert.equal(pending.length, 0);
assert.equal(draft, undefined);
measurePick(l1); measurePick(l2);
assert.equal(measures[0].text, '148.371 mm');
startNote(l2);
assert.deepEqual(draft.note.anchor.at_mm, [198.371, 0, 75]);
draft.textarea.value = 'keep my text';
measurePick(l1);
showBench({...bench, version: 'v2'});
assert.equal(measures.length, 0);
assert.equal(pending.length, 0);
startNote(l1);
assert.equal(draft.textarea.value, 'keep my text');
assert.equal(draft.version, 'v2');
view = 'top'; snapCentre = true;
showBench({...bench, version: 'poll1', bench_version: 'step1'});
measurePick(l1);
showBench({...bench, version: 'poll2', bench_version: 'step1'});
measurePick(l2);
assert.equal(measures[0].text, '148.371 mm');
showBench({...bench, version: 'poll3', bench_version: 'step2'});
assert.equal(measures.length, 0);
assert.equal(physicalPick(free, false), free);
"""
    subprocess.run(["node", "-"], input=script, text=True, check=True)
