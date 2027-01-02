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
from optomech.view.assets import page_source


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
def test_catalog_placement_inverts_spacing_and_snaps_to_real_chief_path():
    directory = viewer._PAGE.parent
    picker = (directory / "bench/projection.js").read_text(encoding="utf-8")
    drag = (directory / "bench/interaction.js").read_text(encoding="utf-8")
    script = drag[drag.index("export function unprojectDiagram"):drag.index("export function installDrag")]
    script += picker[picker.index("function benchPose"):picker.index("export { benchPose")]
    script += """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const camera = new THREE.OrthographicCamera(0,100,50,-50,.1,1000);
camera.position.z = 200;
camera.updateMatrixWorld();
const place = ([x,y,z]) => [x<=10 ? x : 10+(x-10)/2,y,z];
const diagram = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(0,0,10), new THREE.Vector3(60,0,65)
]));
diagram.userData.rows = [[0,0,10,110,0,65,633,0,0]];
const api = {bench:()=>({view:'schematic',camera,place,diagram}),
  canvas:{getBoundingClientRect:()=>({left:0,top:0,width:100,height:100})}};
const event = {clientX:30,clientY:51};
const pose = rayReference(benchPose(api,event,[10,2,75]));
assert.ok(Math.abs(pose.position[0]+pose.axis[0]*pose.distance-50)<1e-6);
assert.ok(Math.abs(pose.position[2]+pose.axis[2]*pose.distance-35)<1e-6);
assert.ok(Math.abs(pose.length-Math.hypot(110,55))<1e-6);
const folded = rayReference({segment:[30,40,75,30,-60,75],t:.25});
assert.deepEqual(folded,{position:[30,40,75],axis:[0,-1,0],length:100,distance:25});
assert.ok(Math.abs(pose.axis[2]-1/Math.sqrt(5))<1e-6);
const free = benchPose(api,{...event,altKey:true},[10,2,75]);
assert.ok(Math.abs(free.position[0]-50)<1e-6);
assert.ok(Math.abs(free.position[1]+1)<1e-6);
assert.equal(free.position[2],75);
const disabled = {...api,bench:()=>({...api.bench(),snapping:false})};
assert.deepEqual(benchPose(disabled,event,[10,2,75]),free);
assert.equal(benchPose(api,event,[10,2,75],2).segment,undefined);
assert.ok(benchPose(api,event,[10,2,35],2).segment);
diagram.userData.rows[0][8] = 1;
assert.deepEqual(benchPose(api,event,[10,2,75]),free);
// A closer-to-camera ray 5 pixels away must not steal the snap from one directly under the cursor.
diagram.geometry = new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(0,4,90), new THREE.Vector3(60,4,90),
  new THREE.Vector3(0,-1,20), new THREE.Vector3(60,-1,20)
]);
diagram.userData.rows = [[0,4,90,110,4,90,633,0,0],[0,-1,20,110,-1,20,633,0,0]];
assert.equal(benchPose(api,event,[10,2,75]).segment[2],20);
assert.equal(benchPose(api,{...event,clientY:65},[10,2,75]).segment,undefined);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, cwd=directory, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_schematic_measurements_and_note_pins_use_world_coordinates():
    """Run the page's tool handlers without WebGL, stubbing the 3D vector and form controls they use."""
    html = page_source("index.html")

    def function(name):
        start = html.index(f"function {name}(")
        return html[start:html.index("\n}", start) + 2]

    bench = yaml.safe_load(EXAMPLE.read_text())
    script = (viewer._PAGE.parent / "bench/measures.js").read_text().replace("export ", "")
    script += "\n".join(function(f) for f in ("num", "schematicPlace", "previewPosition", "physicalPick", "updateModeHint",
                                               "measurePick", "reading", "showBench", "startNote"))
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
const trialDrafts = null, drafts = new Map();
const noop = () => {}, switchTab = noop, setMode = noop, stepped = noop;
const window = {addEventListener:noop};
const drawMeasures = () => { measures = rulers.list().map(reading); };
const rulers = dimensions({remember:noop,refresh:drawMeasures,status:noop});
const h = () => ({focus: noop}), $ = () => ({replaceChildren: noop});
let view = 'schematic', mode = 'distance', pending = [], measures = [], snapping = false;
let lastData, shownVersion, down, draft, shown, ghostPreference;
bench.report = {};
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
drawMeasures();
assert.equal(measures.length, 0);
assert.equal(pending.length, 0);
startNote(l1);
assert.equal(draft.textarea.value, 'keep my text');
assert.equal(draft.version, 'v2');
view = 'top'; snapping = true;
showBench({...bench, version: 'poll1', bench_version: 'step1'});
measurePick(l1);
showBench({...bench, version: 'poll2', bench_version: 'step1'});
measurePick(l2);
assert.equal(measures[0].text, '148.371 mm');
showBench({...bench, version: 'poll3', bench_version: 'step2'});
drawMeasures();
assert.equal(measures.length, 0);
assert.equal(physicalPick(free, false), free);
const key = JSON.stringify(['elements',l1.name]);
drafts.set(key,{position:['60','0','75']});
assert.equal(physicalPick(l1,false), l1);
for (view of ['top','schematic']) {
  measurePick(l1); measurePick(l2);
  assert.equal(measures.at(-1).text, '138.371 mm');
}
drafts.set(key,{position:['','0','75']});
assert.equal(physicalPick(l1,true).point.x,50);
const source = bench.sources[0];
drafts.set(JSON.stringify(['sources',source.name]),{position:['15','22','30']});
assert.deepEqual(physicalPick({name:source.name},true).point.toArray(),[15,22,30]);
"""
    subprocess.run(["node", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_persistent_measurements_follow_drafts_and_survive_reopen():
    html = page_source("index.html")
    script = (viewer._PAGE.parent / "bench/measures.js").read_text()
    for name in ("num", "previewPosition", "physicalPick", "updateModeHint", "measurePick", "reading", "history"):
        start = html.index(f"function {name}(")
        script += html[start:html.index("\n}", start) + 2] + "\n"
    script += html[html.index("const pendingHistory"):html.index("function previewPosition(")]
    script += """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const storage = new Map(), listeners = [], trialDrafts = null, drafts = new Map();
const window = {frameElement:{dataset:{measureKey:'design'}},addEventListener:(_,fn)=>listeners.push(fn)};
const localStorage = {getItem:key=>storage.get(key),setItem:(key,v)=>storage.set(key,v),removeItem:key=>storage.delete(key)};
const lastData = {editor:{},table:{top_z:5},elements:[{name:'A',position:[3,0,10]},{name:'B',position:[3,4,10]}],
  sources:[{name:'Laser',position:[0,0,10]}]};
const noop = ()=>{}, statusText = noop, historyButtons = noop, $ = ()=>({}), saving = false, drag = null;
const view = 'top', snapping = true;
let mode = 'distance', pending = [], labels;
const drawMeasures = () => { labels = rulers.list().map(reading).map(m=>m.text); };
const rulers = dimensions({remember,refresh:drawMeasures,status:noop});
rulers.load(lastData);
measurePick({name:'Laser'}); measurePick({name:'B'});
mode = 'angle';
measurePick({name:'Laser'}); measurePick({name:'A'}); measurePick({name:'B'});
mode = 'height';
measurePick({name:'B'});
measurePick({name:'B',point:new THREE.Vector3(3,4,13)},false);
assert.deepEqual(labels,['5 mm','90°','z 5 mm','z 8 mm']);
const persisted = storage.get('design');
drafts.set(JSON.stringify(['elements','B']),{position:['0','0','14']});
drawMeasures();
assert.deepEqual(labels,['4 mm','53.13°','z 9 mm','z 8 mm']);
assert.equal(storage.get('design'),persisted);
drafts.clear();
const other = dimensions({remember:noop,refresh:noop,status:noop});
other.load(lastData);
assert.deepEqual(other.list().map(reading).map(m=>m.text),['5 mm','90°','z 5 mm','z 8 mm']);
rulers.clear(rulers.list()[0].id);
assert.deepEqual(labels,['90°','z 5 mm','z 8 mm']);
history('undo');
assert.equal(labels[0],'5 mm');
history('redo');
assert.equal(labels[0],'90°');
rulers.clear();
assert.deepEqual(labels,[]);
history('undo');
assert.deepEqual(labels,['90°','z 5 mm','z 8 mm']);
// A component deletion removes only linked measurements. Undo should leave
// unrelated dimensions added by a second editor in the meantime intact.
assert.equal(rulers.countAttached(['A','B']),2);
const deleted = {...lastData, elements:lastData.elements.slice(0,1),
  editor:{deletions:[{id:'d1',names:['B']}]}};
const undone = {...lastData, editor:{restored:['d1']}};
rulers.load(deleted);
other.load(deleted);
other.add('height',[{group:'sources',name:'Laser'}]);
listeners[0]({key:'design'});
assert.deepEqual(labels,['z 8 mm','z 5 mm']);
// Each reopen has an empty local undo stack. Only the saved edit IDs survive.
const reopen = data => {
  const fresh = dimensions({remember:noop,refresh:noop,status:noop});
  fresh.load(data);
  return fresh.list().map(reading).map(m=>m.text);
};
assert.deepEqual(reopen(deleted),['z 8 mm','z 5 mm']);
assert.deepEqual(reopen({...deleted,elements:lastData.elements}),['z 8 mm','z 5 mm']);
assert.deepEqual(reopen(undone),['90°','z 5 mm','z 8 mm','z 5 mm']);
assert.deepEqual(reopen(deleted),['z 8 mm','z 5 mm']);
assert.deepEqual(reopen(undone),['90°','z 5 mm','z 8 mm','z 5 mm']);
assert.deepEqual(reopen(deleted),['z 8 mm','z 5 mm']);
assert.deepEqual(reopen(lastData),['z 8 mm','z 5 mm']); // history expired
window.frameElement = null;
const first = {...lastData,file:'Focus.yaml',editor:{design_id:'first'}};
const second = {...lastData,file:'Focus.yaml',editor:{design_id:'second'}};
rulers.load(first);
measurePick({name:'A'});
assert.deepEqual(reopen(second),[]);
assert.deepEqual(reopen({...second,elements:[]}),[]);
assert.deepEqual(reopen(first),['z 5 mm']);
window.frameElement = {dataset:{measureKey:'design'}};
storage.set('design','[{"id":"bad","kind":"distance","anchors":[{},null]}]');
rulers.load(lastData);
assert.deepEqual(rulers.list(),[]);
localStorage.getItem = () => {throw Error('Storage blocked')};
rulers.load(lastData);
measurePick({name:'A'});
rulers.load(lastData);
assert.equal(rulers.list().length,1);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, cwd=viewer._PAGE.parent, text=True, check=True)
