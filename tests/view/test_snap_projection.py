"""Snap cues, physical targets and catalogue previews."""

import shutil
import subprocess

import pytest

from optomech.view import server as viewer


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_component_axis_centre_and_finite_table_snaps():
    directory = viewer._PAGE.parent
    picker = (directory / "picker.js").read_text(encoding="utf-8")
    drag = (directory / "interaction.js").read_text(encoding="utf-8")
    script = drag[drag.index("export function unprojectDiagram"):drag.index("export function installDrag")]
    script += picker[picker.index("function benchPose"):picker.index("export function picker")]
    script += """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const camera = new THREE.OrthographicCamera(0,100,50,-50,.1,1000);
camera.position.z = 200;
camera.updateMatrixWorld();
const centre = [20,0,75];
const scene = {sources:[],elements:[{name:'lens',position:centre,axis:[.8,.6,0]}]};
const bench = {view:'top',camera,place:p=>p,snapping:true,names:[]};
const api = {bench:()=>bench,data:()=>scene,
  canvas:{getBoundingClientRect:()=>({left:50,top:25,width:1000,height:1000})}};
const event = (x,y) => ({clientX:50+x*10,clientY:525-y*10});
const snap = (x,y,...args) => benchPose(api,event(x,y),[x,y,75],...args);
const hit = snap(20.5,.1);
assert.equal(hit.target,'centre');
assert.deepEqual(hit.position,centre);
assert.equal(hit.reference,'lens');
assert.equal(hit.offset,0);
assert.equal(hit.x,200);
assert.equal(hit.y,500);
const axis = snap(35.7,12.4);
assert.equal(axis.target,'axis');
assert.ok(Math.abs(axis.offset-20)<1e-8);
assert.ok(Math.abs(axis.position[1]-12)<1e-8);
assert.equal(snap(4,-12).offset,-20);
assert.equal(snap(36,13.5).target,undefined);
// Constrain the moving optic to X. Only the physical intersection is valid.
const cross = snap(35.7,12,2,0);
assert.deepEqual(cross.position,[36,12,75]);
assert.equal(snap(35.7,15,2,0).target,undefined);
assert.equal(snap(36,12,2,2),null);
assert.equal(benchPose(api,event(20,0),[20,0,50],2).target,undefined);
bench.names = ['lens'];
assert.equal(snap(20,0,2).target,undefined);
assert.equal(snap(36,12,2).target,undefined);
// Selected items still serve as references for a catalogue placement.
assert.equal(snap(20,0).target,'centre');
// A catalogue click can put a new center, or either focus, on a marker.
const guide = {label:'L1 F′',point:[40,0,75]};
const focus = anchor => catalogFoci([guide],[1,0,0],[-12,9],anchor);
api.focusTargets = ()=>focus('center');
assert.deepEqual(snap(40,0).position,guide.point);
assert.deepEqual(snap(52,0).position,[52,0,75]);
assert.equal(snap(52,0).focus.label,'Front focus F ↔ L1 F′');
api.focusTargets = ()=>focus('0');
assert.deepEqual(snap(40,0).position,[52,0,75]);
api.focusTargets = ()=>focus('1');
assert.deepEqual(snap(40,0).position,[31,0,75]);
assert.equal(snap(40,0,2).focus,undefined);
assert.equal(benchPose(api,{...event(40,0),altKey:true},centre).focus,undefined);
delete api.focusTargets;
scene.table = {holes:[3,2],first_hole:[5,-10],pitch:25,top_z:0};
const hole = snap(30.4,-10.3);
assert.equal(hole.target,'hole');
assert.deepEqual(hole.position,[30,-10,75]);
assert.deepEqual(snap(30.4,-10.3,2).position,hole.position);
assert.equal(snap(80,-10).target,undefined);
assert.equal(snap(55,40).target,undefined);
assert.equal(benchPose(api,{...event(30,-10),altKey:true},centre).target,undefined);
bench.snapping = false;
assert.equal(snap(20,0).target,undefined);
assert.equal(snap(30,-10).target,undefined);
bench.snapping = true;
bench.view = 'side';
camera.position.set(0,-200,0);
camera.rotation.x=Math.PI/2;
camera.updateMatrixWorld();
assert.equal(snap(30,0).target,undefined);
camera.position.set(0,0,200);
camera.rotation.x=0;
camera.updateMatrixWorld();
bench.view = 'schematic';
assert.equal(snap(30,-10).target,undefined);
bench.place = ([x,y,z]) => [x/2,y,z];
const compressed = snap(18,12);
assert.equal(compressed.target,'axis');
assert.ok(Math.abs(compressed.offset-20)<1e-8);
// Ignore the moving source's own axis and ray, but not other sources' rays.
scene.sources = [{name:'laser',position:[0,0,75],axis:[1,0,0]}];
bench.names = ['laser'];
bench.rays = scene;
bench.diagram = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([
  new THREE.Vector3(0,0,75),new THREE.Vector3(50,0,75)
]));
bench.diagram.userData.rows = [[0,0,75,100,0,75,532,0,0]];
assert.equal(snap(40,0,2).segment,undefined);
assert.equal(snap(40,0,2).target,undefined);
bench.names = ['lens'];
assert.ok(snap(40,0,2).segment);
// A diagonal segment crosses the X drag line at (20,0,75). The
// perpendicular foot of (20.2,0,75) on the ray is outside that line.
const row = [10,-10,75,30,10,75,532,0,0];
scene.sources = [];
bench.names = [];
scene.elements = [];
delete scene.table;
const line = () => new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(
  [row.slice(0,3),row.slice(3,6)].map(p=>new THREE.Vector3(...bench.place(p)))));
bench.diagram = line();
bench.diagram.userData.rows = [row];
const constrained = snap(10.2,0,2,0);
assert.equal(constrained.t,.5);
assert.ok(Math.abs(constrained.x-100)<1e-8);
assert.equal(constrained.y,500);
bench.view = 'top';
bench.place = p=>p;
bench.rayIndex = [0];
bench.rays = {segments:[row]};
bench.rayLines = line();
assert.equal(snap(20.2,0,2,0).t,.5);
assert.equal(snap(20,-.2,2,1).t,.5);
// Closest point is within 8 px, intersection itself is not.
assert.equal(snap(20.9,0,2,0).segment,undefined);
// Never extend a finite segment or snap to a different height.
assert.equal(snap(30,10.2,2,0).segment,undefined);
assert.equal(benchPose(api,event(20,0),[20,0,76],2,0).segment,undefined);
row[2] = 65;
row[5] = 85;
bench.rayLines = line();
assert.equal(snap(20.2,0,2,0).t,.5);
assert.equal(snap(20.2,.1,2,0).segment,undefined);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, cwd=directory, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_oblique_snap_preview_drag_and_stationary_alt_release():
    directory = viewer._PAGE.parent
    html = viewer._PAGE.read_text(encoding="utf-8")
    picker = (directory / "picker.js").read_text(encoding="utf-8")
    drag = (directory / "interaction.js").read_text(encoding="utf-8")
    script = html[html.index("const SCHEMATIC_ZONE"):html.index("// An element as a ray-diagram symbol")]
    script += drag[drag.index("export function unprojectDiagram"):drag.index("export function installDrag")]
    script += picker[picker.index("function benchPose"):picker.index("export function picker")]
    script += """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const camera = new THREE.OrthographicCamera(0,100,50,-50,.1,1000);
camera.position.z=200;
camera.updateMatrixWorld();
// An off-axis optic compresses the two axes unequally.
// Both foci must follow a powered lens pixel for pixel across gap boundaries.
const lensMap = schematicPlace({sources:[{position:[0,0,75]}],elements:[
  {position:[50,0,75],axis:[1,0,0],focal_offsets:[-52,49]},
  {position:[198,0,75],axis:[1,0,0],focal_offsets:[-99,102]},
  {position:[300,0,75]}]});
for (const x of [20,100,188,208,250,299,325]) {
  const p = [x,0,75], next = unprojectDiagram(lensMap,p,[5,0,0]);
  for (const f of [-99,102])
    assert.ok(Math.abs(lensMap([next[0]+f,0,75])[0]-lensMap([x+f,0,75])[0]-5)<1e-7);
}
const start=[0,0,75], end=[300,100,75];
place=schematicPlace({sources:[{position:start}],elements:[{position:[100,0,75]},{position:end}]});
const diagram = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(
  [start,end].map(p=>new THREE.Vector3(...place(p)))));
diagram.userData.rows=[[...start,...end,532,0,0]];
const handlers={};
const window={addEventListener(type,handler){handlers[type]=handler}};
const api={bench:()=>({view:'schematic',camera,place,diagram,snapping:true}),
  canvas:{...window,getBoundingClientRect:()=>({left:0,top:0,width:1000,height:1000})}};
const event={clientX:place(end)[0]*5,clientY:500-place(end)[1]*5};
const hit=benchPose(api,event,start);
const segment=rayReference(hit);
const world=segment.position.map((v,i)=>v+segment.distance*segment.axis[i]);
assert.ok(Math.abs(world[0]-3*world[1])<1e-7);
assert.equal(world[2],75);
const dialog={open:true},busy=false,position=()=>world,cueData={style:{}}, $=()=>cueData;
const requestAnimationFrame=fn=>fn(),cancelAnimationFrame=()=>{};
const reference={value:'ray'},mode='optic',selected={diameter:10},number=()=>0;
let drawn, replacement = null;
const marker=pose=>drawn=pose.position;
"""
    script += picker[picker.index("  const cue = $('snapCue')"):picker.index("  function pose(")]
    script += """
refresh();
assert.ok(Math.abs(hit.x-drawn[0]*10)<1e-4);
assert.ok(Math.abs(hit.y-500+drawn[1]*10)<1e-4);
assert.ok(Math.abs(place(world)[1]-drawn[1])>1);
assert.deepEqual(previewPoint({view:'top',place:p=>p},world,segment),world);
reference.value='';
refresh();
assert.deepEqual(drawn,place(world));
const dragged=benchPose(api,event,start,2);
assert.ok(Math.abs(dragged.y-500+drawn[1]*10)<1e-4);
// With Y locked, only the physical crossing is valid. It can sit more
// than a full snap radius from the line joining the projected endpoints.
const projected = place(world);
const cursor = {clientX:projected[0]*10+2,clientY:500-projected[1]*10};
const constrained = benchPose(api,cursor,world,2,0);
assert.ok(Math.abs(constrained.t*300-world[0])<1e-7);
assert.ok(Math.abs(constrained.x-projected[0]*10)<1e-6);
assert.ok(Math.abs(constrained.y-cursor.clientY)<1e-6);
assert.equal(benchPose(api,{...cursor,clientX:cursor.clientX+8},world,2,0).segment,undefined);
handlers.keydown({key:'Alt'});
handlers.pointermove({...event,altKey:true,buttons:0});
assert.equal(cueData.hidden,true);
handlers.keyup({key:'Alt'});
assert.equal(cueData.hidden,false);
assert.equal(cueData.style.left,hit.x+'px');
assert.equal(cueData.style.top,hit.y+'px');
handlers.pointerleave();
handlers.keyup({key:'Alt'});
assert.equal(cueData.hidden,true);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, cwd=directory, check=True)
