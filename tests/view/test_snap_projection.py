"""Snap cues and catalogue previews on a compressed schematic."""

import shutil
import subprocess

import pytest

from optomech.view import server as viewer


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
let drawn;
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
