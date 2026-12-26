"""Bench-space displacement, movement shortcuts and constrained pointer drags."""

import shutil
import subprocess

import pytest

from optomech.view import server as viewer

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")


def run_js(modules, check):
    directory = viewer._PAGE.parent
    script = """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const THREE = await import('data:text/javascript;base64,'+readFileSync('three/three.module.min.js','base64'));
const handlers = {};
const window = {addEventListener(type,fn) { handlers[type] = fn; }};
"""
    for name in modules:
        script += (directory / name).read_text().replace("import * as THREE from 'three';", "")
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, cwd=directory, check=True)


def test_move_exactly_and_nudge_share_group_transform_and_respect_locks():
    run_js(["arrange.js", "movement.js"], """
const nodes = {}, drafts = new Map(), history = [];
const $ = id => nodes[id] ??= {append(){},hidePopover(){}};
function h(tag,attrs) {
  const node = {reset(){},select(){},showModal(){this.open=true},close(){this.open=false},
    valueAsNumber:0,...attrs};
  if (attrs.id) nodes[attrs.id]=node;
  return node;
}
let locked = false, modal = false, status;
const document = {querySelector:()=>modal,body:{append(){}}};
const names = ['A','B'];
const data = {sources:[{name:'A',entry:{name:'A',position:[3,7,1]}}],
  elements:[{name:'B',entry:{name:'B',position:[70,40,1]}}]};
const current = {names,data,enabled:true,view:'top',isLocked:name=>locked && name==='A'};
const state = () => current;
const arrange = arrangement({$,h,state,drafts,begin(){history.push(new Map(drafts));return true},
  finish(){},preview(){}});
const a = JSON.stringify(['sources','A']), b = JSON.stringify(['elements','B']);
drafts.set(a,{position:['4','7','1'],rays:['100']});
installMovement({$,h,state,arrange,status:s=>status=s});
const press = (key,opts={}) => handlers.keydown({key,preventDefault(){},target:{},...opts});
press('M',{shiftKey:true});
assert.equal($('moveDialog').open,true);
$('moveX').valueAsNumber=2.5;
$('moveY').valueAsNumber=-2;
$('moveZ').valueAsNumber=1;
$('nudgeStep').valueAsNumber=.05;
$('moveForm').onsubmit({preventDefault(){}});
assert.equal($('moveDialog').open,false);
assert.deepEqual(drafts.get(a),{position:['6.5','5','2'],rays:['100']});
assert.deepEqual(drafts.get(b).position,['72.5','38','2']);
assert.equal(history.length,1);
press('ArrowRight');
press('ArrowDown',{shiftKey:true});
press('PageUp',{ctrlKey:true});
current.view='side';
press('ArrowDown');
assert.deepEqual(drafts.get(a).position,['6.55','4.5','2.45']);
assert.deepEqual(drafts.get(b).position,['72.55','37.5','2.45']);
assert.equal(history.length,5);
press('ArrowLeft',{target:{closest:()=>true}});
modal=true;press('PageUp');modal=false;
locked=true;
press('ArrowUp');
assert.match(status,/Unlock/);
assert.equal(arrange.translate([1,0,0]),false);
locked=false;
drafts.set(b,{position:['','40','1']});
assert.equal(arrange.translate([1,0,0]),false);
assert.equal(history.length,5);
""")


def test_switch_drag_axes_and_cancel():
    run_js(["interaction.js"], """
const camera = new THREE.OrthographicCamera(-50,50,50,-50,.1,1000);
camera.position.z=200;
camera.updateMatrixWorld();
const inputs = [10,5,75].map(value=>({value,get valueAsNumber(){return +this.value},
  isConnected:true,dispatchEvent(){}}));
const hint = {style:{}};
const document = {getElementById:()=>hint,querySelectorAll:()=>inputs};
const canvas = {...window,getBoundingClientRect:()=>({left:0,top:0,width:100,height:100}),
  setPointerCapture(){},releasePointerCapture(){}};
let offset, cancel, axis, locked=false, snapping=false;
const data = {elements:[{name:'A',entry:{position:[10,5,75]}}]};
const state = () => ({camera,view:'schematic',data,enabled:true,names:['A','B'],snapping,
  isLocked:name=>locked && name==='B',place:([x,y,z])=>[x/2,y,z]});
const refresh = installDrag({canvas,state,pick:()=>({kind:'element',name:'A',point:new THREE.Vector3(5,5,75)}),
  start(){},select(){},snapDrag:(p,f,s,a)=>{axis=a;return s ? [32,14,75] : null},
  move:(name,d)=>offset=d,end:c=>cancel=c});
const event = {isPrimary:true,pointerId:1,clientX:55,clientY:45,preventDefault(){},stopImmediatePropagation(){}};
const press = key=>handlers.keydown({...event,key,type:'keydown'});
const drag = () => {
  handlers.pointerdown(event);
  handlers.pointermove({...event,clientX:65,clientY:37});
};
drag();
assert.deepEqual(offset,[20,8,0]);
press('x');
assert.equal(axis,0);
assert.deepEqual(offset,[20,0,0]);
press('y');
assert.deepEqual(offset,[0,8,0]);
press('z');
assert.deepEqual(offset,[0,0,8]);
press('z');
assert.equal(axis,-1);
assert.deepEqual(offset,[20,8,0]);
press('Escape');
assert.equal(cancel,true);
assert.equal(hint.style.display,'none');
locked=true;
offset=null;
drag();
assert.match(hint.textContent,/Unlock/);
assert.equal(offset,null);
handlers.pointerup({...event,type:'pointerup'});
assert.equal(hint.style.display,'none');
locked=false;
inputs.forEach((input,i)=>input.value=[10,5,75][i]);
snapping=true;
drag();
assert.deepEqual(offset,[22,9,0]);
press('Alt');
assert.deepEqual(offset,[20,8,0]);
handlers.keyup({key:'Alt',type:'keyup'});
assert.deepEqual(offset,[22,9,0]);
snapping=false;
refresh();
assert.deepEqual(offset,[20,8,0]);
snapping=true;
refresh();
assert.deepEqual(offset,[22,9,0]);
// The final coordinates and modifier state come from the release itself.
handlers.pointerup({...event,type:'pointerup',altKey:true,clientX:65.5,clientY:37});
assert.equal(cancel,false);
assert.deepEqual(offset,[21,8,0]);
refresh();
assert.deepEqual(offset,[21,8,0]);
""")
