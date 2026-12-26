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
let offset, cancel, axis, locked=false, snapping=false, valid=true, names=['A','B'];
const data = {elements:[{name:'A',entry:{position:[10,5,75]}}]};
const state = () => ({camera,view:'schematic',data,enabled:true,names,snapping,members:()=>['A','B'],
  isLocked:name=>locked && name==='B',place:([x,y,z])=>[x/2,y,z]});
const refresh = installDrag({canvas,state,pick:()=>({kind:'element',name:'A',point:new THREE.Vector3(5,5,75)}),
  start:()=>valid,select(){},snapDrag:(p,f,s,a)=>{axis=a;return s ? [32,14,75] : null},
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
// Starting a drag outside the current selection must check all new group members.
names=[];
drag();
assert.equal(offset,null);
handlers.pointerup({...event,type:'pointerup'});
locked=false;
valid=false;
drag();
handlers.pointerup({...event,type:'pointerup'});
assert.equal(offset,null);
valid=true;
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


def test_clipboard_keeps_relative_poses_drafts_and_groups():
    run_js(["interaction.js"], """
const parent = {};
window.frameElement = {};
window.parent = parent;
const document = {querySelector:()=>null};
const data = {version:'v',sources:[{name:'A',entry:{name:'A',position:[0,5,0],aim:{target:'B',via:['C']}}}],
  elements:[{name:'B',entry:{name:'B',position:[30,8,2]},stack:{post:'TR30/M'}},
    {name:'C',entry:{name:'C',position:[20,7,1]}},{name:'B_copy'}]};
const draft = {position:['30','10','2'],yaw_deg:['45']};
const current = {data,enabled:true,view:'top',names:['A','B','C'],groups:[['A','B'],['C']],
  drafts:new Map([[JSON.stringify(['elements','B']),draft]])};
const saves = [], groups = [];
let message;
const action = designKeys({state:()=>current,status:m=>{message=m},
  save:(request,version)=>{assert.equal(version,'v');saves.push(request)},
  groupSelection:()=>groups.push('group'),ungroupSelection:()=>groups.push('ungroup')});
const shortcut = (key,opts={}) => handlers.keydown({key,metaKey:true,preventDefault(){},target:{},...opts});
shortcut('g');shortcut('G',{shiftKey:true});shortcut('g',{target:{closest:()=>true}});
assert.deepEqual(groups,['group','ungroup']);
shortcut('c');
assert.equal(saves.length,0);
shortcut('d');
assert.equal(saves.length,1);
const {op,items,groups:copied}=saves[0];
assert.equal(op,'paste');
assert.deepEqual(items.map(item=>item.name),['A_copy2','B_copy2','C_copy2']);
assert.deepEqual(copied,[['A_copy2','B_copy2']]);
assert.deepEqual(items.map(item=>item.position),[[0,25,0],[30,30,2],[20,27,1]]);
assert.deepEqual(items[0].entry.aim,{target:'B_copy2',via:['C_copy2']});
assert.deepEqual(items[1].entry.mount,{post:'TR30/M'});
assert.equal(items[1].entry.yaw_deg,45);
assert.deepEqual(data.elements[0].entry.position,[30,8,2]);
assert.equal(data.sources[0].entry.aim.target,'B');

// A bad selected field must not write a partial duplicate or replace the clipboard.
draft.position[1]='';
action('d');
action('c');
assert.equal(saves.length,1);
assert.match(message,/Check B position/);
current.data = {version:'v',sources:[],elements:[]};
current.names=[];
current.view='side';
shortcut('v');
assert.equal(saves.length,2);
assert.deepEqual(saves[1].items.map(i=>i.position),[[0,5,10],[30,10,12],[20,7,11]]);
assert.deepEqual(saves[1].items[0].entry.aim,{target:'B_copy',via:['C_copy']});
assert.deepEqual(saves[1].groups,[['A_copy','B_copy']]);
""")


def test_clipboard_remaps_only_owned_surfaces_and_reserves_destination_names():
    run_js(["interaction.js"], """
const source = (name,target,via) => ({name,entry:{name,position:[0,0,0],aim:{target,via}}});
const optic = (name,...faces) => ({name,entry:{name,position:[1,0,0]},surfaces:faces.map(name=>({name}))});
const data = {
  sources:[source('A','L.1.s2',['M','L.1.external']),source('B','L.1.external',['M'])],
  elements:[optic('L.1','L.1.s1','L.1.s2'),optic('M','M'),optic('L.1.external','L.1.external')],
  report:{obstacles:['L.1_copy']}
};
const names = ['A','B','L.1','M'];
const current = {data,enabled:true,view:'top',names,groups:[names],drafts:new Map()};
const action = designKeys({state:()=>current,save:request=>request,status(){}});
action('c');
const duplicate = action('d');
assert.deepEqual(duplicate.groups,[names.map(name=>name+'_copy2')]);
assert.deepEqual(duplicate.items[0].entry.aim,{target:'L.1_copy2.s2',via:['M_copy2','L.1.external']});
assert.deepEqual(duplicate.items[1].entry.aim,{target:'L.1.external',via:['M_copy2']});
assert.equal(data.sources[0].entry.aim.target,'L.1.s2');

// An existing surface and an obstacle in the destination both reserve suffixes.
current.data = {sources:[],elements:[optic('L.1_copy.s2','L.1_copy.s2'),optic('L.1.external','L.1.external')],
  report:{obstacles:['A_copy2']}};
const pasted = action('v');
assert.deepEqual(pasted.groups,[names.map(name=>name+'_copy3')]);
assert.deepEqual(pasted.items[0].entry.aim,{target:'L.1_copy3.s2',via:['M_copy3','L.1.external']});
assert.deepEqual(pasted.items[1].entry.aim,{target:'L.1.external',via:['M_copy3']});
""")


def test_cube_copy_avoids_ports_and_nearby_hardware():
    run_js(["interaction.js"], """
const data = {elements:[],sources:[],shapes:[
  {center:[110,0,90],size:[32,32,32],owner:'BS_img'},
  {center:[145,35,90],size:[35,35,35],owner:'neighbour'}]};
const items = [{entry:{name:'BS_img',position:[110,0,90]},cubeSide:25.4}];
const [x,y,z] = copyOffset(data,items,'schematic',1);
assert.equal(z,0);
assert.ok(Math.min(Math.abs(x),Math.abs(y)) > 25.4);
assert.ok(Math.hypot(x-35,y-35) > 55);
assert.deepEqual(wavelengths('[488,532, 640]'),[488,532,640]);
assert.deepEqual(wavelengths('488, 532'),[488,532]);
assert.equal(wavelengths('532'),532);
assert.throws(()=>wavelengths('532,'));
""")


def test_profile_fit_and_independent_line_ranges():
    script = (viewer._PAGE.parent / "profile.js").read_text()
    functions = script[script.index("const threshold"):script.index("function heatmap")]
    subprocess.run(["node", "--input-type=module", "-"], input=functions + """
import assert from 'node:assert/strict';
const grid = Array.from({length:31},()=>Array(31).fill(0));
grid[6][21] = 1;
grid[7][25] = .01;
grid[30][0] = .009;
const {x,y,size} = beamWindow(grid);
assert.ok(x<=21 && x+size>25 && y<=6 && y+size>7 && size<10);
assert.deepEqual(lineRange(grid[7]),{start:23,end:27,peak:.01});
assert.deepEqual(lineRange(grid[0]),{start:0,end:30,peak:0});
""", text=True, check=True)
