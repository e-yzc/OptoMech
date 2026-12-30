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
const $ = id => nodes[id] ??= {append(){},hidePopover(){},getBoundingClientRect:()=>({right:500,top:0})};
const innerWidth=1280,innerHeight=720;
function h(tag,attrs) {
  const node = {reset(){},select(){},replaceChildren(){},style:{},show(){this.open=true},close(){this.open=false},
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
let axis=[.8,.6,0];
installMovement({$,h,state,arrange,status:s=>status=s,directions:()=>[{label:'Ray 5',axis}]});
const press = (key,opts={}) => handlers.keydown({key,preventDefault(){},target:{},...opts});
press('M',{shiftKey:true});
assert.equal($('moveDialog').open,true);
assert.equal($('moveDistance').disabled,true);
assert.equal($('moveX').disabled,false);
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
current.view='top';
press('PageDown');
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
drafts.delete(b);
press('m');
assert.equal($('moveDialog').open,true);
$('moveBasis').value='1';
$('moveBasis').onchange();
assert.equal($('moveDistance').disabled,false);
assert.equal($('moveX').disabled,true);
$('moveDistance').valueAsNumber=5;
axis=[0,0,1];
$('moveForm').onsubmit({preventDefault(){}});
assert.match($('moveError').textContent,/direction changed/);
assert.equal(history.length,5);
axis=[.8,.6,0];
$('moveForm').onsubmit({preventDefault(){}});
assert.equal(history.length,6);
assert.deepEqual(drafts.get(b).position,['74','43','1']);
assert.deepEqual(drafts.get(a).position,['10.55','7.5','2.45']);
""")


def test_focal_snaps_in_world_space_with_capture_and_release():
    run_js(["interaction.js"], """
const lens = (name,x,f,z=75)=>({name,axis:[1,0,0],position:[x,0,z],focal_offsets:[-f,f]});
const items = [lens('A',50,50),lens('B',180,100),{name:'cam',position:[90,0,75]}];
const project = ([x,y])=>[x*2,y*2];
const slide = focusDrag(items,['B']);
const snap = (dx,on=true)=>slide.snap([dx,0,0],2,-1,project,on);
assert.equal(snap(15),null);
const hit = snap(17);
assert.equal(hit.a.label,'B F');
assert.equal(hit.b.label,'A F′');
assert.deepEqual(hit.delta,[20,0,0]);
assert.equal(snap(15).gap,10); // wider release threshold
assert.equal(snap(13),null);
assert.equal(snap(20,false),null);
assert.equal(slide.match,null);
assert.deepEqual(focusDrag(items,['cam']).snap([9,0,0],2,-1,project,true).delta,[10,0,0]);
assert.equal(focusDrag(items,['A','B']).snap([20,0,0],2,-1,project,true),null);
assert.equal(slide.snap([20,0,0],2,1,project,true),null);
assert.deepEqual(slide.snap([20,0,0],-1,0,project,true).delta,[20,0,0]);
const raised = focusDrag([items[0],lens('B',180,100,76)],['B']);
assert.equal(raised.snap([20,0,0],2,-1,project,true),null);
assert.deepEqual(raised.snap([20,0,0],1,-1,([x,y,z])=>[x,z],true).delta,[20,0,-1]);
// The schematic squeezes distant foci. Do not pull the lens across a large screen distance.
const compressed = ([x,y])=>[x<130 ? x*.05 : x,y];
assert.equal(slide.snap([0,0,0],2,-1,compressed,true),null);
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
current.view='front';
shortcut('v');
assert.equal(saves.length,2);
assert.deepEqual(saves[1].items.map(i=>i.position),[[0,15,0],[30,20,2],[20,17,1]]);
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
const [x,y,z] = copyOffset(data,items,1);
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


def test_selection_prefers_components_and_cycles_unique_targets():
    run_js(["interaction.js"], """
const hit = pick => ({object:{userData:{pick}}});
const ray = hit({kind:'ray'}), mount = hit({kind:'element',name:'A',role:'mount'});
const glass = hit({kind:'element',name:'A'}), source = hit({kind:'source',name:'B'});
const hits = [ray,mount,glass,source,hit({kind:'table'}),hit({kind:'element',name:'C'})];
const pick = (selected,cycle=true) => selectHit(hits,selected,cycle,()=>44);
assert.equal(pick(null),mount);
assert.equal(pick({kind:'element',name:'A'},false),mount);
assert.equal(pick({kind:'element',name:'A'}),source);
assert.equal(pick({kind:'source',name:'B'}),ray);
assert.equal(pick({kind:'ray',id:44}),mount);
assert.equal(selectHit([],null,false),undefined);
""")


def test_background_drags_select_in_plane_views_and_orbit_in_perspective():
    run_js(["interaction.js"], """
const document = {getElementById:()=>({})};
let view='persp',picks=0;
const boxes=[];
installDrag({canvas:window,state:()=>({enabled:true,view}),pick:()=>{picks++},
  box:(event,data,plane)=>boxes.push(plane)});
handlers.pointerdown({isPrimary:true});
assert.equal(picks,0);
const views=['schematic','top','bottom','left','right','front','back'];
for(view of views) {
  handlers.pointerdown({isPrimary:true});
  handlers.pointerdown({isPrimary:true,button:2});
}
assert.deepEqual(boxes,views);
""")


def test_plane_drags_follow_screen_directions_and_keep_depth_during_snap():
    run_js(["navigation.js", "interaction.js"], """
const camera = new THREE.OrthographicCamera(-50,50,50,-50,.1,1000);
const inputs = [10,5,75].map(value=>({value,get valueAsNumber(){return +this.value},
  isConnected:true,dispatchEvent(){}}));
const document = {getElementById:()=>({style:{}}),querySelectorAll:()=>inputs};
const canvas = {...window,getBoundingClientRect:()=>({left:0,top:0,width:100,height:100}),
  setPointerCapture(){}};
const data = {elements:[{name:'A',entry:{position:[10,5,75]}}]};
let view,offset,fixed,snapping=false;
installDrag({canvas,state:()=>({camera,view,data,enabled:true,names:['A'],snapping,isLocked:()=>false}),
  pick:()=>({kind:'element',name:'A',point:new THREE.Vector3(3,5,9)}),
  start(){},select(){},end(){},move:(_,d)=>offset=d,
  snapDrag:(p,f,s)=>{fixed=f;return s ? [11,7,78] : null}});
const e = {isPrimary:true,pointerId:1,clientX:50,clientY:50,stopImmediatePropagation(){}};
const moved = {...e,clientX:60,clientY:42};
for(const [name,expected,depth] of [
  ['top',[10,8,0],2],['bottom',[-10,8,0],2],
  ['front',[10,0,8],1],['back',[-10,0,8],1],
  ['right',[0,10,8],0],['left',[0,-10,8],0]
]) {
  view=name;
  const [normal,up] = planes[view];
  camera.up.set(...up);
  camera.position.set(...normal).multiplyScalar(200);
  camera.lookAt(0,0,0);
  camera.updateMatrixWorld();
  inputs.forEach((input,i)=>input.value=data.elements[0].entry.position[i]);
  snapping=false;
  handlers.pointerdown(e);
  handlers.pointermove(moved);
  assert.deepEqual(offset,expected,view);
  assert.equal(fixed,depth);
  snapping=true;
  handlers.pointerup({...moved,type:'pointerup'});
  assert.deepEqual(offset,[1,2,3].map((v,i)=>i===depth ? 0 : v),view);
}
""")


def test_rotate_keys_update_only_selected_editable_drafts():
    run_js(["arrange.js", "movement.js"], """
const nodes = {}, drafts = new Map(), history = [];
const $ = id => nodes[id] ??= {append(){},hidePopover(){}};
const h = (tag, attrs) => ({...attrs});
const document = {querySelector:()=>false,body:{append(){}}};
const entry = {name:'P',position:[1,3,4],yaw_deg:5};
const prism = {type:'prism',name:'P',entry,defaults:{roll_deg:10}};
const current = {data:{elements:[prism],sources:[]},view:'front',enabled:true,names:['P'],isLocked:()=>false};
const state=()=>current;
const arrange=arrangement({$,h,state,drafts,begin(){history.push(new Map(drafts));return true},
  finish(){},preview(){}});
installMovement({$,h,state,arrange,status(){}});
const press = (key,opts={}) => handlers.keydown({key,preventDefault(){},target:{closest:s=>s==='#stage'},...opts});
press('r');press('t');press('y');
assert.deepEqual(drafts.get('["elements","P"]'),{yaw_deg:['50'],pitch_deg:['45'],roll_deg:['55']});
assert.equal(history.length,3);
press('r',{repeat:true});press('t',{target:{}});press('y',{ctrlKey:true});press('r',{shiftKey:true});
press('r',{target:{closest:()=>true}});press('r',{altKey:true});press('r',{metaKey:true});
current.isLocked=()=>true;
press('t');
current.isLocked=()=>false;
current.enabled=false;
press('r');
current.enabled=true;
prism.type='mirror';
press('y');
assert.equal(history.length,3);
current.view='persp';
press('t');
assert.deepEqual(drafts.get('["elements","P"]').pitch_deg,['90']);
assert.equal(history.length,4);
""")


def test_mounted_pitch_checks_total_travel_before_mutating_selection():
    run_js(["arrange.js", "movement.js"], """
const nodes = {}, drafts = new Map();
const $ = id => nodes[id] ??= {append(){},hidePopover(){},
  setCustomValidity(msg){this.validation=msg},reportValidity(){}};
const h = (tag,attrs) => ({...attrs});
const document = {querySelector:()=>false,body:{append(){}}};
const mirror = {type:'mirror',name:'M',entry:{name:'M',position:[0,0,75],yaw_deg:135},
  stack:{adjust_range_deg:4,optic_mount:'KM100'}};
const free = {name:'P',entry:{name:'P',position:[30,0,75],axis:[2,0,0]}};
const current = {data:{elements:[free,mirror],sources:[]},view:'front',enabled:true,names:['M'],isLocked:()=>false};
const state=()=>current;
let steps=0, opened=0, message='';
const arrange=arrangement({$,h,state,drafts,begin(){steps++;return true},finish(){},preview(){}});
installMovement({$,h,state,arrange,status(msg){message=msg},showPitch(){opened++}});
const press=key=>handlers.keydown({key,preventDefault(){},target:{closest:s=>s==='#stage'}});
press('t');
assert.match(message,/KM100.*±4/);
current.view='persp';
press('t');
assert.equal(opened,2);
current.names=['P','M'];
assert.ok(!arrange.rotate45(1));
assert.equal(steps,0);
assert.equal(drafts.size,0);
current.names=['M'];
$('turnPlane').value='1';
function submit(value) {
  $('turnValue').valueAsNumber=value;
  $('turnValue').oninput();
  $('turnForm').onsubmit({preventDefault(){}});
}
const key='["elements","M"]';
drafts.set(key,{adjust_pitch_deg:['1']});
submit(4);
assert.match($('turnValue').validation,/KM100/);
assert.equal(steps,0);
submit(3);
assert.equal(steps,1);
assert.deepEqual(drafts.get(key).pitch_deg,['3']);
assert.equal(arrange.rotate45(0),true);
assert.ok(mountPitchError({...free,stack:mirror.stack},{axis:[2,0,1]}));
assert.ok(mountPitchError({...mirror,stack:{adjust_range_deg:0}},{pitch_deg:[1]}));
""")


def test_world_axis_handles_move_one_axis_and_cancel():
    run_js(["arrange.js"], """
const camera = new THREE.OrthographicCamera(-50,50,50,-50,.1,1000);
camera.position.z=200;
camera.updateMatrixWorld();
const nodes = {}, children = [], items=[{position:[0,0,0]}];
const $ = id => nodes[id] ??= {style:{},clientWidth:100,clientHeight:100,focus(){},setAttribute(){},
  append(node){children.push(node)}};
const h = (tag,attrs,child) => ({...attrs,style:{},child,setPointerCapture(){}});
let position,cancel;
const axes=translationHandles({$,h,rows:()=>items,begin:()=>true,finish:c=>cancel=c,preview(){},
  patch:(row,change)=>position=change.position,state:()=>({camera,enabled:true}),pivotPoint:()=>[0,0,0]});
$('moveHandle').onclick();
axes.render(items,50,50);
const e={isPrimary:true,pointerId:10,clientX:20,clientY:30};
const x=children[0].child;
x.onpointerdown(e);
x.onpointerup(e);
assert.equal(position,undefined);
x.onpointerdown(e);
x.onpointerup({...e,clientX:25,clientY:8});
assert.deepEqual(position,[5,0,0]);
assert.equal(cancel,false);
const y=children[1].child;
y.onpointerdown(e);
y.onpointermove({...e,clientX:25,clientY:8});
assert.deepEqual(position,[0,22,0]);
handlers.keydown({key:'Escape',preventDefault(){},stopImmediatePropagation(){}});
assert.equal(cancel,true);
""")


def test_plane_views_project_bench_dimensions_and_flip():
    run_js(["navigation.js"], """
const size = new THREE.Vector3(400,300,75);
const buttons = [];
const document = {createElement:()=>({dataset:{},style:{setProperty(){}},setAttribute(){}})};
let chosen;
const draw = viewCube({append:b=>buttons.push(b)},v=>chosen=v);
for(const [a,b,x,y] of [['top','bottom',400,300],['front','back',400,75],['right','left',300,75]]) {
  for(const face of [a,b]) {
    assert.deepEqual(planeSize(size,face),{x,y});
    const camera = new THREE.OrthographicCamera();
    const [normal,up] = planes[face];
    camera.up.set(...up);
    camera.position.set(...normal);
    camera.lookAt(0,0,0);
    draw(camera,face);
    assert.equal(buttons.filter(b=>!b.hidden).length,5);
    buttons.find(b=>!b.hidden && b.textContent===face).onclick();
    assert.equal(chosen,face===a ? b : a);
  }
}
""")


def test_marquee_reversed_drag_short_click_and_cancel():
    run_js(["navigation.js"], """
const box = {style:{},hidden:true}, results = [];
const canvas = {...window,getBoundingClientRect:()=>({left:40,top:80}),
  setPointerCapture(){},hasPointerCapture:()=>true,releasePointerCapture(){}};
const begin = boxSelection(canvas,box,(...args)=>results.push(args));
const e = {pointerId:1,clientX:160,clientY:200,metaKey:true,stopImmediatePropagation(){}};
const end = {...e,clientX:70,clientY:100};
begin(e,42);
handlers.pointermove(end);
assert.equal(box.hidden,false);
handlers.pointerup({...end,type:'pointerup'});
assert.deepEqual(results,[[{left:30,top:20,width:90,height:100},true,42]]);
assert.equal(box.hidden,true);
begin(e,42);
handlers.pointerup({...e,type:'pointerup'});
begin(e,42);
handlers.pointermove(end);
handlers.keydown({...e,key:'Escape'});
handlers.pointerup({...end,type:'pointerup'});
assert.equal(box.hidden,true);
assert.equal(results.length,1);
""")
