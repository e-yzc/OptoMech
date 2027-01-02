"""Editor transforms use the same numeric drafts as individual property changes."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from optomech.view.bench.editing import patch_scene


@pytest.mark.parametrize("item", ["{name: A, yaw_deg: 0}", "name: A\n    yaw_deg: 0"])
def test_add_missing_pitch_and_turn(item):
    text = f"elements:\n  - {item} # comment\n"
    result = patch_scene(text, {"group": "elements", "name": "A", "changes": {"yaw_deg": 10, "pitch_deg": 1e-7}})
    assert yaml.safe_load(result)["elements"] == [{"name": "A", "yaw_deg": 10, "pitch_deg": 1e-7}]
    assert "# comment" in result


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_relative_turn_align_and_distribute():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/arrange.js"
    script = module.read_text().replace("import * as THREE from 'three';", "") + """
import assert from 'node:assert/strict';
const buttons = {}, controls = {}, drafts = new Map();
function $(id) {
  return controls[id] ??= {append:b => buttons[b['aria-label']] = b.onclick,hidePopover() {}};
}
const names = ['A','B','C'];
const data = {sources:[],elements:names.map((name,i) => ({name,entry:{
  name,position:[[5,2,0],[1,9,0],[11,8,0]][i],...(i ? {yaw_deg:30} : {axis:[1,0,0]})
}}))};
const locked = new Set(['B']);
const ops = arrangement({$,h:(_,attrs)=>attrs, drafts, state:()=>({data,names,enabled:true,isLocked:name=>locked.has(name)}),
  begin:()=>true,finish(){},preview(){}});
const edit = name => drafts.get(JSON.stringify(['elements',name]));
buttons['align Y']();
buttons['distribute X']();
ops.startGroup();
ops.moveGroup('A',[2,3,4]);
assert.equal(drafts.size,0); // Preserve all relative positions if one selected part is locked.
locked.clear();
buttons['align Y']();
assert.deepEqual(edit('B').position,['1','2','0']);
buttons['distribute X']();
assert.deepEqual(edit('A').position,['6','2','0']);
$('turnPlane').value='0';
$('turnValue').valueAsNumber=90;
$('turnForm').onsubmit({preventDefault(){}});
assert.deepEqual(edit('A').axis,['0','1','0']);
assert.deepEqual(edit('B').yaw_deg,['120']);
ops.startGroup();
ops.moveGroup('A',[2,3,4]);
assert.deepEqual(edit('C').position,['13','5','4']);
const scene = {sources:[{name:'S',entry:{axis:[1,0,0]},position:[0,0,0],axis:[1,0,0]}],
  elements:[{name:'L1',entry:{yaw_deg:0},position:[75,0,75],axis:[1,0,0]}]};
const changes = new Map([
  [JSON.stringify(['elements','L1']),{position:['85','0','75'],yaw_deg:['90']}],
  [JSON.stringify(['sources','S']),{axis:['0','0','2']}]
]);
const placed = placementScene(scene,changes);
assert.deepEqual(placed.elements[0].position,[85,0,75]);
assert.deepEqual(placed.elements[0].axis,[0,1,0]);
assert.deepEqual(placed.sources[0].axis,[0,0,1]);
assert.deepEqual(scene.elements[0].position,[75,0,75]);
assert.deepEqual(scene.sources[0].axis,[1,0,0]);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_rigid_turn_spacing_and_height_for_grouped_selections():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/arrange.js"
    script = module.read_text().replace("import * as THREE from 'three';", "") + """
import assert from 'node:assert/strict';
const buttons = {}, controls = {}, drafts = new Map();
function $(id) {
  return controls[id] ??= {append:b => buttons[b['aria-label']] = b.onclick,hidePopover() {},
    options:[{},{}],setAttribute(){},setCustomValidity(){},reportValidity(){return true},style:{},matches(){return false},
    getBoundingClientRect(){return {left:0,bottom:0}},showPopover(){}};
}
const innerWidth = 1280, innerHeight = 900;
const data = {
  sources:[{name:'A',entry:{name:'A',position:[0,0,75],axis:[1,0,0]}}],
  elements:[
    {name:'B',entry:{name:'B',position:[10,0,75],yaw_deg:90}},
    {name:'C',entry:{name:'C',position:[30,20,90],axis:[0,1,0]}},
    {name:'D',entry:{name:'D',position:[40,30,100],yaw_deg:0}},
    {name:'E',entry:{name:'E',position:[105,10,60],yaw_deg:0}}
  ]
};
let names = ['A','B'], locked = false, joined = true;
const members = n => !joined ? [n] : n==='A'||n==='B' ? ['A','B'] : n==='C'||n==='D' ? ['C','D'] : [n];
let begun = 0, finished = 0;
const ops = arrangement({$,h:(_,attrs)=>attrs, drafts, state:()=>({data,names,enabled:true,members,
  isLocked:n=>locked && n==='B'}),begin(){begun++;return true},finish(){finished++},preview(){}});
const key = n=>JSON.stringify([n==='A'?'sources':'elements',n]);
const changes = n=>drafts.get(key(n));
const scene = () => placementScene(data,drafts);
const position = n=>[...scene().elements,...scene().sources].find(r=>r.name===n).position;
const turn = (plane,value)=>{
  $('turnPlane').value = plane;
  $('turnValue').valueAsNumber = value;
  $('turnForm').onsubmit({preventDefault(){}});
};
$('arrange').onclick();
assert.equal($('turnPivot').value,'centre');
assert.ok($('turnPivot').options[0].disabled);
$('distributeTools').onclick();
assert.ok($('align').disabled && $('spacing').disabled);
turn('0',90);
assert.deepEqual(position('A'),[5,-5,75]);
assert.deepEqual(position('B'),[5,5,75]);
assert.deepEqual(changes('A').axis,['0','1','0']);
assert.deepEqual(changes('B').yaw_deg,['180']);
assert.equal(begun,1);
assert.equal(finished,1);
drafts.clear();
// Shared pitch turns in XZ. The perpendicular axis on B stays on +Y.
drafts.set(key('B'),{position:['20','0','75'],diameter:['25']});
$('turnPivot').value='first';
$('turnPivot').onchange();
turn('1',90);
assert.equal(changes('A').position,undefined);
assert.deepEqual(changes('A').axis,['0','0','1']);
assert.deepEqual(position('B'),[0,0,95]);
assert.deepEqual(changes('B').diameter,['25']);
assert.equal(changes('B').pitch_deg,undefined);
assert.equal(changes('B').yaw_deg,undefined);
drafts.clear();
names = ['A','B','C','D'];
$('distributeTools').onclick();
assert.ok($('distribute').disabled && !$('spacing').disabled);
names = ['A','B','C','D','E'];
$('arrange').onclick();
$('distributeTools').onclick();
assert.ok(!$('align').disabled && !$('distribute').disabled);
buttons['align Y']();
assert.deepEqual(position('C'),[30,-5,90]);
assert.deepEqual(position('D'),[40,5,100]);
$('matchHeight').onclick();
assert.deepEqual(position('C'),[30,-5,75]);
assert.deepEqual(position('D'),[40,5,85]);
buttons['distribute X']();
assert.deepEqual(position('C'),[50,-5,75]);
assert.deepEqual(position('D'),[60,5,85]);
$('spacingValue').valueAsNumber=-20;
buttons['spacing X']();
assert.deepEqual(position('C'),[-20,-5,75]);
assert.deepEqual(position('D'),[-10,5,85]);
assert.deepEqual(position('E'),[-35,0,75]);
locked = true;
assert.equal(ops.translate([1,2,3]),false);
assert.equal(ops.startGroup(),false);
turn('0',90);
assert.deepEqual(position('D'),[-10,5,85]);
locked = false;
names = ['A'];
assert.equal(ops.translate([1,2,3]),false);
assert.equal(ops.startGroup(),false);
// A shared pivot remains available for independent selections.
joined = false;
names = ['A','B'];
drafts.clear();
$('arrange').onclick();
assert.equal($('turnPivot').options[0].disabled,false);
turn('0',90);
assert.deepEqual(position('B'),[0,10,75]);
assert.equal(begun,finished);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_draft_recovery_merges_axes_and_detects_conflicts():
    module = Path(__file__).parents[2] / "optomech/view/static/shared/recovery.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const scene = (x,y) => ({elements:[{name:'L1',entry:{position:[x,y,75],yaw_deg:10}}]});
const key = JSON.stringify(['elements','L1']);
const drafts = new Map([[key,{position:['50','0','75'],pitch_deg:['1']}]]);
const rows = captureFields(scene(55,0), drafts);
assert.equal(rows.length,2);
const updated = compareFields(scene(55,2),rows);
assert.ok(updated.every(row => row.available && !row.conflict));
assert.deepEqual(mergeFields(updated).get(key), {position:['50','2','75'],pitch_deg:['1']});
assert.equal(compareFields(scene(54,0),rows)[0].conflict,true);
assert.equal(compareFields(scene(50,0),rows).length,1);
assert.equal(mergeFields(compareFields({elements:[]},rows)).size,0);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
