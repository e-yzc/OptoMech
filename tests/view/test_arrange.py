"""Editor transforms use the same numeric drafts as individual property changes."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from optomech.view.editing import patch_scene


@pytest.mark.parametrize("item", ["{name: A, yaw_deg: 0}", "name: A\n    yaw_deg: 0"])
def test_add_missing_pitch_and_turn(item):
    text = f"elements:\n  - {item} # comment\n"
    result = patch_scene(text, {"group": "elements", "name": "A", "changes": {"yaw_deg": 10, "pitch_deg": 1e-7}})
    assert yaml.safe_load(result)["elements"] == [{"name": "A", "yaw_deg": 10, "pitch_deg": 1e-7}]
    assert "# comment" in result


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_relative_turn_align_and_distribute():
    module = Path(__file__).parents[2] / "optomech/view/static/arrange.js"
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
def test_draft_recovery_merges_axes_and_detects_conflicts():
    module = Path(__file__).parents[2] / "optomech/view/static/recovery.js"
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
