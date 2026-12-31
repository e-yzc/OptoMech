"""Display presets should operate on actual layer settings without changing the scene."""

import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).parents[2] / "optomech/view/static/index.html").read_text(encoding="utf8")


def test_layer_filters_and_reset_across_views():
    if not shutil.which("node"):
        pytest.skip("Node.js needed for the viewer client")
    script = """
const assert = require('node:assert/strict');
const boxes = new Map();
function $(id) {
  if (!boxes.has(id)) boxes.set(id,{dataset:{},checked:false,defaultChecked:false});
  return boxes.get(id);
}
const filters = ['arriving','stopped','clipped','escaped','unfinished'].map(status =>
  ({dataset:{status},checked:true,defaultChecked:true,parentElement:{hidden:status==='unfinished'}}));
const buttons = ['all','arriving','stopped clipped'].map(outcomes =>
  ({dataset:{outcomes},setAttribute(key,value) { this[key]=value; }}));
$('toggles').querySelectorAll = selector => selector==='[data-status]' ? filters :
  selector==='[data-outcomes]' ? buttons : [...filters,...boxes.values()];
const gridPreferences = new Map(), srcOn = new Map([['A',false]]);
const hiddenComponents = new Set(["A"]), buildTree = {visibility(){}};
const lastData = {report:{ghost_order:1}}, draftRays = null, selected = null;
let view = 'schematic', ghostPreference = false;
function draw(data) { syncLayerView(data); }
function setIssues() {}
function drawMeasures() {}
function rayToggles() {}
"""
    script += PAGE[PAGE.index("const outcomeFilters ="):PAGE.index("// ---", PAGE.index("const outcomeFilters ="))]
    script += """
draw(lastData);
assert.ok($('rayLayers').hidden && $('hardwareLayers').hidden && !$('schematicLayers').hidden);
buttons[2].onclick();
assert.deepEqual(filters.map(f=>f.checked),[false,true,true,false,false]);
assert.equal(buttons[2]['aria-pressed'],'true');
filters[1].checked = false;
filters[1].onchange();
assert.ok(buttons.every(b => b['aria-pressed']==='false'));
view = 'persp';
draw(lastData);
assert.ok(!$('rayLayers').hidden && !$('hardwareLayers').hidden && $('schematicLayers').hidden);
assert.ok($('gridOn').checked);
$('gridOn').checked = false;
$('gridOn').onchange();
assert.ok(!$('gridOn').checked);
view = 'bottom';
draw(lastData);
assert.ok($('gridOn').checked);
view = 'persp';
draw(lastData);
assert.ok(!$('gridOn').checked);
$('resetLayers').onclick();
assert.equal(hiddenComponents.size,0);
assert.ok($('gridOn').checked && $('ghostRays').checked && !srcOn.size);
assert.ok(filters.every(f=>f.checked));
assert.equal(buttons[0]['aria-pressed'],'true');
assert.equal(ghostPreference,undefined);
"""
    subprocess.run(["node", "-"], input=script, text=True, check=True)


def test_outcome_counts_follow_visible_sources_and_diagram_margins():
    if not shutil.which("node"):
        pytest.skip("Node.js needed for the viewer client")
    script = PAGE[PAGE.index("function rayToggles("):PAGE.index("$('ghostRays').onchange")]
    script += """
const assert = require('node:assert/strict');
const data = {
  sources:[{name:'A'},{name:'B'}],rays:[[0,0,false],[1,0,false],[1,0,true]],
  seg_info:[[0],[1],[1],[2]],seg_fates:[['arriving'],['arriving'],['arriving'],['clipped']],
  schematic_rays:[[0,0,0,0,0,0,0,0,0],[0,0,0,0,0,0,0,1,0],[0,0,0,0,0,0,0,1,1]],
  schematic_fates:[['arriving'],['arriving'],['clipped']]
};
const boxes = new Map(), srcOn = new Map([['A',false]]), srcColor = new Map();
function $(id) {
  if (!boxes.has(id)) boxes.set(id,{dataset:{},checked:true});
  return boxes.get(id);
}
$('srcToggles').dataset.sources = JSON.stringify(data.sources.map(s=>[s.name,null,null]));
let view = 'persp';
rayToggles(data);
assert.equal($('n-arriving').textContent,1);
assert.equal($('n-clipped').textContent,1);
$('diffractedOn').checked = false;
rayToggles(data);
assert.equal($('n-clipped').textContent,0);
view = 'schematic';
rayToggles(data);
assert.equal($('n-arriving').textContent,1);
assert.equal($('n-clipped').textContent,1);
$('edgeOn').checked = false;
rayToggles(data);
assert.equal($('n-clipped').textContent,0);
"""
    subprocess.run(["node", "-"], input=script, text=True, check=True)
