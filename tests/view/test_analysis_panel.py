"""Output comparisons retain the correct baseline and measurement settings."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).parents[2] / "optomech/view/static/bench/analysis.js").read_text()


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer interactions")
def test_analysis_comparison_and_navigation():
    script = """
import assert from 'node:assert/strict';
const nodes = {};
const $ = id => nodes[id] ??= {
  value:'', options:[{},{}], classList:{contains:()=>true},
  replaceChildren(...items){this.children=items;this.value=items[0]?.value ?? ''},
  append(item){this.children.push(item)},
  setAttribute(key,value){this[key]=value}
};
const h = (tag,attrs,...children) => ({tag,...attrs,children:children.flat().filter(Boolean)});
function flatten(node) { return [node,...node.children.flatMap(flatten)]; }
const values = () => flatten($('powerResults')).map(n=>n.text).filter(Boolean);
const scene = {elements:[{name:'probe',type:'monitor'}],sources:[{name:'laser',wavelength_nm:633}],
  report:{detectors:{},elements:{probe:{rays_clipped:0},iris:{rays_clipped:9}}}};
let opened,selected;
const panel = analysisPanel({$,h,num:String,trial:()=>true,refresh(){},setIssues(){},
  openProfile:(el,settings)=>opened=[el.name,settings],select:hit=>selected=hit});
panel.load(scene);
assert.equal($('clipCount').textContent,'1 affected');
assert.equal($('advancedMeasurements').hidden,true);
const report = power => ({launched_power:1,reference_power:1,
  rows:[{name:'probe',type:'monitor',power,throughput:power,direction:'forward'}]});
panel.receive(report(0.5),false,false);
assert.ok(values().includes('50%'));
assert.ok(!values().includes('Δ pp'));
panel.receive(report(0.75),true,false);
assert.match($('powerDraft').textContent,/Optimizer trial/);
assert.ok(values().includes('+25'));
flatten($('powerResults')).find(n=>n.tag==='button').onclick();
assert.deepEqual(opened,['probe',{model:'rays',source:'',direction:'forward'}]);
flatten($('powerBreakdown')).find(n=>n.tag==='button').onclick();
assert.deepEqual(selected,{kind:'element',name:'probe'});
panel.pending();
assert.equal($('exportPower').disabled,true);
panel.selectPower({model:'rays',source:'laser'});
assert.match($('powerScope').textContent,/laser/);
panel.receive(report(0.75),true,false);
assert.ok(!values().includes('+25'));
assert.equal(panel.needsBaseline(),true);
panel.receive(report(0),true,false,null,report(0.25));
assert.ok(values().includes('-25'));
assert.ok(flatten($('powerBreakdown')).some(n=>n.text==='Loss ∞ dB'));
panel.receive({error:'Unavailable'},true,false);
assert.equal($('powerDistribution').hidden,true);
assert.equal($('exportPower').disabled,true);
panel.load(null);
assert.equal($('rayClipping').hidden,true);
assert.equal($('powerSettings').hidden,true);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=SCRIPT + script, text=True, check=True)
