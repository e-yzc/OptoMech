"""The optimizer must keep a proposed placement separate from an editable draft."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")
def test_trial_requires_keep_and_never_overwrites_newer_edits():
    script = (Path(__file__).parents[2] / "optomech/view/static/bench/optimizer.js").read_text()
    script += """
import assert from 'node:assert/strict';
const nodes={},controls=new Map();
function h(tag,attrs={},...children) {
  const node={...attrs,style:{},children,addEventListener(){},querySelectorAll:()=>[],
    replaceChildren(...kids){this.options=this.children=kids; this.value=kids[0]?.value;},
    append(...kids){this.children.push(...kids);}};
  if (tag==='button'||tag==='input') controls.set(attrs.text||attrs['aria-label'],node);
  return node;
}
const $=id=>nodes[id]??=h('div');
const change=x=>[{group:'elements',name:'L',changes:{position:[x,0,0]}}];
const original=change(1), proposed=change(2);
let draft=original,overlay,kept=0,sent,blocked=false,valid=true;
const load=optimizerPanel({$,h,num:String,setIssues(){},highlight(){},ready:()=>true,
  selectionNames:()=>['L'],locks:{blocked:()=>blocked,isLocked:()=>false},draftEntries:()=>draft,
  getJSON:(_,request)=>{
    sent=JSON.parse(request.body);
    return {entries:proposed,valid,variables:[],targets:[{at:'D2',measure:'rms_radius_mm',start:2,value:1}]};
  },
  trialChanged:entries=>{overlay=entries;assert.equal(load.pending(),!!entries);load.draftChanged();},
  apply(entries){assert.ok(load.pending());draft=entries;kept++;load.draftChanged();}
});
const data={editor:{},version:'a',elements:[{name:'L',entry:{position:[0,0,0]}},
  {name:'D1',type:'detector'},{name:'D2',type:'monitor'}],sources:[]};
const submit=()=>$('optForm').onsubmit({preventDefault(){}});
load(data);
assert.ok(load.useGoal('D2'));
const x=controls.get('L X');
x.checked=true;
x.onchange();
assert.ok(controls.has('L · X ± mm'));
await submit();
assert.equal(sent.detector,'D2');
assert.deepEqual(sent.entries,original);
assert.equal(overlay,proposed);
assert.equal(draft,original);
assert.equal(kept,0);
assert.ok($('optForm').inert && $('optRun').disabled);
load.selection(['D1']);
assert.equal(load.useGoal('D1'),false);
assert.ok(load.pending());
controls.get('Discard').onclick();
assert.equal(draft,original);
assert.equal(overlay,null);
assert.ok(!$('optForm').inert);
await submit();
blocked=true;
controls.get('Keep changes').onclick();
assert.equal(draft,original);
assert.ok(load.pending());
blocked=false;
controls.get('Keep changes').onclick();
assert.equal(kept,1);
assert.equal(draft,proposed);
assert.equal(overlay,null);
draft=original;
await submit();
draft=change(9);
controls.get('Keep changes').onclick();
assert.equal(kept,1);
assert.deepEqual(draft,change(9));
assert.equal(overlay,null);
await submit();
load({...data,version:'b'});
assert.equal(overlay,null);
assert.equal(kept,1);
valid=false;
await submit();
assert.equal(overlay,null);
assert.equal(kept,1);
$('optClear').onclick();
assert.ok($('optRun').disabled);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")
def test_search_chart_tracks_rays_and_handles_missing_measurements():
    script = (Path(__file__).parents[2] / "optomech/view/static/bench/optimizer.js").read_text()
    script += """
import assert from 'node:assert/strict';
function h(tag,attrs={},...children) {
  return {tag,...attrs,children,append(...items){children.push(...items)},
    setAttribute(k,v){this[k]=v},getBoundingClientRect(){return {left:0,width:100}}};
}
const document={createElementNS:(_,tag)=>h(tag)};
function draw(values) {
  const history = values.map((value,i)=>({value,rays:[3,6,6,27][i],trial:i,
    kind:['start','accepted','rejected','verification'][i]}));
  const result={iterations:1,rays_traced:27,search:{history,accepted:1,rejected:1}};
  return progressPlot(h,String,result);
}
const chart=draw([-1,-2,null,-1.8]);
const slider=chart.children[1].children[1], readout=chart.children[2];
assert.equal(slider.role,'slider');
assert.match(readout.textContent,/Final check · 27 rays · -1.8/);
function press(key){slider.onkeydown({key,preventDefault(){}});}
press('Home');
assert.match(readout.textContent,/Start · 3 rays/);
press('ArrowRight');
assert.match(slider['aria-valuetext'],/Trial 1 · improved · 6 rays/);
press('ArrowRight');
assert.match(readout.textContent,/invalid/);
press('End');
assert.equal(slider['aria-valuenow'],3);
slider.onpointermove({clientX:0});
assert.equal(slider['aria-valuenow'],0);
for (const values of [[0,0,0,0],[1000,.01,1,.001],[null,null,null,null]]) {
  assert.doesNotMatch(JSON.stringify(draw(values)),/NaN|Infinity/);
}
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
