"""The optimizer must keep a proposed placement separate from an editable draft."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")
def test_trial_requires_keep_and_never_overwrites_newer_edits():
    script = (Path(__file__).parents[2] / "optomech/view/static/optimizer.js").read_text()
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
