"""The Properties panel distinguishes selection actions from individual edits."""

import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = (Path(__file__).parents[2] / "optomech/view/static/index.html").read_text()
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer interactions")


def run_js(script):
    subprocess.run(["node", "--input-type=module", "-"],
                   input="import assert from 'node:assert/strict';\n" + script, text=True, check=True)


def test_individual_member_switch_preserves_selection_and_offsets_use_the_whole_selection():
    script = PAGE[PAGE.index("function selectionProperties("):PAGE.index("function chiefBlock(")]
    run_js(script + """
let selectionNames=['L1','L2','laser'], changed, delta;
const lastData={sources:[{name:'laser'}]}, item={name:'L2'}, nodes={};
const $=id=>nodes[id]??={};
function h(tag,attrs,...children) {
  const node={tag,...attrs,children:children.flat(),isConnected:true,focus(){},reset(){}};
  if(attrs.id) nodes[attrs.id]=node;
  return node;
}
const groups={members:name=>[name]}, locks={isLocked:()=>false,actionButton:()=>null};
const arrange={translate:offset=>{delta=offset;return true}};
const mountSelection=()=>[], moveExactly=()=>{}, deleteButton=()=>null;
const select=(hit,names)=>changed={hit,names};
const panel=selectionProperties(item);
assert.equal(panel.children[0].children[0].text,'3 selected');
const offsets=panel.children.find(n=>n?.tag==='form');
offsets.children.filter(n=>n.tag==='label').forEach((label,i)=>label.children[1].valueAsNumber=[1,0,-2][i]);
offsets.onsubmit({preventDefault(){}});
assert.deepEqual(delta,[1,0,-2]);
const member=individualProperties(item,'scope',false);
assert.equal(member.open,null);
const picker=$('inspectMember');
assert.equal(picker.value,'L2');
picker.value='laser';
picker.onchange();
assert.deepEqual(changed,{hit:{kind:'source',name:'laser'},names:['L1','L2','laser']});
selectionNames=['laser'];
delta=null;
offsets.onsubmit({preventDefault(){}});
assert.equal(delta,null);
""")


def test_editing_one_member_preserves_hidden_fine_adjustments():
    script = PAGE[PAGE.index("function properties(item, group)"):PAGE.index("// Position drafts move")]
    run_js(script + """
const selectionNames=['M1','M2'],key=JSON.stringify(['elements','M1']);
const drafts=new Map([[key,{adjust_yaw_deg:['0.2']}]]);
const lastData={editor:true},version=1,shownVersion=1,scalarLabels={},drag=true;
const locks={isLocked:()=>false}, mountPitchError=()=>'',historyButtons=()=>{},previewPositions=()=>{};
const inputs=[];
function h(tag,attrs,...children) {
  const node={tag,...attrs,children,defaultValue:attrs.value,classList:{toggle(){}},
    get childElementCount(){return children.length},append(...kids){children.push(...kids)},
    addEventListener(){},querySelector(){return null}};
  if(tag==='input') inputs.push(node);
  return node;
}
const numericField=(_,input)=>input;
const form=properties({name:'M1',entry:{position:[2,4,6]}},'elements');
assert.deepEqual(drafts.get(key),{adjust_yaw_deg:['0.2']});
inputs[0].value=7;
form.oninput({target:inputs[0]});
assert.deepEqual(drafts.get(key),{adjust_yaw_deg:['0.2'],position:[7,4,6]});
assert.equal(drafts.size,1);
""")
