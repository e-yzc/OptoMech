"""Scene tree navigation, filtering and row actions."""

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "optomech/view/static"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer interactions")


def test_scene_tree():
    script = (STATIC / "bench/scene-tree.js").read_text()
    script += (STATIC / "shared/components.js").read_text()
    script += """
import assert from 'node:assert/strict';
const window={addEventListener(){},frameElement:{dataset:{lockKey:'test'}}};
const localStorage={getItem(){return '[]'},setItem(){}};
const nodes={}, $=id=>nodes[id];
let focused, clicked, inspected, change;
function h(tag,attrs={},...children) {
  const el={tag,children:[],classList:{toggle(){}},style:{},value:'',...attrs,
    setAttribute(k,v){this[k]=v},
    get textContent(){return this.text??this.children.map(c=>c.textContent).join('')},
    set textContent(value){this.text=value},
    append(...kids){this.children.push(...kids.filter(Boolean))},
    replaceChildren(...kids){this.children=[];this.append(...kids)},
    focus(){focused=this},scrollIntoView(){},click(){this.onclick({})}};
  if (attrs.id) nodes[attrs.id]=el;
  el.append(...children.flat());
  return el;
}
const document={createElementNS:(_,tag)=>h(tag)};
const panel=h('div',{id:'sceneQuery',parentElement:h('div')});
const root=h('div',{id:'tree'}), search=h('input',{id:'search'});
const grouped=['L1','L2'], groups={list:()=>[grouped],members:n=>grouped.includes(n)?grouped:[n]};
const data={editor:true,report:{},sources:[],elements:[
  {name:'L1',type:'lens',entry:{},stack:{parts:{holder:{part_number:'LMR1'}}}},
  {name:'L2',type:'lens',entry:{}},{name:'Cam',type:'detector',entry:{}}]};
const locks=componentLocks({state:()=>({names:['Cam'],enabled:true,data}),remember:c=>change=c,
  refresh(){},status(){}});
const hidden=new Set();
const tree=sceneTree({$,h,groups,locks,choose:hit=>clicked=hit,inspect:hit=>inspected=hit,
  isHidden:n=>hidden.has(n),toggleVisibility:n=>{hidden.add(n);tree.visibility()}});
tree(data,[]);
const [group,detectors,empty]=root.children;
const [heading,body]=group.children;
assert.equal(heading.children[0].text,'Group 1');
assert.equal(body.children.length,2);
assert.equal(detectors.children[1].children.length,1);
heading.click();
assert.equal(body.hidden,true);
search.value='l1 LMR1';search.oninput();
assert.equal(body.hidden,false);
const [row,parts]=body.children[0].children;
assert.equal(parts.hidden,false);
assert.equal(body.children[1].hidden,true);
assert.equal(detectors.hidden,true);
parts.children[0].click();
assert.equal(clicked.role,'holder');
search.onkeydown({key:'Enter',preventDefault(){}});
assert.deepEqual(clicked,{kind:'element',name:'L1'});
assert.equal(inspected,undefined);
row.children[1].ondblclick();
assert.equal(inspected.name,'L1');
search.value='';search.oninput();
assert.equal(body.hidden,true);
const category=$('sceneCategory');
category.value='Detectors';category.onchange();
assert.equal(group.hidden,true);
tree.selection(['L1','L2'],'L2');
$('sceneReveal').click();
assert.equal(category.value,'');
assert.equal(body.hidden,false);
assert.equal(focused['data-name'],'L2');
row.children.find(b=>b['aria-label']==='Lock L1').click();
assert.deepEqual(change,{lockChange:{names:['L1'],lock:false}});
row.children.find(b=>b['aria-label']==='Hide L1').click();
category.value='Hidden';category.onchange();
assert.ok(body.children[1].hidden && !body.children[0].hidden);
category.value='Selected';category.onchange();
assert.ok(detectors.hidden && !group.hidden);
tree.selection([],null);
assert.ok(!empty.hidden && $('sceneReveal').disabled);
empty.children.at(-1).click();
$('sceneFold').click();
assert.ok(body.hidden && detectors.children[1].hidden);
$('sceneFold').click();
assert.ok(!body.hidden && !detectors.children[1].hidden);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
