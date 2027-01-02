"""Keyboard, draft placement and history boundaries in the bench editor."""

import shutil
import subprocess
from pathlib import Path

import pytest

from optomech.view.assets import page_source

STATIC = Path(__file__).parents[2] / "optomech/view/static"
PAGE = page_source("index.html")
PICKER = (STATIC / "bench/picker.js").read_text()
MOUNTS = (STATIC / "bench/mounts.js").read_text()
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer interactions")


def run_js(script):
    subprocess.run(["node", "--input-type=module", "-"],
                   input="import assert from 'node:assert/strict';\n" + script, text=True, check=True)


def test_enter_previews_search_results_and_finishes_the_current_field():
    script = """
const nodes = {}, $ = id => nodes[id] ??= {}, form = {};
let focus = 0, blurred = 0, prevented = 0, selected = {}, analysis = 0;
const list = {querySelector:()=>({focus:()=>focus++})}, openAnalysis = () => analysis++;
const event = {key:'Enter',preventDefault:()=>prevented++,target:{
  matches:()=>true,reportValidity:()=>true,blur:()=>blurred++}};
"""
    script += PICKER[PICKER.index("  $('partQuery').onkeydown"):PICKER.index("  $('category').onchange")]
    start = PAGE.index("  form.onkeydown = e =>", PAGE.index("function replaceAction("))
    script += PAGE[start:PAGE.index("  update();", start)]
    run_js(script + """
$('partQuery').onkeydown(event);
assert.equal(focus,1);
selected = null;
$('analysisMatch').hidden = true;
$('partQuery').onkeydown(event);
assert.equal(analysis,0);
$('analysisMatch').hidden = false;
$('partQuery').onkeydown(event);
assert.equal(analysis,1);
form.onkeydown(event);
assert.equal(blurred,1);
form.onsubmit(event);
assert.equal(prevented,5);
""")


def test_placement_requires_saved_reference_but_allows_absolute_and_unrelated_edits():
    script = """
const drafts = new Map(), references = [{name:'L1'},{name:'L2'}], reference = {value:'0'};
const replacement = false, busy = false, errors = [], partError = text=>errors.push(text);
const api = {
"""
    script += PAGE[PAGE.index("  unsavedReference(name)"):PAGE.index("  canReplace:item")]
    script += "};\nconst form = {}, $ = () => form;\n"
    start = PICKER.index("  $('partForm').onsubmit")
    script += PICKER[start:PICKER.index("    const request = replacement", start)]
    run_js(script + """
    return 'allowed';
  };
const submit = () => form.onsubmit({preventDefault(){}});
const key = JSON.stringify(['elements','L1']);
drafts.set(key,{position:['25','0','75']});
assert.equal(await submit(),undefined);
assert.match(errors.at(-1),/L1.*save.*Absolute/);
reference.value = '1';
assert.equal(await submit(),'allowed');
reference.value = 'ray';
assert.equal(await submit(),undefined);
reference.value = '';
assert.equal(await submit(),'allowed');
reference.value = '0';
drafts.set(key,{diameter:['25']});
assert.equal(await submit(),'allowed');
drafts.clear();
assert.equal(await submit(),'allowed');
""")


def test_history_labels_distinguish_local_draft_and_file_writes():
    run_js(PAGE[PAGE.index("function historyLabel("):PAGE.index("function historyButtons(")] + """
const key = JSON.stringify(['elements','L1']);
const scope = {action:'saved changes to',names:['L1','L2']};
const drafts = new Map([[key,{position:['0','0','0']}]]);
assert.match(historyLabel('undo',{drafts:new Map()},scope,drafts),/^Undo draft changes to L1$/);
assert.match(historyLabel('redo',{lockChange:{names:['L1']}},scope),/lock change for L1 .*local/);
assert.match(historyLabel('undo',{measureChange:{}},scope),/measurement change .*local/);
assert.match(historyLabel('undo',{saved:true},scope),/saved changes to L1, L2 .*writes scene file/);
assert.match(historyLabel('redo',undefined,scope),/^Redo .*writes scene file/);
""")


def test_remove_is_reversible_and_only_apply_commits_the_combined_plan():
    script = """
const removals = new Set(), locks = new Map([['L2',{post:'TR30/M'}]]), key = 'plan';
const edited = new Set(), choices = new Map(), alternatives = new Map(), restoreLocks = () => {};
const actions = {}, button = (label,click) => {actions[label]=click;};
const elm = () => ({entry:{mount:{}}}), h = () => ({append(){}}), refresh = () => {}, render = () => {};
const stack = () => [], warnings = () => {}, alternativesControl = () => {}, disclosure = () => {};
const saved = [], commit = request => saved.push(request), data = () => ({table:{}});
const accepted = {key,version:1,request:{entries:[]}};
const plan = {items:[{name:'L1',mount:null,remove:true},{name:'L2',mount:{post:'TR30/M'}}]};
"""
    script += MOUNTS[MOUNTS.index("  function resetStack("):MOUNTS.index("  function alternativesControl(")]
    script += MOUNTS[MOUNTS.index("  function card("):MOUNTS.index("  function render()")]
    script += MOUNTS[MOUNTS.index("  function applyPlan()"):MOUNTS.index("  return {open,close,refresh")]
    run_js(script + """
card({name:'L1'});
actions.Remove();
assert.ok(removals.has('L1'));
card(plan.items[0]);
actions.Keep();
assert.equal(removals.size,0);
actions.Remove();
assert.equal(saved.length,0);
applyPlan();
assert.equal(saved.length,1);
assert.deepEqual(saved[0].items,[{name:'L1',mount:null,locks:[]},
  {name:'L2',mount:{post:'TR30/M'},locks:['post']}]);
edited.add('L2');
choices.set('L2',plan.items[1].mount);
card(plan.items[1]);
actions.Reset();
assert.ok(!edited.has('L2') && !choices.has('L2'));
assert.ok(removals.has('L1'));
assert.equal(saved.length,1);
""")


def test_auto_mount_scope_keeps_the_existing_draft_and_uses_explicit_targets():
    script = """
const elements = [{name:'M',stack:{}},{name:'L',stack:{}},{name:'U'},{name:'C'},{name:'D',type:'monitor'}];
const data = () => ({editor:true,elements,report:{mechanics:{cages:{bench:{members:['C']}}}}});
const elm = name => elements.find(el => el.name === name);
const panel = {hidden:false}, selectedScope = {setAttribute(){}}, automaticScope = selectedScope, scope = {};
const entries = () => [], stepQ = () => '', raiseWindow = () => {}, render = () => {};
const arm = () => {}, feedback = () => {}, syncButtons = () => {}, browsing = new Map();
let automatic=false, names=['M'], key, pending, vendor, saving=false, session=1;
const edited = new Set(['M']), removals = new Set(['L']), choices = new Map();
const locks = new Map([['M',{post:'TR30/M'}]]), board={part:'MB6090/M',corner:[1,2]};
"""
    script += MOUNTS[MOUNTS.index("  function refresh("):MOUNTS.index("  function propose(")]
    script += MOUNTS[MOUNTS.index("  function visibleNames("):MOUNTS.index("  function chooseStack(")]
    run_js(script + """
await open(null);
assert.deepEqual(pending.request.names,['U','M','L']);
assert.deepEqual(pending.request.locks,{M:{post:'TR30/M'}});
assert.deepEqual(pending.request.removals,['L']);
assert.deepEqual(pending.request.table,board);
selection(names);
assert.deepEqual(pending.request.names,['M','L']);
assert.deepEqual(pending.request.table,board);
assert.deepEqual(pending.request.locks,{M:{post:'TR30/M'}});
assert.deepEqual(pending.request.removals,['L']);
""")


def test_browsing_mount_alternatives_does_not_stage_a_replacement():
    script = """
const key='draft', session=1, saving=false, accepted={key,session,request:{entries:[],names:[]}};
const pending=undefined, inflight=undefined, browsing=new Map(), choices=new Map(), edited=new Set();
const alternatives=new Map(), locks=new Map(), saved=[], commit=request=>saved.push(request);
const plan={boardChanged:true,table:{part:'MB6090/M'},items:[]};
const elm=()=>({stack:{post:'TR20/M'}}), render=()=>{}, refresh=()=>{}, restoreLocks=()=>{};
const dropdown=(label,items,value,onchange)=>({items,value,onchange}), option=(value,text)=>({value,text});
const propose=async (job,request)=>{
  assert.deepEqual(request.names,['M']);
  return {items:[{name:'M',mount:{post:'TR30/M'},alternatives:[{mount:{post:'TR40/M'}}]}]};
};
"""
    script += MOUNTS[MOUNTS.index("  function chooseStack("):MOUNTS.index("  function updateLock(")]
    script += MOUNTS[MOUNTS.index("  async function findAlternatives("):MOUNTS.index("  function warnings(")]
    script += MOUNTS[MOUNTS.index("  function applyPlan()"):MOUNTS.index("  return {open,close,refresh")]
    run_js(script + """
await findAlternatives('M');
const control=alternativesControl({name:'M',installed:true});
assert.equal(control.value,'installed');
assert.equal(edited.size,0);
assert.deepEqual(accepted.request.names,[]);
applyPlan();
assert.deepEqual(saved,[{op:'mounts',table:plan.table,items:[],entries:[]}]);
control.onchange('');
assert.ok(edited.has('M'));
control.onchange('0');
assert.deepEqual(choices.get('M'),{post:'TR40/M'});
control.onchange('installed');
assert.equal(edited.size,0);
assert.equal(choices.size,0);
""")
