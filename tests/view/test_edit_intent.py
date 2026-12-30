"""Keyboard, draft placement and history boundaries in the bench editor."""

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "optomech/view/static"
PAGE = (STATIC / "index.html").read_text()
PICKER = (STATIC / "picker.js").read_text()
MOUNTS = (STATIC / "mounts.js").read_text()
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
