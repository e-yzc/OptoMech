"""Local component groups must work independently of the optical scene file."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")


def run_groups(check):
    module = Path(__file__).parents[2] / "optomech/view/static/groups.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const storage = new Map(), events = [];
const localStorage = {
  getItem:key=>storage.get(key) ?? null,
  setItem:(key,value)=>storage.set(key,value),
  removeItem:key=>storage.delete(key)
};
const window = {frameElement:{dataset:{groupKey:'design'}},
  addEventListener:(event,fn)=>{assert.equal(event,'storage');events.push(fn)}};
const item = name=>({name,entry:{name}});
const data = {sources:[item('Beam')],elements:['A','B','C','D'].map(item)};
function session() {
  const state = {data,names:[],enabled:true};
  const undo = [], messages = [];
  const groups = componentGroups({state:()=>state,remember:entry=>undo.push(entry.groupChange),
    refresh:()=>{state.names=groups.expand(state.names)},status:text=>messages.push(text)});
  return {state,groups,undo,messages};
}
const {state,groups,undo,messages} = session();
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, check=True)


def test_group_selection_and_history():
    run_groups("""
state.names = ['B'];
groups.group();
assert.equal(undo.length,0);
state.names = ['B','Beam'];
groups.group();
assert.deepEqual(groups.members('Beam'),['B','Beam']);
assert.equal(groups.canGroup(state.names),false);
assert.equal(groups.canUngroup(state.names),true);
assert.deepEqual(groups.toggle(['A'],'Beam'),['A','B','Beam']);
assert.deepEqual(groups.toggle(['A','Beam','B'],'B'),['A']);
assert.deepEqual(groups.units(['Beam','A','B']),[['B','Beam'],['A']]);
state.names = ['A','C'];
groups.group();
state.names = ['Beam','A'];
groups.group();
assert.deepEqual(groups.list(),[['B','Beam','A','C']]);
const redo = groups.apply(undo.pop());
assert.deepEqual(groups.list(),[['B','Beam'],['A','C']]);
groups.apply(redo);
assert.deepEqual(session().groups.members('C'),['B','Beam','A','C']);
state.names = ['A'];
groups.ungroup();
assert.deepEqual(groups.list(),[]);
groups.apply(undo.pop());
assert.deepEqual(groups.members('A'),['B','Beam','A','C']);
state.enabled=false;
groups.ungroup();
assert.equal(groups.list().length,1);
""")


def test_delete_and_duplicate_undo_before_scene_reload():
    run_groups("""
state.names = ['A','B','Beam'];
groups.group();
const restore = groups.remove(['A','B','Beam']);
assert.deepEqual(groups.list(),[]);
state.data = {sources:[],elements:['C','D'].map(item)};
const remove = groups.apply(restore);
assert.deepEqual(groups.list(),[]);
state.data = data;
assert.deepEqual(groups.members('B'),['A','B','Beam']);
groups.apply(remove);
assert.deepEqual(groups.list(),[]);
groups.apply(restore);
const removeCopy = groups.add([['A2','B2','Beam2'],['C2']]);
assert.deepEqual(groups.members('A2'),['A2']);
state.data = {sources:[...data.sources,item('Beam2')],elements:[...data.elements,...['A2','B2','C2'].map(item)]};
assert.deepEqual(groups.members('A2'),['A2','B2','Beam2']);
assert.deepEqual(groups.members('C2'),['C2']);
groups.apply(removeCopy);
assert.deepEqual(groups.list(),[['A','B','Beam']]);
const restoreOne = groups.remove(['A']);
assert.deepEqual(groups.members('B'),['B','Beam']);
groups.apply(restoreOne);
assert.deepEqual(groups.members('B'),['A','B','Beam']);
""")


def test_storage_events_and_concurrent_group_changes():
    run_groups("""
const other = session();
other.state.names=['B'];
assert.deepEqual(other.groups.list(),[]);
state.names=['A','B'];
groups.group();
events[1]({key:'design'});
assert.deepEqual(other.state.names,['A','B']);
other.state.names=['C','D'];
other.groups.group();
const redo=groups.apply(undo.pop());
assert.deepEqual(groups.list(),[['C','D']]);
groups.apply(redo);
assert.deepEqual(groups.list(),[['A','B'],['C','D']]);
state.names=['A'];
groups.ungroup();
other.state.names=['A','Beam'];
other.groups.group();
groups.apply(undo.pop());
assert.deepEqual(groups.members('A'),['A','Beam']);
assert.match(messages.at(-1),/another window/);
storage.clear();
events[0]({key:null});
assert.deepEqual(groups.list(),[]);
""")


def test_invalid_and_unavailable_group_preferences():
    run_groups("""
storage.set('design',JSON.stringify([[],['B','B'],['A','B'],['B','C'],[false,'D']]));
assert.deepEqual(groups.list(),[['A','B']]);
localStorage.getItem = ()=>{throw Error('storage disabled')};
state.names=['Beam','C'];
groups.group();
assert.deepEqual(groups.members('C'),['Beam','C']);
assert.match(messages.at(-1),/until this editor closes/);
groups.apply(undo.pop());
assert.deepEqual(groups.members('C'),['C']);
""")


def test_save_keeps_group_changes_paired_with_delete_and_paste():
    viewer = (Path(__file__).parents[2] / "optomech/view/static/index.html").read_text()
    history = viewer[viewer.index("const pendingHistory"):viewer.index("function previewPosition(")]
    history += viewer[viewer.index("async function saveEdit("):viewer.index("for (const op of ['undo', 'redo'])")]
    history += viewer[viewer.index("function history(op)"):viewer.index("function draftEntries(")]
    history += "function poll() { const data = {version:shownVersion};\n"
    history += viewer[viewer.index("    const ownEdit ="):viewer.index("    showBench(data);")]
    history += "}\n"
    run_groups(history + """
let trialDrafts = null, saving = false, drag = null, savedEdit = null, shownVersion = 1;
const drafts = new Map(), selected = null, selectionNames = [];
const noop = () => {}, historyButtons = noop, statusText = noop, select = noop, fit = noop;
const $ = () => ({close:noop});
const getJSON = async () => ({version:++shownVersion});
const key = JSON.stringify(['elements','C']);
async function moveAndSave() {
  remember(snapshotDrafts());
  drafts.set(key,{position:['1','0','0']});
  assert.ok(await saveEdit({op:'save'},shownVersion));
  assert.equal(drafts.size,0);
}
state.names = ['A','B'];
groups.group();
assert.ok(await saveEdit({op:'delete',names:state.names},shownVersion));
assert.deepEqual(groups.list(),[]);
await moveAndSave();
await history('undo');
assert.deepEqual(groups.list(),[]);
await history('undo');
assert.deepEqual(groups.list(),[['A','B']]);
await history('redo');
assert.deepEqual(groups.list(),[]);
await history('redo');
await history('undo');
await history('undo');
assert.ok(await saveEdit({op:'paste',items:[{name:'C'},{name:'D'}],groups:[['C','D']]},shownVersion));
await moveAndSave();
await history('undo');
assert.deepEqual(groups.list(),[['A','B'],['C','D']]);
await history('undo');
assert.deepEqual(groups.list(),[['A','B']]);
await history('redo');
assert.deepEqual(groups.list(),[['A','B'],['C','D']]);
""")


def test_concurrent_regroup_cancels_stale_delete_and_drag():
    static = Path(__file__).parents[2] / "optomech/view/static"
    viewer = (static / "index.html").read_text()
    code = (static / "components.js").read_text()
    code += viewer[viewer.index("const pendingHistory"):viewer.index("function previewPosition(")]
    code += viewer[viewer.index("function restorePending("):viewer.index("function history(op)")]
    code += viewer[viewer.index("function beginTransform()"):viewer.index("const arrange = arrangement(")]
    run_groups(code + """
const other = session(), drafts = new Map(), locks = {blocked:()=>false};
const noop = ()=>{}, nodes = {}, $ = id=>nodes[id] ??= {
  replaceChildren:noop, addEventListener:noop, showModal(){this.open=true}, close(){this.open=false}
};
let saves = 0;
const removal = () => confirmRemoval({$,h:noop,getJSON:noop,data,names:['A'],notes:[],drafts,
  locks,groups,save:()=>saves++});
await removal();
other.state.names = ['A','B'];
other.groups.group();
// Confirm before the queued storage event reaches this editor.
await $('deleteConfirm').onclick();
assert.equal(saves,0);
assert.ok($('deleteConfirm').disabled);
assert.match($('deleteCheck').textContent,/Grouping changed/);
const selected = {name:'A'}, selectionNames = ['A','B'], editState = ()=>({enabled:true});
let drag = null;
const select = noop, historyButtons = noop, renderInspect = noop, rayPreview = {update:noop};
const refreshLive = noop, previewPositions = noop, statusText = msg=>messages.push(msg);
const key = JSON.stringify(['elements','A']);
drafts.set(key,1);
beginTransform();
drafts.set(key,2);
other.groups.ungroup();
events[0]({key:'design'});
finishTransform(false);
assert.equal(drafts.get(key),1);
assert.equal(pendingHistory.undo.length,0);
assert.match(messages.at(-1),/Grouping changed/);
// An unrelated edit must not interfere with the confirmation.
drafts.clear();
await removal();
other.state.names = ['C','D'];
other.groups.group();
await $('deleteConfirm').onclick();
assert.equal(saves,1);
""")
