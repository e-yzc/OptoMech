"""Home must preserve drafts, groups, dimensions and locks even with no open editor."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_workspace_drafts_and_locks_follow_rename_and_clear_on_delete():
    static = Path(__file__).parents[2] / "optomech/view/static"
    home = (static / "home.html").read_text()
    script = (static / "recovery.js").read_text() + (static / "components.js").read_text()
    script += home[home.index("const designBase"):home.index("function openDesign")]
    script += """
import assert from 'node:assert/strict';
const storage = new Map();
const sessionStorage = {
  getItem:key => storage.get(key) ?? null,
  setItem:(key,value) => storage.set(key,value),
  removeItem:key => storage.delete(key)
};
const localStorage = sessionStorage;
const window = {addEventListener(){}}, opened = new Map(), editor = () => undefined;
const controls = {}, $ = id => controls[id] ??= {close(){},replaceChildren(){},showModal(){this.open=true}};
const refresh = () => {}, openDesign = () => {};
let template, target, result;
let posted;
const fetch = async (_,options) => { posted = JSON.parse(options.body); return {json:async()=>result}; };
async function submit(action,file,response) {
  template = action;
  target = {file};
  result = response;
  await $('create').onsubmit({preventDefault(){}});
}
"""
    script += home[home.index("$('create').onsubmit"):home.index("$('dialog').oncancel")]
    script += """
const scene = {editor:{},sources:[{name:'S',entry:{}}],elements:[{name:'L1',entry:{position:[75,0,0]}}]};
const key = JSON.stringify(['elements','L1']);
function open(file) {
  window.frameElement = {dataset:{recoveryKey:recoveryKey(file),lockKey:lockKey(file)}};
  const session = fieldRecovery({$,h:()=>({}),restore:changes => assert.deepEqual(changes.get(key).position,['85','0','0'])});
  session.review(scene);
  return session;
}
for (const standalone of [false,true]) {
  window.bench = standalone;
  $('folder').textContent = '/designs';
  const a = 'Beam #1.yml', b = 'Beam β.yaml';
  const groups = JSON.stringify([['S','L1']]);
  const dimensions = JSON.stringify([{id:'m1',kind:'height',anchors:[{name:'L1',group:'elements'}]}]);
  localStorage.setItem(measureKey(a),dimensions);
  localStorage.setItem(groupKey(a),groups);
  open(a).save(scene,new Map([[key,{position:['85','0','0']}]]));
  const names = ['L1'], history = [];
  const locks = componentLocks({state:()=>({names,data:scene,enabled:true}),status(){},refresh(){},
    remember:s=>history.push(s)});
  locks.toggle();
  assert.equal(locks.blocked(names),true);
  names.push('S');
  locks.toggle();
  assert.equal(locks.isLocked('S'),true);
  locks.apply(history.pop().lockChange);
  assert.equal(locks.isLocked('S'),false);
  assert.equal(locks.blocked(names),true);
  const other = lockKey(a);
  $('folder').textContent = '/other';
  assert.equal(localStorage.getItem(measureKey(a)),null);
  assert.notEqual(lockKey(a),other);
  assert.equal(storedDraft(a),null);
  $('folder').textContent = '/designs';
  const draft = storedDraft(a);
  assert.ok(draft);
  assert.equal(storage.get('optomech.fields.1:'+(standalone ? 'srcdoc' : '')+'/design/Beam%20%231.yml/'),draft);
  window.frameElement = null; // Manual reload returns to Home.
  await submit('rename',a,{error:'Name in use'});
  assert.equal(localStorage.getItem(measureKey(a)),dimensions);
  assert.equal(localStorage.getItem(groupKey(a)),groups);
  assert.equal(localStorage.getItem(lockKey(a)),'["L1"]');
  assert.equal(storedDraft(a),draft);
  await submit('rename',a,{file:b});
  assert.equal(localStorage.getItem(measureKey(a)),null);
  assert.equal(localStorage.getItem(measureKey(b)),dimensions);
  assert.equal(localStorage.getItem(groupKey(a)),null);
  assert.equal(localStorage.getItem(groupKey(b)),groups);
  assert.equal(localStorage.getItem(lockKey(a)),null);
  assert.equal(storedDraft(a),null);
  assert.equal(storedDraft(b),draft);
  open(b);
  assert.equal(componentLocks({}).isLocked('L1'),true);
  assert.ok($('recoverFields').open);
  $('keepFields').onclick();
  $('recoverFields').open = false;
  window.frameElement = null;
  await submit('duplicate',b,{file:a});
  assert.equal(localStorage.getItem(measureKey(a)),dimensions);
  assert.equal(localStorage.getItem(groupKey(a)),groups);
  assert.equal(localStorage.getItem(lockKey(a)),null);
  assert.equal(storedDraft(a),null);
  assert.equal(storedDraft(b),draft);
  await submit('delete',b,{deleted:b});
  assert.equal(localStorage.getItem(measureKey(b)),null);
  assert.equal(localStorage.getItem(measureKey(a)),dimensions);
  assert.equal(localStorage.getItem(groupKey(b)),null);
  assert.equal(localStorage.getItem(groupKey(a)),groups);
  assert.equal(localStorage.getItem(lockKey(b)),null);
  assert.equal(storedDraft(b),null);
  sessionStorage.setItem(recoveryKey(b),draft); // A stale key from an externally removed file.
  localStorage.setItem(groupKey(b),groups);
  localStorage.setItem(measureKey(b),dimensions);
  $('wavelength').value = '[488, 532, 640]';
  await submit('blank',null,{file:b});
  assert.deepEqual(posted.wavelength,[488,532,640]);
  assert.equal(localStorage.getItem(measureKey(b)),null);
  assert.equal(localStorage.getItem(groupKey(b)),null);
  assert.equal(storedDraft(b),null);
}
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_lock_changes_sync_and_undo_preserves_other_windows():
    static = Path(__file__).parents[2] / "optomech/view/static"
    viewer = (static / "index.html").read_text()
    script = (static / "components.js").read_text()
    script += viewer[viewer.index("const pendingHistory"):viewer.index("function previewPosition(")]
    script += viewer[viewer.index("function restorePending("):viewer.index("function draftEntries(")]
    script += """
import assert from 'node:assert/strict';
const storage = new Map(), listeners = [], key = 'design';
const localStorage = {
  getItem:key => storage.get(key) ?? null,
  setItem:(key,value) => storage.set(key,value),
  removeItem:key => storage.delete(key)
};
const window = {frameElement:{dataset:{lockKey:key}},
  addEventListener(type,fn){ assert.equal(type,'storage'); listeners.push(fn); }};
const data = {elements:['L1','Camera','M1'].map(name=>({name,entry:{}})),sources:[]};
const drafts = new Map(), selected = null, selectionNames = ['L1'], saving = false, drag = null;
const noop = () => {}, $ = () => ({}), select = noop, previewPositions = noop, historyButtons = noop, statusText = noop;
const refreshes = [];
const create = (names,record) => componentLocks({
  state:()=>({data,names,enabled:true}), remember:record, refresh:changed=>refreshes.push(changed), status:noop
});
const locks = create(selectionNames,remember), otherNames = ['L1'], other = create(otherNames,noop);
assert.equal(other.isLocked('L1'),false);
locks.toggle();
listeners[1]({key});
assert.equal(refreshes.at(-1),true);
assert.equal(other.blocked(otherNames),true);
remember(snapshotDrafts());
drafts.set('pos',[12]);
otherNames[0] = 'Camera';
other.toggle();
listeners[0]({key});
assert.equal(refreshes.at(-1),false);
history('undo');
assert.equal(drafts.size,0);
assert.ok(locks.isLocked('Camera') && locks.isLocked('L1'));
// A local undo can run before a queued storage event arrives.
otherNames[0] = 'M1';
other.toggle();
history('undo');
assert.deepEqual(JSON.parse(storage.get(key)),['Camera','M1']);
history('redo');
assert.deepEqual(JSON.parse(storage.get(key)),['Camera','L1','M1']);
history('redo');
assert.deepEqual(drafts.get('pos'),[12]);
assert.ok(locks.isLocked('Camera'));
localStorage.removeItem(key);
listeners[0]({key:null});
assert.equal(locks.isLocked('L1'),false);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_save_before_close_waits_for_scene_and_keeps_failed_edits():
    static = Path(__file__).parents[2] / "optomech/view/static"
    home = (static / "home.html").read_text()
    viewer = (static / "index.html").read_text()
    script = """
import assert from 'node:assert/strict';
let draft = null, saving = false, pendingNotes = 0, drag = null, version = 1, shownVersion = 1;
const editing = new Map(), drafts = new Map(), calls = [];
const key = JSON.stringify(['elements','L1']);
const nodes = {}, $ = id => nodes[id] ??= {
  showModal(){this.open=true},close(){this.open=false},focus(){},replaceChildren(){},
  querySelectorAll(){return [$('cancelExit'),$('discardExit'),$('saveExit')]}
};
const updateDocumentState = () => {}, renderNotes = () => {};
const noteOp = async op => calls.push(op);
let finish;
const saveEdit = async request => {
  calls.push(request.op);
  if (!await new Promise(resolve=>{finish=resolve})) return false;
  drafts.clear();
  return true;
};
const file='bench.yaml',close={},frame={inert:true,remove(){}},tab={remove(){}},render=()=>{};
const opened = new Set([file]);
const editor = () => state;
"""
    script += viewer[viewer.index("let trialDrafts = null;"):viewer.index("const scalarLabels")]
    script += viewer[viewer.index("function draftEntries()"):viewer.index("function saveAll()")]
    script += viewer[viewer.index("async function saveForClose()"):viewer.index("function pickSelection(")]
    script += """
const state = {saving:()=>saving,dirty,saveForClose,discardRecovery(){calls.push('discard')}};
"""
    script += home[home.index("    function removeTab()"):home.index("    tab.append(name,close)")]
    script += """
trialDrafts = new Map();
assert.ok(dirty());
await assert.rejects(saveForClose(), /Keep or discard/);
trialDrafts = null;
drafts.set(key,{position:['90','0','75']});
close.onclick();
$('cancelExit').onclick();
assert.ok(opened.has(file) && dirty());
close.onclick();
const pending = $('saveExit').onclick();
assert.ok(opened.has(file) && $('saveExit').disabled);
finish(false);
await pending;
assert.ok(opened.has(file) && dirty() && $('closeError').textContent);
assert.equal($('saveExit').disabled,false);
editing.set('a',{text:'adjust',revision:1});
draft = {note:{},textarea:{value:'new'},version};
const retry = $('saveExit').onclick();
await new Promise(resolve=>setImmediate(resolve));
assert.deepEqual(calls,['save','create','update','save']);
finish(true);
await retry;
assert.ok(!opened.has(file) && !dirty());
opened.add(file);
drafts.set(key,{position:['','0','75']});
close.onclick();
await $('saveExit').onclick();
assert.ok(opened.has(file) && dirty());
$('discardExit').onclick();
assert.equal(calls.at(-1),'discard');
assert.ok(!opened.has(file));
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
