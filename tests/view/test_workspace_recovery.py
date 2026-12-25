"""Home must preserve drafts across file operations even with no open editor."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_workspace_drafts_follow_rename_and_clear_on_delete():
    static = Path(__file__).parents[2] / "optomech/view/static"
    home = (static / "home.html").read_text()
    script = (static / "recovery.js").read_text()
    script += home[home.index("const designBase"):home.index("function openDesign")]
    script += """
import assert from 'node:assert/strict';
const storage = new Map();
const sessionStorage = {
  getItem:key => storage.get(key) ?? null,
  setItem:(key,value) => storage.set(key,value),
  removeItem:key => storage.delete(key)
};
const window = {}, opened = new Map(), editor = () => undefined;
const controls = {}, $ = id => controls[id] ??= {close(){},replaceChildren(){},showModal(){this.open=true}};
const refresh = () => {}, openDesign = () => {};
let template, target, result;
const fetch = async () => ({json:async()=>result});
async function submit(action,file,response) {
  template = action;
  target = {file};
  result = response;
  await $('create').onsubmit({preventDefault(){}});
}
"""
    script += home[home.index("$('create').onsubmit"):home.index("$('dialog').oncancel")]
    script += """
const scene = {editor:{},elements:[{name:'L1',entry:{position:[75,0,0]}}]};
const key = JSON.stringify(['elements','L1']);
function open(file) {
  window.frameElement = {dataset:{recoveryKey:recoveryKey(file)}};
  const session = fieldRecovery({$,h:()=>({}),restore:changes => assert.deepEqual(changes.get(key).position,['85','0','0'])});
  session.review(scene);
  return session;
}
for (const standalone of [false,true]) {
  window.bench = standalone;
  const a = 'Beam #1.yml', b = 'Beam β.yaml';
  open(a).save(scene,new Map([[key,{position:['85','0','0']}]]));
  const draft = storedDraft(a);
  assert.ok(draft);
  assert.equal(storage.get('optomech.fields.1:'+(standalone ? 'srcdoc' : '')+'/design/Beam%20%231.yml/'),draft);
  window.frameElement = null; // Manual reload returns to Home.
  await submit('rename',a,{error:'Name in use'});
  assert.equal(storedDraft(a),draft);
  await submit('rename',a,{file:b});
  assert.equal(storedDraft(a),null);
  assert.equal(storedDraft(b),draft);
  open(b);
  assert.ok($('recoverFields').open);
  $('keepFields').onclick();
  $('recoverFields').open = false;
  window.frameElement = null;
  await submit('duplicate',b,{file:a});
  assert.equal(storedDraft(a),null);
  assert.equal(storedDraft(b),draft);
  await submit('delete',b,{deleted:b});
  assert.equal(storedDraft(b),null);
  sessionStorage.setItem(recoveryKey(b),draft); // A stale key from an externally removed file.
  await submit('blank',null,{file:b});
  assert.equal(storedDraft(b),null);
}
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
