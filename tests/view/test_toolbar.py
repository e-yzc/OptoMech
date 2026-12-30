"""Toolbar view shortcuts, responsive grouping and contextual commands."""

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "optomech/view/static"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")


def run_js(check):
    script = "import assert from 'node:assert/strict';\n" + (STATIC / "tools.js").read_text()
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, cwd=STATIC, check=True)


def test_view_shortcuts_and_direct_views():
    run_js(r"""
import {readFileSync} from 'node:fs';
const html = readFileSync('index.html','utf8');
const direct = html.split('id="viewGroup"')[1].split('id="focalGuides"')[0];
const toolbarMarkup = html.split('id="toolbar"')[1].split('id="moreMenu" popover')[0];
assert.ok(!toolbarMarkup.includes('data-view='));
assert.match(toolbarMarkup,/id="add".*id="addSource".*id="addMonitor".*id="mountTools".*id="measureTools".*id="arrange".*id="distributeTools"/s);
assert.match(html.split('id="stage"')[1].split('<aside')[0],/id="fitView".*id="viewGroup"/s);
assert.ok(!direct.includes('data-view="fit"'));
assert.match(html.split('id="stage"')[1].split('<aside')[0],/data-view="fit"[^>]*aria-keyshortcuts="F"/);
assert.doesNotMatch(html,/id="(partTabs|viewTools|views)"/);
assert.match(toolbarMarkup,/id="groupSelection".*id="lockSelection".*id="moveExactly"/s);
assert.ok(html.split('<footer id="traceBar">')[1].split('</footer>')[0].includes('id="snapBtn"'));
function buttons(markup) {
  return [...markup.matchAll(/<button data-view="(\w+)" aria-keyshortcuts="(\d)"[^>]*>([^<]+)/g)]
    .map(([,view,key,label]) => ({
      dataset:{view},classList:{toggle(_,on){this.on=on}},
      getAttribute:k => k === 'aria-keyshortcuts' ? key : label,setAttribute(){}
    }));
}
const main = buttons(direct);
const controls = viewControls(()=>({querySelectorAll:()=>main}));
assert.deepEqual([...controls.keys].sort(),[['1','schematic'],['2','top'],['3','persp'],['4','iso']]);
assert.equal(controls.has('side'),false);
assert.deepEqual(main.map(b=>b.dataset.view),['schematic','top','persp','iso']);
for(const view of controls.keys.values()) {
  controls.show(view);
  assert.deepEqual(main.filter(b=>b.classList.on).map(b=>b.dataset.view),[view]);
}
""")


def test_command_aliases_follow_selection_and_only_run_eligible_actions():
    run_js("""
const results = [], search={focus(){}}, list={querySelectorAll:()=>[],append:b=>results.push(b)};
const nodes = {commands:{showModal(){},close(){}},commandList:list,commandSearch:search,noCommands:{}};
const document={querySelectorAll:()=>[],createElement:()=>({dataset:{},parentElement:list,
  classList:{remove(){},add(){}},scrollIntoView(){},click(){this.onclick()}})};
let selected=false, runs=0;
const open = commandPalette(id=>nodes[id],()=>{},[
  {label:'Auto-target',aliases:'aim',enabled:()=>selected,run:()=>runs++}
]);
open();
assert.equal(nodes.noCommands.hidden,false);
selected=true;
open();
search.value='AIM';
search.oninput();
assert.equal(results[0].hidden,false);
search.onkeydown({key:'Enter',preventDefault(){}});
assert.equal(runs,1);
selected=false;
results[0].click();
assert.equal(runs,1);
""")
