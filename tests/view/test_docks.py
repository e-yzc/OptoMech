"""Default bench panels, compact navigation and saved positions."""

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "optomech/view/static"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")


def test_dock_layout_defaults_and_saved_positions():
    script = (STATIC / "docks.js").read_text() + """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const html = readFileSync('index.html', 'utf8');
const tabs = [...html.matchAll(/<button data-tab="(\\w+)"/g)].map(match => match[1]);
const slots = ['right','right2','bottom','left'];
const plan = (saved=[], narrow=false) => dockLayout(tabs,saved,slots,narrow);
const group = side => plan().filter(row => row.side === side).map(row => row.tab);
assert.deepEqual(group('right'), ['scene','inspect','layers']);
assert.deepEqual(group('right2'), ['monitors','analysis']);
assert.deepEqual(group('bottom'), ['optimizer','errors','notes','session']);
const compact = plan([],true);
assert.ok(compact.every(row => row.side === 'bottom'));
assert.deepEqual(compact.map(row => row.tab),plan().map(row => row.tab));
const position = {tab:'inspect',side:'float',left:12,top:15,width:310,height:240};
const saved = [{tab:'analysis',side:'left'},position,{tab:'analysis',side:'right'},
  {tab:'gone',side:'bottom'},{tab:'session',side:'float'},{tab:'layers',side:'missing'}];
const restored = plan(saved);
assert.deepEqual(restored.slice(0,2),saved.slice(0,2));
assert.equal(restored.find(row => row.tab === 'layers').side,'right');
assert.equal(restored.find(row => row.tab === 'session').side,'bottom');
assert.deepEqual(restored.map(row => row.tab).sort(),[...tabs].sort());
"""
    subprocess.run(["node", "--input-type=module", "-"], cwd=STATIC, input=script, text=True, check=True)
