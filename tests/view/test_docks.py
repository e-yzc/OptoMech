"""Default bench panels and saved positions."""

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "optomech/view/static"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer controls")


def test_dock_layout_defaults_and_saved_positions():
    script = (STATIC / "bench/docks.js").read_text() + """
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const html = readFileSync('../index.html', 'utf8');
const tabs = [...html.matchAll(/<button data-tab="(\\w+)"/g)].map(match => match[1]);
const slots = ['right','right2','bottom','left'];
const plan = (saved=[]) => dockLayout(tabs,saved,slots);
const group = side => plan().filter(row => row.side === side).map(row => row.tab);
assert.deepEqual(group('right'), ['scene','inspect','layers']);
assert.deepEqual(group('right2'), ['monitors','analysis']);
assert.deepEqual(group('bottom'), ['optimizer','tolerance','errors','notes','session']);
const position = {tab:'inspect',side:'float',left:12,top:15,width:310,height:240};
const saved = [{tab:'analysis',side:'left'},position,{tab:'analysis',side:'right'},
  {tab:'gone',side:'bottom'},{tab:'session',side:'float'},{tab:'layers',side:'missing'}];
const restored = plan(saved);
assert.deepEqual(restored.slice(0,2),saved.slice(0,2));
assert.equal(restored.find(row => row.tab === 'layers').side,'right');
assert.equal(restored.find(row => row.tab === 'tolerance').side,'bottom');
assert.equal(plan([{tab:'tolerance',side:'left'}]).find(row => row.tab === 'tolerance').side,'left');
assert.equal(restored.find(row => row.tab === 'session').side,'bottom');
assert.deepEqual(restored.map(row => row.tab).sort(),[...tabs].sort());
"""
    subprocess.run(["node", "--input-type=module", "-"], cwd=STATIC / "bench", input=script, text=True, check=True)
