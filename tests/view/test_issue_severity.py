"""Exercise live collision and warning updates in the viewer's Issues tab."""

import shutil
import subprocess

import pytest

from optomech.view import server


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer client")
def test_draft_collisions_and_duplicate_warnings():
    html = server._PAGE.read_text(encoding="utf-8")

    def function(name):
        start = html.index(f"function {name}(")
        return html[start:html.index("\n}", start) + 2]

    script = """
const assert = require('node:assert/strict');
const trialDrafts = null, selectionNames = ['lens'];
const lastData = null, view = 'schematic', byName = new Map(), componentLabels = {invalidate(){}};
const h = () => ({dataset:{}, append(){}, replaceChildren(){}, querySelectorAll:()=>[],
  classList:{toggle(name,on){this[name]=on;}}});
const nodes = {}, $ = id => nodes[id] ??= h();
""" + html[html.index("function openReview("):html.index("function reviewCounts(")]
    script += "\n".join(function(name) for name in ("panel", "hardwareReview", "showCollisions", "renderParts"))
    script += """
const pair = {message:'overlap',a:{element:'lens'},b:{element:'post'}};
const report = {collisions:[pair], diagnostics:['overlap','unmounted'], detectors:{}, parts_list:{items:[]}};
showCollisions(report.collisions);
panel({report, sources:[], elements:[], diagnostic_targets:{0:{hardware:true},1:{hardware:true}}});
const counts = text => assert.equal($('reviewCounts').textContent,text);
counts('1 error 1 warning');
showCollisions([]); // Moving the lens clear supersedes the saved report.
counts('1 warning');
showCollisions([pair]);
$('dismissWarnings').onclick();
counts('1 error');
assert.equal($('errorsTab').classList.error,true);
showCollisions([]);
counts('');
assert.equal($('errorsTab').classList.error,false);

// A warning received first and even dismissed must not mask an error.
setIssues('Analysis',[{text:'overlap'}]);
$('dismissWarnings').onclick();
showCollisions([pair]);
counts('1 error');
$('restoreWarnings').onclick();
counts('1 error 1 warning');
assert.equal($('dismissWarnings').hidden,false);
setIssues('Analysis',[]);
setIssues('Analysis',[{text:'overlap'}]);
counts('1 error 1 warning');
// Equal messages on different elements must keep both repair actions.
setIssues('Analysis',[]);
showCollisions([]);
setIssues('Hardware',['lens','post'].map(element=>({text:'needs mount',target:{element}})));
counts('2 warnings');
$('selectedIssues').checked=true;
$('selectedIssues').onchange();
assert.equal($('issueCounts').textContent,'1 shown · 2 warnings');
$('dismissWarnings').onclick();
counts('1 warning');
assert.equal(visibleIssues().length,2);
assert.ok(visibleIssues().every(i=>i.scope==='Saved'));
"""
    subprocess.run(["node", "-"], input=script, text=True, check=True)
