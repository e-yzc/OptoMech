"""Run the measurement queue with deterministic pointer events and network completions."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_live_preview_shares_trace_and_coalesces_pointer_events():
    module = Path(__file__).parents[2] / "optomech/view/static/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const callbacks = [], requests = [], delivered = [];
globalThis.setTimeout = fn => callbacks.push(fn);
let x = 1, dragging = true;
const panel = name => ({
  query: () => ({model:'rays'}), pending() {},
  receive: (result, draft, waiting) => delivered.push([name,result.x,draft,waiting])
});
const refresh = liveMeasurements({
  getJSON: (url,opts) => new Promise(resolve => {
    const body = JSON.parse(opts.body);
    assert.equal(url,'./api/preview?version=v1');
    assert.ok(body.profile && body.throughput);
    const position = body.entries[0].x;
    requests.push({position,moving:body.moving,finish:() => resolve({
      profile:{x:position},throughput:{x:position}
    })});
  }),
  moving:() => dragging, entries:() => [{x}], stepQ:() => '&version=v1',
  panels:{profile:panel('profile'),throughput:panel('throughput')}
});
refresh();
const first = callbacks.shift()();
x = 2; refresh();
x = 3; refresh();
assert.equal(requests.length,1);
requests[0].finish();
await first;
assert.deepEqual(delivered,[['profile',1,true,true],['throughput',1,true,true]]);
const intermediate = callbacks.shift()();
assert.equal(requests[1].position,3);
dragging = false; refresh();
requests[1].finish();
await intermediate;
assert.equal(delivered.length,2); // no lower-resolution response after pointer-up
const final = callbacks.shift()();
assert.equal(requests[2].moving,false);
requests[2].finish();
await final;
assert.deepEqual(delivered.slice(2),[['profile',3,true,false],['throughput',3,true,false]]);
assert.equal(callbacks.length,0);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_ray_preview_refines_without_delaying_new_motion_or_replacing_undo():
    module = Path(__file__).parents[2] / "optomech/view/static/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const timers = new Map(), received = [], requests = [];
globalThis.setTimeout = (fn, ms) => { timers.set(ms,fn); return ms; };
globalThis.clearTimeout = key => timers.delete(key);
let x = 1;
const preview = liveRays({
  getJSON: (_,opts) => new Promise(resolve => {
    const {entries,ray_quality} = JSON.parse(opts.body);
    requests.push([entries[0].x,ray_quality,() => resolve(entries[0])]);
  }),
  entries:() => x ? [{x}] : [], stepQ:() => '&version=1', pending() {},
  receive: (drawing,quality) => received.push([drawing?.x,quality])
});
preview.update(true);
x = 2; preview.update(true);
const quick = timers.get(16)();
requests[0][2](); await quick;
const medium = timers.get(150)();
requests[1][2](); await medium;
const old = timers.get(400)();
x = 3; preview.update(true);
const fresh = timers.get(16)();
requests[3][2](); await fresh;
requests[2][2](); await old;
preview.update(false);
const settled = timers.get(400)();
requests[4][2](); await settled;
x = 4; preview.update(true);
const late = timers.get(16)();
x = 0; preview.update(false);
requests[5][2](); await late;
assert.deepEqual(received,[[2,'quick'],[2,'medium'],[3,'quick'],[3,'full'],[undefined,'saved']]);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
