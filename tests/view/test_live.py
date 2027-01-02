"""Run the measurement queue with deterministic pointer events and network completions."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_progress_ignores_fast_polls_and_tracks_overlapping_requests():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
let now = 0, delay, tick;
globalThis.performance = {now:()=>now};
globalThis.setTimeout = fn => { delay = fn; };
globalThis.clearTimeout = () => { delay = null; };
globalThis.setInterval = fn => { tick = fn; };
globalThis.clearInterval = () => { tick = null; };
const host = () => ({prepend(bar) { bar.parentElement = this; }});
const nodes = {busy:{hidden:true},traceTask:{},traceTime:{},stage:host(),traceBar:host()};
const start = traceProgress(id => nodes[id]);
start('Idle poll')();
assert.equal(delay,null);
assert.ok(nodes.busy.hidden);
const opened = start('Tracing scene',true);
delay();
assert.equal(nodes.busy.parentElement,nodes.stage);
assert.ok(!nodes.busy.hidden);
now = 1000;
const measured = start('Computing profile');
now = 3000;
tick();
assert.equal(nodes.traceTime.textContent,'3 s');
opened();
assert.equal(nodes.busy.parentElement,nodes.traceBar);
assert.equal(nodes.traceTask.textContent,'Computing profile');
assert.equal(nodes.traceTime.textContent,'2 s');
measured();
assert.ok(nodes.busy.hidden);
assert.equal(tick,null);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_live_measurements_defer_until_release_and_reject_stale_traces():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const callbacks = [], requests = [], delivered = [];
globalThis.setTimeout = fn => callbacks.push(fn);
let x = 1, dragging = false;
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
// A timer scheduled before pointer-down must not start a full trace.
refresh();
dragging = true;
await callbacks.shift()();
assert.equal(requests.length,0);
dragging = false; refresh();
const first = callbacks.shift()();
dragging = true;
x = 2; refresh();
x = 3; refresh(true);
assert.equal(requests.length,1);
requests[0].finish();
await first;
assert.deepEqual(delivered,[]);
assert.equal(callbacks.length,0);
x = 4; refresh();
x = 3; refresh();
assert.equal(callbacks.length,0);
dragging = false; refresh();
const second = callbacks.shift()();
assert.equal(requests[1].position,3);
// Subsequent drag and release supersede the unfinished measurement.
dragging = true; x = 5; refresh();
dragging = false; refresh();
requests[1].finish();
await second;
assert.deepEqual(delivered,[]);
const final = callbacks.shift()();
assert.ok(!requests[2].moving);
requests[2].finish();
await final;
assert.deepEqual(delivered,[['profile',5,true,false],['throughput',5,true,false]]);
refresh();
assert.equal(callbacks.length,0);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_field_profile_refines_only_the_current_measurement():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/live.js"
    script = module.read_text() + """
import assert from 'node:assert/strict';
const timers = new Set(), requests = [], shown = [];
globalThis.setTimeout = fn => { timers.add(fn); return fn; };
globalThis.clearTimeout = fn => timers.delete(fn);
function next() { const [fn] = timers; timers.delete(fn); return fn(); }
let x=0, moving=false, quality='progressive', refine, release;
const refresh = liveMeasurements({
  moving:()=>moving, stepQ:()=>'&version=v1', entries:()=>x ? [{x}] : [],
  panels:{
    profile:{query:()=>({model:'field',field_quality:quality}),pending(){},
      receive(result,draft,waiting,full) { shown.push(result.stage); refine=full; }},
    throughput:{query:()=>x ? {model:'rays'} : null,pending(){},receive(){}}
  },
  async getJSON(url, opts) {
    const body=opts && JSON.parse(opts.body);
    const stage=body ? body.profile.field_quality : new URL(url,'http://local').searchParams.get('field_quality');
    requests.push(stage);
    if (body) assert.equal(!!body.throughput,stage==='fast');
    if (stage==='full' && body) await new Promise(resolve=>release=resolve);
    const profile={stage,provisional:stage!=='full'};
    return body ? {profile,throughput:{}} : profile;
  }
});
refresh(); await next();
assert.deepEqual(shown,['fast']);
next(); await next();
assert.deepEqual(shown,['fast','full']);
moving=true; x=1; refresh(); await next();
moving=false; quality='fast'; refresh(); await next();
assert.equal(timers.size,0);
refine(); const old=next();
x=2; refresh(); release(); await old;
await next();
assert.deepEqual(requests,['fast','full','quick','fast','full','fast']);
assert.deepEqual(shown,['fast','full','quick','fast','fast']);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for the viewer's client-side tools")
def test_ray_preview_refines_without_delaying_new_motion_or_replacing_undo():
    module = Path(__file__).parents[2] / "optomech/view/static/bench/live.js"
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
preview.update(false);
assert.ok(timers.has(150) && timers.has(400));
preview.update(true); // drag starts at the same snapped position as the draft
assert.ok(!timers.has(150) && !timers.has(400));
x = 2; preview.update(true);
const quick = timers.get(16)();
requests[0][2](); await quick;
assert.ok(!timers.has(150) && !timers.has(400));
preview.update(false);
const old = timers.get(0)();
x = 3; preview.update(true);
const fresh = timers.get(16)();
requests[2][2](); await fresh;
requests[1][2](); await old;
preview.update(false);
const settled = timers.get(0)();
requests[3][2](); await settled;
x = 4; preview.update(true);
const late = timers.get(16)();
x = 0; preview.update(false);
requests[4][2](); await late;
assert.deepEqual(received,[[2,'quick'],[3,'quick'],[3,'full'],[undefined,'saved']]);
// Older fast frames may refresh rays, but must never rewind the dragged optic.
const poses = [];
const motion = liveRays({
  getJSON: (_,opts)=>new Promise(resolve=>requests.push(()=>resolve({
    installed_poses:{L:JSON.parse(opts.body).entries[0].x}
  }))),
  entries:()=>[{x}], stepQ:()=>'&version=1', pending(){},
  receive: drawing=>poses.push(drawing.installed_poses?.L)
});
x=5; motion.update(true);
const previous = timers.get(16)();
x=6; motion.update(true);
requests.at(-1)(); await previous;
const latest = timers.get(16)();
requests.at(-1)(); await latest;
assert.deepEqual(poses,[undefined,6]);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script, text=True, check=True)
