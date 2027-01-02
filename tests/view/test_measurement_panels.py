"""Measurement panel state independent of the renderer and network."""

import shutil
import subprocess

import pytest

from optomech.view import server as viewer

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")


def run_panels(check):
    static = viewer._PAGE.parent
    script = (static / "bench/analysis.js").read_text() + (static / "bench/profile.js").read_text().replace(
        "import { floatingProfile } from './floating.js';", "const floatingProfile = () => () => {};")
    script += """
import assert from 'node:assert/strict';
const nodes = {}, issues = {};
let visible = true;
const $ = id => nodes[id] ??= {
  options:[{},{}], value:'', children:[], classList:{contains:()=>visible},
  setAttribute(name,value) { this[name]=value; },
  replaceChildren(...items) {
    this.children=items;
    if (id==='profileDirection') this.options=items;
    this.value=items[0]?.value ?? '';
  },
  append(item) { if (!this.children.length) this.value=item.value; this.children.push(item); }
};
const scene = {elements:[{name:'probe',type:'monitor'}, {name:'screen',type:'detector'}],
  sources:[{name:'a',wave:true},{name:'b',wave:true}],report:{detectors:{}}};
const api = {$,h:(_,attrs)=>attrs,num:String,refresh(){},data:()=>scene,
  setIssues:(group,items)=>issues[group]=items};
const profile = profiles(api);
profile.load(scene);
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, check=True)


def test_plane_failures_reach_errors_and_clear_on_recovery():
    run_panels("""
const analysis = analysisPanel(api);
analysis.load(scene);
const row = {name:'probe',power:null,message:'Choose a crossing direction.'};
analysis.receive({rows:[row],reference_power:0});
assert.equal(issues.Analysis.length,2);
assert.ok(issues.Analysis.some(i=>i.error && i.target.element==='probe' && i.text.includes(row.message)));
analysis.receive({rows:[{name:'probe',power:1}],reference_power:1});
assert.deepEqual(issues.Analysis,[]);
profile.receive({power:1,message:'Field unresolved.',diagnostics:['Limited sample']});
assert.equal(issues.Profiler.length,2);
assert.ok(issues.Profiler.some(i=>i.error && i.target.element==='probe' && i.text.includes('Field unresolved.')));
profile.receive({power:0,ray_power:1,wave:{port_power:0},message:'Dark port.'});
assert.equal(issues.Profiler[0].error,false);
profile.receive({power:0});
assert.deepEqual(issues.Profiler,[]);
""")


def test_physical_model_selects_one_source_and_forward_crossings():
    run_panels("""
scene.sources = [{name:'a',type:'collimated',wave:false,wavelength_nm:633}];
profile.load(scene);
assert.equal(profile.query().model,'rays');
$('profileModel').value='physical';
$('profileModel').onchange();
profile.load(scene);
assert.deepEqual(profile.query(),{detector:'probe',source:'a',direction:'forward',
  model:'physical',field_quality:'progressive'});
assert.equal($('profileDirection').disabled,true);
assert.equal($('profileCrossings').hidden,true);
assert.equal($('fieldQualityControls').hidden,false);
""")


def test_profile_tracks_planes_without_switching_tabs_or_changing_a_pin():
    run_panels("""
scene.elements.push({name:'L1',type:'lens'});
assert.equal(profile.query().detector,'probe');
assert.equal($('profileCrossings').hidden,false);
profile.follow({kind:'element',name:'screen'});
assert.equal(profile.query().detector,'screen');
assert.equal($('profileCrossings').hidden,true);
for(const item of [null,{kind:'element',name:'L1'},{kind:'ray',id:0},{kind:'source',name:'a'}]) {
  profile.follow(item);
  assert.equal(profile.query().detector,'screen');
}
$('pinProfile').onclick();
assert.equal($('pinProfile')['aria-pressed'],'true');
profile.follow({kind:'element',name:'probe'});
assert.equal(profile.query().detector,'screen');
profile.load(scene);
assert.equal(profile.pinned(),true);
assert.equal(profile.query().detector,'screen');
$('pinProfile').onclick();
assert.equal(profile.query().detector,'probe');
visible=false;
profile.follow({kind:'element',name:'screen'});
assert.equal(profile.query(),null);
assert.equal(profile.snapshot().detector,'screen');
visible=true;
assert.equal(profile.query().detector,'screen');
profile.pin(true);
scene.elements.splice(1,1);
profile.load(scene);
assert.equal(profile.pinned(),false);
assert.equal(profile.query().detector,'probe');
""")


def test_profile_goal_uses_displayed_plane_and_explicit_target_changes_keep_physical_model():
    run_panels("""
let goal;
scene.editor=true;
scene.sources=[{name:'a',type:'collimated',wavelength_nm:633}];
const panel=profiles({...api,switchTab(){},useAsGoal:name=>goal=name});
panel.load(scene);
$('profileModel').value='physical';
$('profileModel').onchange();
$('profileTarget').value='screen';
$('profileTarget').onchange();
panel.pin(true);
panel.follow({kind:'element',name:'probe'});
assert.equal($('profileGoal').hidden,false);
$('profileGoal').onclick();
assert.equal(goal,'screen');
assert.equal(panel.query().model,'physical');
assert.match($('profileScope').textContent,/Physical optics/);
""")


def test_hidden_profile_retains_filters_but_discards_removed_monitor_data():
    run_panels("""
$('profileModel').value='field';
$('profileSource').value='b';
$('profileDirection').value='backward';
assert.equal(profile.query().field_quality,'progressive');
let saved;
globalThis.localStorage = {setItem:(_,v)=>saved=v};
$('fieldQuality').value='fast';
$('fieldQuality').onchange();
assert.equal(saved,'fast');
const before = profile.query();
visible=false;
profile.load(scene);
assert.equal(profile.query(),null);
visible=true;
assert.deepEqual(profile.query(),before);
profile.receive({power:1,position:[1,2,3],provisional:true,samples:91},true,false,()=>{});
assert.match($('profileQualityState').textContent,/Provisional.*91/);
assert.equal($('refineProfile').hidden,false);
$('profilePlots').hidden=false;
profile.pending();
assert.match($('profileQualityState').textContent,/Previous/);
assert.equal($('profilePlots').hidden,false);
assert.equal($('refineProfile').hidden,true);
assert.ok($('profileMetrics').children.length);
visible=false;
scene.elements.shift();
profile.load(scene);
visible=true;
assert.deepEqual(profile.query(),{detector:'screen',source:'',direction:'forward',model:'rays'});
assert.equal($('profilePlots').hidden,true);
assert.equal($('profileMetrics').children.length,0);
assert.equal($('profilePlane').textContent,'');
assert.deepEqual(issues.Profiler,[]);
""")


def test_coherent_default_and_cross_panel_power_settings():
    run_panels("""
scene.report.detectors.screen = {wave:{port_power:0}};
const analysis = analysisPanel({...api,syncProfile:settings=>linked.selectPower(settings)});
const linked = profiles({...api,powerSettings:analysis.settings,syncPower:analysis.selectPower});
analysis.load(scene);
linked.load(scene);
assert.deepEqual(analysis.settings(),{source:'a',model:'field'});
assert.equal(linked.query().model,'field');
$('profileSource').value='b';
$('profileSource').onchange({target:$('profileSource')});
assert.deepEqual(analysis.settings(),{source:'b',model:'field'});
$('powerModel').value='rays';
$('powerModel').onchange();
assert.equal(linked.query().model,'rays');
assert.equal(linked.query().source,'b');
analysis.load(scene);
assert.equal(analysis.settings().model,'rays');
analysis.receive({reference_power:1,rows:[]},false);
assert.equal(analysis.needsBaseline(),false);
$('powerSource').value='';
$('powerSource').onchange();
assert.equal(analysis.needsBaseline(),true);
assert.equal(linked.query().source,'');
""")
