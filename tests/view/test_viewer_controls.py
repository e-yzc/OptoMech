"""Regressions for selection, notes, live preview and optimizer controls."""

import shutil
import subprocess

import pytest
from viewer_js import HTML, _function, _run

from optomech import scene_from_dict, trace
from optomech.view import server as viewer


def test_selection_keeps_the_dock_until_properties_is_requested():
    _run(_function("select") + _function("inspectSelection") + _function("mountSelection") + """
    let selected, selectionNames, tab='analysis';
    const document = {querySelector:()=>null};
    let optimizerNames, followed;
    const profile = {follow:p=>followed=p}, buildTree = {selection(){}};
    const loadOptimizer = {selection:names=>optimizerNames=names};
    const switchTab = name => tab=name, groups={expand:names=>names};
    const $ = () => ({querySelector:()=>({})});
    const lastData = {elements:[{name:'L1',entry:{mount:{optic_mount:'LMR1/M'}}},
      {name:'M1',entry:{}},{name:'D',type:'monitor',entry:{}}],report:{mechanics:{cages:{C:{members:['M1']}}}}};
    let mountNames;
    const mountUI = {selection:names=>mountNames=names};
    const refreshHighlights=()=>{}, renderInspect=()=>{};
    const lens={kind:'element',name:'L1'};
    select(lens);
    assert.deepEqual(selectionNames,['L1']);
    assert.equal(followed.name,'L1');
    assert.deepEqual(optimizerNames,['L1']);
    assert.deepEqual(mountNames,['L1']);
    select(lens,['L1','M1','D']);
    assert.deepEqual(mountNames,['L1']);
    assert.equal(tab,'analysis');
    select(null);
    assert.deepEqual(optimizerNames,[]);
    assert.deepEqual(mountNames,[]);
    assert.equal(tab,'analysis');
    inspectSelection(lens);
    assert.equal(tab,'inspect');
    """)


def test_isolate_selection_tracks_labels_hardware_and_deselection():
    _run(_function("applyIsolation") + """
    const hiddenComponents=new Set(), toggle={checked:true}, $=()=>toggle, componentLabels={invalidate(){}};
    const byName=new Map([['A',[{}, {}, {}]],['B',[{},{}]]]);
    let selectionNames=['A'];
    applyIsolation();
    assert(byName.get('A').every(o=>o.visible));
    assert(byName.get('B').every(o=>!o.visible));
    selectionNames=['B'];
    applyIsolation();
    assert(byName.get('A').every(o=>!o.visible));
    selectionNames=[];
    applyIsolation();
    assert(byName.get('A').every(o=>o.visible));
    assert(toggle.disabled && !toggle.checked);
    """)
    assert "pickables.filter(obj => obj.visible)" in HTML
    assert "el.ring && drawRing && $('hardwareOn').checked" in HTML
    assert "!$('hardwareOn').checked ? [] : shapes" in HTML


def test_view_change_keeps_target_and_physical_scale():
    _run(_function("currentFrame") + _function("restoreFrame") + """
    class Vector {
      constructor(x){this.x=x}
      clone(){return new Vector(this.x)}
      sub(v){this.x-=v.x;return this}
      add(v){this.x+=v.x;return this}
      distanceTo(v){return Math.abs(this.x-v.x)}
      setLength(x){this.x=x}
      copy(v){this.x=v.x;return this}
    }
    const controls={target:new Vector(32),update(){}};
    const persp={position:new Vector(42),fov:35,near:1,far:50000,updateProjectionMatrix(){}};
    const ortho={position:new Vector(100),top:100,bottom:-100,zoom:1,updateProjectionMatrix(){}};
    let camera=persp,fittedSize={};
    function fit(){controls.target.x=0; camera.position.x=100}
    const original=currentFrame();
    camera=ortho;
    restoreFrame(original);
    assert.equal(controls.target.x,32);
    assert(Math.abs(currentFrame().half-original.half)<1e-10);
    const back=currentFrame();
    camera=persp;
    restoreFrame(back);
    assert.equal(controls.target.x,32);
    assert(Math.abs(persp.position.x-42)<1e-10);
    """)


def test_coordinate_undo_groups_typing_until_focus_changes():
    script = HTML[HTML.index("  let typing;"):HTML.index("  form.onkeydown", HTML.index("  let typing;"))]
    _run("""
    let value='0', drag=false, previews=0;
    const tools={}, form={addEventListener(k,f){this[k]=f}}, pendingHistory={undo:[]};
    const snapshotDrafts=()=>({value}), remember=b=>pendingHistory.undo.push(b);
    const update=()=>{}, previewPositions=()=>previews++;
    """ + script + """
    function type(target,v){form.oninput({target}); value=v}
    type('x','1'); type('x','12'); type('x','125');
    form.focusout();
    type('x','8'); type('y','9');
    assert.equal(previews,5);
    assert.deepEqual(pendingHistory.undo.map(h=>h.value),['0','125','8']);
    const slider = {dataset:{prop:'adjust_yaw_deg'}};
    tools.oninput({target:{dataset:{}}}); // Auto-target settings are not edits.
    for (const v of ['1','2','3']) { tools.oninput({target:slider}); value=v; }
    tools.onchange();
    tools.oninput({target:slider});
    assert.equal(previews,9);
    assert.deepEqual(pendingHistory.undo.map(h=>h.value),['0','125','8','9','3']);
    """)


def test_schematic_collision_warning_tracks_reported_pairs():
    _run(_function("showCollisions") + """
    let view='schematic';
    let issues;
    const setIssues = (group,items) => {assert.equal(group,'Collisions'); issues=items};
    const flagged=new Set(), componentLabels={invalidate(){}};
    const byName=new Map(['L1','L2','L3'].map(name=>[name,[{isCSS2DObject:true,
      element:{classList:{toggle:(_,on)=>on ? flagged.add(name) : flagged.delete(name)}}}]]));
    const collisions=[{a:{element:'L1'},b:{element:'L2'},message:'overlap'}];
    showCollisions(collisions);
    assert.deepEqual([...flagged],['L1','L2']);
    assert.equal(issues[0].error,true);
    showCollisions([]);
    assert.equal(flagged.size,0);
    assert.equal(issues.length,0);
    view='persp';
    showCollisions(collisions);
    assert.equal(issues.length,1); assert.equal(flagged.size,0);
    """)


def test_interactive_large_beam_defers_only_grid_measurement(monkeypatch):
    from optomech.analysis import report

    scene = scene_from_dict({
        "sources": [dict(name="laser", type="gaussian", waist_diameter=1, wavelength_nm=532,
                         position=[0, 0, 0], axis=[1, 0, 0], rays=1200)],
        "elements": [dict(name="screen", type="detector", diameter=25, position=[10, 0, 0], axis=[1, 0, 0])],
    })
    result = trace(scene)
    hits = result.detector_hits["screen"]
    calls = []

    def measure(*args):
        calls.append(True)
        return dict.fromkeys(["beam_diameter_mm", "waist_diameter_mm", "waist_shift_mm",
                             "rayleigh_range_mm", "m2"], [1, 1]) | {"axes_deg": 0}

    monkeypatch.setattr(report, "measured_beam", measure)
    screen = viewer.build_payload(scene, result)["report"]["detectors"]["screen"]
    assert screen["wave"]["deferred_moments"] and screen["power"] > 0
    assert not calls
    assert report.wave_report(hits)["m2"] == [1, 1]
    assert calls == [True]


def test_linked_surface_follows_pose_and_invalidates_on_replacement():
    script = (viewer._PAGE.parent / "bench/measures.js").read_text().replace("export ", "")
    _run(script + """
    const lens = {name:'lens',type:'lens',part:'first',entry:{axis:[1,0,0]},position:[4,0,1]};
    const data = {elements:[lens]}, drafts = new Map();
    const pose = (group,item) => item.position;
    const pick = {kind:'element',name:'lens',point:{toArray:()=>[6,0,1]}};
    const anchor = surfaceAnchor(pick,data,pose,drafts);
    lens.position = [10,0,2];
    drafts.set('["elements","lens"]',{axis:['0','1','0']});
    const next = positionOf(anchor,data,pose,drafts);
    assert(Math.hypot(next[0]-10,next[1]-2,next[2]-2)<1e-8);
    lens.part = 'replacement';
    assert.equal(positionOf(anchor,data,pose,drafts),undefined);
    const path=[0,0,0,1,2,3,633], info=[0,1,2];
    const ray={point:[0,0,0],ray:{segment:0,path,info}};
    const rays={segments:[path],seg_info:[info]};
    assert.deepEqual(positionOf(ray,data,pose,drafts,null,rays),ray.point);
    rays.segments[0] = [0,0,0,5,2,3,633];
    assert.equal(positionOf(ray,data,pose,drafts,null,rays),undefined);
    """)


def test_optimizer_checkboxes_preserve_scene_limits_and_selected_motions():
    script = (viewer._PAGE.parent / "bench/optimizer.js").read_text().replace("export ", "")
    _run(script + """
    const nodes = {}, checks = new Map();
    const mount={height_range_mm:[70,90],reachable:true,adjust_range_deg:3};
    assert.deepEqual(newVariable('L1','pitch_deg',mount),{of:'L1',vary:'pitch_deg',min:-3,max:3});
    assert.deepEqual(newVariable('L1','z',mount),{of:'L1',vary:'z',min:70,max:90});
    const h = (tag,attrs={},...kids) => {
      const el = {...attrs,style:{},addEventListener(){},focus(){},append(){},querySelectorAll(){return []},
        replaceChildren(...children){ this.options=children; this.value=children[0]?.value; }};
      if(attrs.type==='checkbox') checks.set(attrs['aria-label'],el);
      return el;
    };
    const $ = id => nodes[id] ??= h('div');
    let variables;
    const load = optimizerPanel({$,h,num:String,setIssues(){},highlight(){},locks:{isLocked:()=>false,blocked:()=>false},
      selectionNames:()=>['L1'],ready:()=>true,draftEntries:()=>[],
      getJSON:(_,req)=>{variables=JSON.parse(req.body).variables; return {entries:[],variables:[]}}});
    const config={variables:[{of:'L2',vary:'x',min:3,max:5}],targets:[{at:'D',measure:'rms_radius_mm'}]};
    const lens = name=>({name,entry:{position:[4,0,0],axis:[1,0,0]},adjustment_limits:{adjust_x_mm:[-1,1]}});
    load({editor:{},version:'a',optimization:config,elements:[lens('L1'),lens('L2'),{name:'D',type:'detector'}],sources:[]});
    for(const name of ['L1 Yaw','L1 Z']) {
      const check=checks.get(name); check.checked=true; check.onchange();
    }
    load.selection(['L2']);
    assert(checks.get('L1 Yaw').checked && checks.get('L2 X').checked);
    checks.clear();
    $('optMotion').value='mount';
    $('optMotion').onchange();
    assert.deepEqual([...checks.keys()],['L2 Transverse']);
    const slide = checks.get('L2 Transverse');
    slide.checked=true;
    slide.onchange();
    assert.equal($('optCount').textContent,'1 active · preview only');
    $('optMotion').value='layout';
    $('optMotion').onchange();
    $('optForm').onsubmit({preventDefault(){}});
    assert.deepEqual(variables,[...config.variables,{of:'L1',vary:'yaw_deg',range:5},{of:'L1',vary:'z',range:10}]);
    assert.equal(config.variables.length,1);
    """)


def test_notes_filter_status_and_selection_independently():
    _run(_function("matchesNote") + """
    const lens = {anchor:{element:'L1'}}, source = {resolved:true,anchor:{element:'S'}};
    const ray = {anchor:{ray:{id:1}}};
    assert(matchesNote(lens,'open',null));
    assert(!matchesNote(lens,'resolved',null));
    assert(matchesNote(source,'resolved',['L1','S']));
    assert(!matchesNote(source,'open',['S']));
    assert(!matchesNote(source,'all',['L1']));
    assert(!matchesNote(ray,'all',[]));
    assert(matchesNote(ray,'all',null));
    """)


def test_parts_report_does_not_treat_missing_prices_as_a_total():
    _run(_function("renderParts") + """
    const rows=[], box={replaceChildren(...items){rows.length=0; rows.push(...items)},append(){}};
    const $=()=>box, h=(_,args)=>({...args,append(){}});
    renderParts({items:[],priced_subtotal_usd:12,total_cost_usd:null},'Test');
    assert.equal(rows[1].text,'Priced subtotal $12.00 · Total unknown');
    renderParts({items:[],total_cost_usd:12},'Test');
    assert.equal(rows[1].text,'Total $12.00');
    """)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")
def test_profile_fit_and_independent_line_ranges():
    script = (viewer._PAGE.parent / "bench/profile.js").read_text()
    functions = script[script.index("const threshold"):script.index("function heatmap")]
    subprocess.run(["node", "--input-type=module", "-"], input=functions + """
import assert from 'node:assert/strict';
const grid = Array.from({length:31},()=>Array(31).fill(0));
grid[6][21] = 1;
grid[7][25] = .01;
grid[30][0] = .009;
const {x,y,size} = beamWindow(grid);
assert.ok(x<=21 && x+size>25 && y<=6 && y+size>7 && size<10);
assert.deepEqual(lineRange(grid[7]),{start:23,end:27,peak:.01});
assert.deepEqual(lineRange(grid[0]),{start:0,end:30,peak:0});
""", text=True, check=True)
