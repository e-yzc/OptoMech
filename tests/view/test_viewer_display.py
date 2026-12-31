"""Regressions for detector values, hardware caveats and live viewer controls."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from optomech import scene_from_dict, trace
from optomech.view import server as viewer

EXAMPLES = Path(__file__).parents[2] / "examples"
HTML = viewer._PAGE.read_text(encoding="utf-8")


def _run(js):
    if not shutil.which("node"):
        pytest.skip("Node.js needed for the viewer client")
    subprocess.run(["node", "-"], input="const assert = require('assert').strict;\n" + js, text=True, check=True)


def _function(name):
    source = viewer._PAGE.with_name("lighting.js").read_text(encoding="utf-8") if name == "wavelengthRGB" else HTML
    start = source.index(f"function {name}(")
    return source[start:source.index("\n}", start) + 2]


def _detector(raw):
    scene = scene_from_dict(raw)
    data = viewer.build_payload(scene, trace(scene), raw=raw)
    name = scene.optimize.targets[0].at
    el = next(e for e in data["elements"] if e["name"] == name)
    return data["report"]["detectors"][name], el.get("optimizer_coupling_model")


def test_viewer_reads_the_port_even_on_a_dark_fringe():
    raw = yaml.safe_load((EXAMPLES / "michelson.yaml").read_text())
    bright, _ = _detector(raw)
    mirror = next(el for el in raw["elements"] if el["name"] == "M1")
    mirror["position"][0] += raw["sources"][0]["wavelength_nm"] * 1e-6 / 4
    dark, _ = _detector(raw)
    assert bright["power"] == dark["power"] == pytest.approx(.437382, abs=1e-5)
    assert bright["wave"]["port_power"] == pytest.approx(2 * bright["power"], abs=1e-5)
    assert dark["wave"]["port_power"] < 1e-8
    _run(_function("detectorValues") + "\nconst detectors = " + json.dumps([bright, dark]) + """
    for (const d of detectors) {
      const rows = detectorValues(d, {});
      assert.deepEqual(rows[0], ['port power', d.wave.port_power]);
      assert.deepEqual(rows[1], ['geometric power', d.power]);
    }
    assert.deepEqual(detectorValues({wave: {port_power: 0}, power: 1}, {})[0], ['port power', 0]);
    """)


@pytest.mark.parametrize("model", ["paraxial", "field"])
def test_viewer_coupling_and_optimizer_models(model):
    raw = yaml.safe_load((EXAMPLES / "fiber_to_fiber.yaml").read_text())
    raw["coupling"] = {"model": model}
    detector, selected = _detector(raw)
    assert selected == model
    _run(_function("detectorValues") + "\nconst [d, model] = " + json.dumps([detector, selected]) + """
    const el = {optimizer_coupling_model: model};
    const values = Object.fromEntries(detectorValues(d, el));
    assert.equal(values['coupling model'], model);
    assert.equal(values['optimizer model'], model);
    assert.equal(values.coupling, (d.fiber || d.wave).coupling);
    assert.equal(values['coupled power'], (d.fiber || d.wave).coupled_power);
    // A fallback to the field in the report leaves the optimizer's model unchanged.
    if (model === 'paraxial') {
      d.fiber = {model: 'field', coupling: 0, paraxial_coupling: .1};
      const fallback = Object.fromEntries(detectorValues(d, el));
      assert.equal(fallback.coupling, 0);
      assert.equal(fallback['coupling model'], 'field');
      assert.equal(fallback['optimizer model'], 'paraxial');
    }
    """)


def test_empty_diagnostics_do_not_claim_ready_to_build():
    assert "No issues found" not in HTML
    _run(_function("hardwareReview") + """
    const checks = hardwareReview({diagnostics: [],
      mechanics: {unmounted: ['lens'], assemblies: {cam: {placeholder_holder: {}}}},
      parts_list: {not_in_catalog: ['custom cage'], not_orderable: ['generated part']}});
    for (const item of ['lens', 'cam', 'custom cage', 'generated part'])
      assert.ok(checks.some(message => message.includes(item)));
    """)


def test_update_wavelength_with_open_picker_preserves_visibility_and_user_colour():
    # Exercise the actual controls across an edit without a WebGL dependency.
    palette = HTML[HTML.index("const PALETTE"):HTML.index("$('ghostRays').onchange")]
    colours = HTML[HTML.index("const srcOn"):HTML.index("function rayVisible(")]
    _run(_function("wavelengthRGB") + "\n" + colours + palette + """
    const css = rgbHex, view = 'iso';
    const boxes = new Map(), listeners = new Map();
    const h = (tag, attrs, ...kids) => ({
      ...attrs, tag, kids, dataset: {}, events: {},
      append(...children) { this.kids.push(...children); },
      prepend(...children) { this.kids.unshift(...children); },
      replaceChildren() { this.kids = []; },
      addEventListener(key, callback) { this.events[key] = callback; },
      getBoundingClientRect() { return {left: 0, bottom: 2, height: 10, width: 10}; },
      remove() { this.removed = true; }
    });
    function $(id) {
      if (!boxes.has(id)) boxes.set(id, h('div'));
      return boxes.get(id);
    }
    const innerWidth = 500, innerHeight = 300, document = {
      body: h('body'),
      addEventListener: (key, cb) => listeners.set(key, cb),
      removeEventListener(key, cb) { assert.equal(listeners.get(key), cb); listeners.delete(key); }
    };
    const bench = nm => ({sources: [{name:'HeNe', wavelength_nm:nm}], rays:{}});
    const label = () => $('srcToggles').kids[1];
    const picker = () => document.body.kids.at(-1);
    const chip = () => picker().kids[2].kids[0];
    srcOn.set('HeNe', false);
    rayToggles(bench(633));
    label().kids[1].events.click({preventDefault() {}, stopPropagation() {}});
    const old = picker();
    rayToggles(bench(532));
    assert.ok(old.removed);
    assert.equal(label().kids[2], 'HeNe 532 nm');
    assert.equal(label().kids[0].checked, false);
    assert.ok(label().kids[1].style.includes(css(wavelengthRGB(532))));
    assert.ok(chip().title.includes('532 nm'));
    assert.ok(chip().style.includes(css(wavelengthRGB(532))));
    srcColor.set('HeNe', [1, 1, 1]);
    rayToggles(bench(450));
    assert.ok(label().kids[1].style.includes('#ffffff'));
    assert.ok(chip().title.includes('450 nm'));
    assert.ok(chip().style.includes(css(wavelengthRGB(450))));
    rayToggles({sources: [], rays:{}});
    assert.equal(activeColour, null);
    assert.equal(listeners.size, 0);
    """)


def test_viewer_startup_errors_explain_recovery():
    fallback = HTML[HTML.index("addEventListener('DOMContentLoaded'"):HTML.index('</script>', HTML.index("addEventListener('DOMContentLoaded'"))]
    startup = HTML[HTML.index('const stage = document.getElementById'):HTML.index('renderer.setPixelRatio')]
    _run("""
    let ready, shown;
    const addEventListener = (_, cb) => { ready = cb; };
    const window = {}, document = {
      getElementById() {}, createElement() { return {style:{}, setAttribute() {}}; },
      body: {append(node) { shown = node; }}
    };
    const THREE = { WebGLRenderer: class { constructor() { throw Error('no context'); } } };
    """ + fallback + "\nassert.throws(() => {\n" + startup + """
    }, /no context/);
    ready();
    assert.match(shown.textContent, /WebGL 2/);
    assert.match(shown.textContent, /hardware acceleration/);
    window.location = {protocol:'file:'};
    delete window.optomechViewerError;
    ready();
    assert.match(shown.textContent, /uv run optomech gui --no-browser/);
    """)


def test_spectrometer_filters_the_escaped_order_and_keeps_its_common_prefix():
    raw = yaml.safe_load((EXAMPLES / "spectrometer.yaml").read_text())
    scene = scene_from_dict(raw)
    result = trace(scene)
    data = viewer.build_payload(scene, result, raw=raw)
    assert len(data["rays"]) == 300 and data["report"]["rays_launched"] == 600
    assert {r[1] for r in data["rays"].values()} == {"mixed"}
    first = viewer.ray_path(scene, result, 0)
    assert first["status"] == "mixed" and first["fates"] == ["arriving", "escaped"]
    assert {s["status"]: s["power"] * 300 for s in first["segments"] if s["status"] in ("escaped", "detected")} \
        == pytest.approx({"escaped": .2, "detected": .7})
    assert len(data["schematic_fates"]) == len(data["schematic_rays"])
    assert ["escaped"] in data["schematic_fates"] and ["arriving"] in data["schematic_fates"]
    assert len(data["seg_fates"]) == len(data["seg_info"])
    sample = {k: data[k] for k in ("seg_fates", "seg_info", "rays", "sources")}
    _run("\n".join(_function(f) for f in ("pathVisible", "rayVisible", "rayVisibleSource"))
         + "\nconst data = " + json.dumps(sample) + """
    const srcOn = new Map(), view = 'top', $ = () => ({checked:true});
    let selected = 'escaped';
    const document = {querySelector: q => ({checked:q === '[data-status="' + selected + '"]'})};
    const visible = () => data.seg_info.filter((row, i) => row[0] === 0 && rayVisible(data, i)).map(row => row[1]);
    assert.deepEqual(visible(), [0, 1, -1]);
    selected = 'arriving';
    assert.deepEqual(visible(), [0, 1, 2, 3]);
    """)


def test_mixed_stopped_branch_survives_polarization_deduplication():
    from physics_bench import CHIEF_ONLY, det

    plate = dict(name="BS", type="beamsplitter", position=[10, 0, 0], yaw_deg=135, diameter=5)
    back = det(10, 20, axis=(0, -1, 0), name="wrong_side")
    scene = scene_from_dict(dict(sources=[dict(CHIEF_ONLY, polarization="unpolarized")],
                                 elements=[plate, det(20), back]))
    data = viewer.build_payload(scene, trace(scene))
    assert data["rays"][0][1] == "mixed"
    assert sorted(data["seg_fates"]) == [["arriving"], ["arriving", "stopped"], ["stopped"]]


def test_camera_and_tilted_plate_fallback_openings():
    from physics_bench import EXAMPLE, mirror, mounted_scene

    scene = scene_from_dict(yaml.safe_load(EXAMPLE.read_text()))
    data = viewer.build_payload(scene, trace(scene))
    camera = next(s for s in data["shapes"] if s["owner"] == "cam_reflected" and s["role"] == "camera")
    assert camera["center"][0] + camera["bore_end"] == pytest.approx(camera["anchor"][0] + .05)
    assert camera["bore_z"] == pytest.approx(0)
    scene = mounted_scene([mirror(.5)])
    plates = [s for s in viewer.build_payload(scene, trace(scene))["shapes"] if s["role"] == "mount"]
    assert {s["piece"] for s in plates} == {"front", "back"}
    assert all(s["bore_end"] is None and s["bore_z"] == pytest.approx(.225) for s in plates)
    _run(_function("housing") + "\nconst shapes = " + json.dumps([camera, *plates]) + """
    class Shape { holes = []; }
    class Path { absarc(x,y,r) { return {x,y,r}; } }
    class ExtrudeGeometry {
      constructor(face, options) { this.hole = face.holes[0]; this.depth = options.depth; }
      rotateY(turn) { assert.equal(turn, Math.PI / 2); return this; }
      translate(x) { this.start = x; return this; }
    }
    class Group { children = []; add(mesh) { this.children.push(mesh); } }
    class Mesh { position = {}; constructor(geometry) { this.geometry = geometry; } }
    const THREE = { Group, Shape, Path, Mesh, ExtrudeGeometry, Vector2: class {},
      BoxGeometry: class { constructor(depth) { this.depth = depth; } } };
    for (const s of shapes) {
      const [front, rear] = housing(s, {}).children, bore = front.geometry;
      assert.equal(bore.hole.r, s.bore_radius);
      assert.equal(bore.hole.x, -s.bore_z);
      assert.equal(bore.start, -s.size[0] / 2);
      const near = bore.start + bore.depth;
      if (s.role === 'camera') {
        assert.ok(Math.abs(near - s.bore_end) < 1e-10);
        assert.ok(Math.abs(rear.position.x - rear.geometry.depth / 2 - near) < 1e-10);
      } else {
        assert.equal(rear, undefined);
        assert.equal(near, s.size[0] / 2);
      }
    }
    """)


def test_diagnostic_targets_link_the_post_rather_than_the_missed_mirror():
    raw = yaml.safe_load((EXAMPLES / "clipped_beam.yaml").read_text())
    scene = scene_from_dict(raw)
    data = viewer.build_payload(scene, trace(scene), raw=raw)
    targets = data["diagnostic_targets"]
    post = next(i for i, row in targets.items() if row.get("role") == "post")
    assert "TR75/M" in data["report"]["diagnostics"][post]
    assert targets[post]["element"] == "high_mirror"
    assert targets[post]["chief"]
    assert "28.7%" in targets[post]["summary"]
    sample = {"report": data["report"], "diagnostic_targets": targets}
    _run(_function("reviewCounts") + _function("hardwareReview") + "\nconst data = " + json.dumps(sample) + """
    const counts = reviewCounts(data);
    assert.equal(counts.optical, 4);
    assert.equal(counts.hardware, data.report.diagnostics.length-4+2);
    data.report.diagnostics.push("collision");
    data.diagnostic_targets[data.report.diagnostics.length-1] = {hardware:true};
    assert.deepEqual(reviewCounts(data), {optical:4, hardware:counts.hardware+1});
    """)


def test_detector_changes_use_saved_radii_and_same_power_basis():
    source = viewer._PAGE.with_name("analysis.js").read_text(encoding="utf-8")
    _run(_function("num") + "\n" + source.replace("export function", "function") + """
    const saved = {power:.8, rms_radius_mm:.004, centroid_mm:[0,1]};
    const draft = {power:.9, rms_radius_mm:.031, centroid_mm:[.1,1]};
    const changes = detectorMetrics(draft,1,saved,1,num);
    assert.equal(changes.rms,'RMS 31 µm (+27 µm)');
    assert.equal(changes.throughput,'90% (+10 pp)');
    assert.equal(changes.signal,'Geometric power 0.9 (+0.1)');
    assert.equal(changes.centroid,'Centroid (100 µm (+100 µm), 1 mm)');
    const dark = detectorMetrics({...draft,wave:{port_power:0}},1,saved,1,num);
    assert.equal(dark.signal,'Port power 0');
    assert.equal(dark.throughput,'0%');
    assert.equal(dark.dark,'Dark port');
    assert.equal(dark.rms,'');
    assert.equal(detectorMetrics({power:0},1,null,1,num).dark,'No signal');
    """)


def test_schematic_keeps_the_clipped_chief_and_both_edges_without_a_ray_fan():
    raw = yaml.safe_load((EXAMPLES / "clipped_beam.yaml").read_text())
    scene = scene_from_dict(raw)
    data = viewer.build_payload(scene, trace(scene), raw=raw)
    (index, blocker), = data["schematic_blocks"].items()
    assert blocker == {"element": "high_mirror", "role": "post", "part": "TR75/M"}
    row = data["schematic_rays"][index]
    assert row[8] == 0 and row[5] == 75 and data["schematic_fates"][index] == ["stopped"]
    assert any(seg[:6] == row[:6] and surf == -2 for seg, (_, surf, _) in
               zip(data["segments"], data["seg_info"], strict=True))
    sample = {k: data[k] for k in ("schematic_rays", "schematic_fates", "schematic_blocks", "sources")}
    module = (viewer._PAGE.parent / "schematic.js").read_text(encoding="utf-8")
    _run(module.replace("export function", "function") + "\nconst data = " + json.dumps(sample) + """
    const draw = (chief,edges) => schematicPaths(data,chief,edges,new Map(),()=>true);
    const {rows,blocks} = draw(true,true);
    assert.deepEqual(rows,data.schematic_rays);
    assert.equal(blocks.length,1);
    const [x] = blocks[0].point;
    assert.deepEqual(rows.filter(r => r[3] === x).map(r => r[8]),[0]);
    const arrivals = rows.filter(r => r[3] === 350);
    assert.deepEqual(arrivals.map(r => r[8]),[1,1]);
    assert.ok(arrivals[0][4] * arrivals[1][4] < 0);
    const arriving = schematicPaths(data,true,true,new Map(),f => f.includes('arriving'));
    assert.deepEqual(arriving.rows,draw(false,true).rows);
    assert.deepEqual(arriving.blocks,[]);
    assert.deepEqual(draw(true,false).rows,rows.filter(r => r[8] === 0));
    assert.deepEqual(draw(false,true).rows,rows.filter(r => r[8] === 1));
    assert.deepEqual(draw(false,true).blocks,[]);
    """)


def test_schematic_one_edge_can_stop_while_the_other_arrives():
    from optomech.view.payload import schematic_rays

    scene = scene_from_dict({
        "sources": [dict(name="beam", type="collimated", position=[0, 0, 0], axis=[1, 0, 0],
                         diameter=10, wavelength_nm=532, rays=100)],
        "elements": [dict(name="screen", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=20)],
        "obstacles": [dict(name="flag", center=[50, 3, 0], size=[2, 8, 20])],
    })
    fates: list[list[str]] = []
    rows = schematic_rays(scene, trace(scene), fates=fates)
    assert [r[8] for r in rows] == [0, 1, 1]
    assert [r[3] for r in rows] == [49, 49, 100]
    assert fates == [["stopped"], ["stopped"], ["arriving"]]


@pytest.mark.parametrize("sign", [1, -1])
def test_schematic_obstacle_stops_only_one_margin_before_the_first_optic(sign):
    from optomech.view.payload import schematic_rays

    scene = scene_from_dict({
        "sources": [dict(name="beam", type="collimated", position=[0, 0, 0], axis=[1, 0, 0],
                         diameter=10, wavelength_nm=532, rays=600)],
        "elements": [dict(name="probe", type="monitor", position=[75, 0, 0], axis=[1, 0, 0], diameter=20),
                     dict(name="screen", type="detector", position=[100, 0, 0], axis=[1, 0, 0], diameter=20)],
        "obstacles": [dict(name="flag", center=[50, sign * 4, 0], size=[2, 4, 20])],
    })
    fates: list[list[str]] = []
    blocks: dict[int, dict] = {}
    rows = schematic_rays(scene, trace(scene), fates=fates, blocks=blocks)
    assert len(rows) == len(fates) == 5
    (index, blocker), = blocks.items()
    assert blocker["element"] == "flag"
    assert rows[index][8] == 1 and rows[index][3] == 49 and rows[index][4] * sign > 0
    assert fates[index] == ["stopped"]
    assert all(fate == ["arriving"] for i, fate in enumerate(fates) if i != index)
    assert [row[8] for row in rows if row[3] == 100] == [0, 1]


def test_schematic_beam_tint_crosses_at_the_projected_waist():
    module = (viewer._PAGE.parent / "schematic.js").read_text(encoding="utf-8")
    _run(module.replace("export function", "function") + """
    const rows = [[0,0,0,80,0,0,530,0,0], [0,5,0,80,-5,0,530,0,1], [0,-5,0,80,5,0,530,0,1]];
    const draw = () => diagramTriangles(rows,([x,y,z]) => [x/2,y,z], () => [0,1,0]);
    const {beams,arrows} = draw();
    assert.deepEqual(beams.positions.slice(6,9),[20,0,0]);
    assert.deepEqual(beams.positions.slice(15),[20,0,0]);
    assert.equal(arrows.positions.length,9);
    assert.ok(arrows.positions[0]>arrows.positions[3]);
    const split = splitWaists(rows,new Set());
    assert.equal(split.length,5);
    assert.deepEqual(split[1].slice(3,6),[40,0,0]);
    assert.deepEqual(split[4].slice(0,3),[40,0,0]);
    const compressed = diagramTriangles(split,([x,y,z])=>[Math.sqrt(x),y,z],()=>[0,1,0]);
    assert.ok(compressed.beams.positions.includes(Math.sqrt(40)));
    rows[1][4]=5;
    rows[2][4]=-5;
    const parallel = draw().beams.positions;
    assert.equal(parallel.length,18);
    assert.ok(parallel.every(Number.isFinite));
    rows[1][3] = 40;
    const data = {schematic_rays:rows,schematic_fates:[[],[],[]],sources:[{name:'beam'}],
      schematic_blocks:{1:{element:'flag'}}};
    const clipped = schematicPaths(data,true,true,new Map(),()=>true);
    assert.equal(clipped.blocks[0].edge,true);
    assert.equal(clipped.blocks[0].point[0],40);
    const shaded = diagramTriangles(clipped.rows,p=>p,()=>[0,1,0],clipped.stoppedEdges);
    assert.equal(shaded.beams.positions.length,0);
    assert.equal(shaded.arrows.positions.length,9);
    """)


def test_schematic_lens_profile():
    module = (viewer._PAGE.parent / "schematic.js").read_text(encoding="utf-8")
    _run(module.replace("export function", "function") + """
    const lens = (...radii) => lensProfile(radii.map(radius_mm => ({radius_mm})));
    const doublet = lens(62.75,-45.71,-128.23);
    assert.ok(doublet.front > doublet.back && doublet.back > 0);
    assert.deepEqual(doublet.seams,[-1]);
    assert.equal(doublet.cylinder,false);
    assert.equal(lens(50,'inf').back,0);
    assert.equal(lens(null,-50).front,0);
    assert.ok(lensProfile([{radius_mm:50,cylinder:true},{radius_mm:null}]).cylinder);
    """)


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
    script = viewer._PAGE.with_name("measures.js").read_text().replace("export ", "")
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
    script = viewer._PAGE.with_name("optimizer.js").read_text().replace("export ", "")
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
