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
    start = HTML.index(f"function {name}(")
    return HTML[start:HTML.index("\n}", start) + 2]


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
    palette = HTML[HTML.index("const PALETTE"):HTML.index("for (const id of ['vendorBodies'")]
    colours = HTML[HTML.index("const srcOn"):HTML.index("function rayVisible(")]
    _run(_function("wavelengthRGB") + "\n" + colours + palette + """
    const css = rgbHex;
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
    assert.equal(label().kids[2], 'HeNe · 532 nm');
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


def test_webgl_failure_explained_after_imports_resolve():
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
