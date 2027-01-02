"""Draft reuse, measurement dependencies, and browser transport."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from optomech.scene import SceneError
from optomech.view import server
from optomech.view.bench import payload, profiles
from optomech.view.documents import _SceneDoc

ROOT = Path(__file__).parents[2]
LIVE = ROOT / "optomech/view/static/bench/live.js"


def move(x=51):
    return {"op": "save", "entries": [{"group": "elements", "name": "L1", "changes": {"position": [x, 0, 75]}}]}


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "bench.yaml"
    path.write_text("fresnel: {ghost_order: 2}\n" + (ROOT / "examples/beam_expander.yaml").read_text())
    return _SceneDoc(path, None, "cpu")


@pytest.mark.parametrize("ghosts,x,reused", [(True, 51, True), (False, 51, False), (True, 52, False)])
def test_save_only_reuses_matching_complete_drawing(doc, ghosts, x, reused):
    version = doc.current()["version"]
    preview = doc.preview(move(), version, draw_rays=True, include_ghosts=ghosts)
    doc.edit(move(x), version)
    saved = doc.traced_at()
    assert (saved.res is preview.res) == reused
    assert saved.scene.elements[0].position[0] == x
    fresh = _SceneDoc(doc.path, None, "cpu").traced_at()
    assert saved.payload == fresh.payload
    np.testing.assert_array_equal(saved.res.ghost_segments["end"], fresh.res.ghost_segments["end"])


def test_panel_reuse_is_scoped_to_the_trace_and_measurement(doc, monkeypatch):
    version = doc.current()["version"]
    preview = doc.preview(move(), version, draw_rays=True)
    detector = next(iter(preview.res.detector_hits))
    query = {"model": "rays", "detector": detector}
    image = server._measurement(preview, "profile", query)
    launch = server._measurement(preview, "throughput", {})
    with monkeypatch.context() as m:
        m.setattr(profiles, "profile", lambda *a, **kw: pytest.fail("repeated profile"))
        m.setattr("optomech.view.bench.throughput.throughput", lambda *a, **kw: pytest.fail("repeated power"))
        assert server._measurement(preview, "profile", query) is image
        plane = server._measurement(preview, "throughput", {"reference": detector})
        assert launch["reference"] is None
        assert next(r for r in plane["rows"] if r["name"] == detector)["throughput"] == 1
        with pytest.raises(SceneError, match="not a detector"):
            server._measurement(preview, "throughput", {"reference": "missing"})
    assert server._measurement(preview, "profile", query, moving=True) is not image
    other = doc.preview(move(52), version, draw_rays=True)
    assert not other.measurements


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for viewer decoding")
def test_browser_decodes_exact_drawing_and_reuses_layers(doc):
    saved = doc.traced_at()
    original = payload.ray_payload(saved.scene, saved.res)
    packed = payload.ray_payload(saved.scene, saved.res, packed=True)
    data, mime = server.drawing_bytes(packed)
    assert mime == server.RAY_FORMAT and original["ghost_segments"]
    script = LIVE.read_text() + """
import assert from 'node:assert/strict';
import fs from 'node:fs';
const bytes = fs.readFileSync(0);
const data = await readReply({headers:{get:()=> 'application/vnd.optomech.rays-v1'},
  arrayBuffer:()=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)});
const timers = new Map(), requests = [];
globalThis.setTimeout = (fn,ms)=> { timers.set(ms,fn); return ms; };
globalThis.clearTimeout = ms=>timers.delete(ms);
let ghosts = false;
const rays = liveRays({entries:()=>[1],stepQ:()=>'&version=v',receive(){},pending(){},
  layers:()=>({ghosts,schematic:!ghosts}),getJSON:async (_,opts)=>requests.push(JSON.parse(opts.body))});
rays.update(false);
assert.ok(rays.waiting());
await timers.get(400)();
assert.ok(!rays.waiting());
ghosts = true; rays.update(false);
await Promise.resolve();
ghosts = false; rays.update(false);
ghosts = true; rays.update(false);
assert.deepEqual(requests.map(r=>[r.ray_quality,r.ghosts]),[['full',false],['full',true]]);
assert.ok(!rays.waiting());
console.log(JSON.stringify(data));
"""
    out = subprocess.run(["node", "--input-type=module", "-e", script], input=data, capture_output=True, check=True)
    assert json.loads(out.stdout) == payload.clean_drawing(original)


def test_coordinate_rounding_and_nonfinite_fallback():
    values = np.array([[1.23445, -1.23455, 0.00005, 1.23456, -2.4, 1e12, 0.]])
    assert payload._display_rows(values, True).tolist() == payload._display_rows(values, False)
    values[0, 0] = np.inf
    encoded, mime = server.drawing_bytes({"segments": payload._display_rows(values, True),
                                         "ghost_segments": np.empty((0, 7))})
    assert mime == "application/json" and json.loads(encoded)["segments"][0][0] == "inf"
