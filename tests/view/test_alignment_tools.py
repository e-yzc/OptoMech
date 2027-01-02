"""Alignment math, mount limits and implicit settings."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from optomech.scene import SceneError
from optomech.view.bench.editing import editable_defaults, numeric_draft, patch_scene


@pytest.mark.parametrize("group,kind,changes", [
    ("sources", "gaussian", {"power": 0.25, "waist_position": -3, "rays": 512}),
    ("sources", "collimated", {"power": 0.2}),
    ("elements", "prism", {"roll_deg": 45}),
    ("elements", "grating", {"groove_deg": 30}),
    ("elements", "aom", {"sound_deg": 45, "order": -1}),
])
def test_insert_defaults(group, kind, changes):
    text = f"{group}:\n  - {{name: a, type: {kind}, yaw_deg: 90}} # preserve me\n"
    data = yaml.safe_load(text)
    request = {"group": group, "name": "a", "changes": changes}
    preview = numeric_draft(data, [request], resolve_mounts=False)
    saved = patch_scene(text, request)
    assert preview == yaml.safe_load(saved)
    assert "# preserve me" in saved
    assert set(changes) <= editable_defaults(group, data[group][0]).keys()
    assert not (changes.keys() & editable_defaults(group, preview[group][0]).keys())


def test_catalog_specs_are_not_defaults():
    text = "elements: [{name: L, part: AC254-100-A, axis: [1,0,0]}]"
    assert not editable_defaults("elements", yaml.safe_load(text)["elements"][0])
    with pytest.raises(SceneError):
        patch_scene(text, {"group": "elements", "name": "L", "changes": {"diameter": 50}})


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for client-side alignment")
def test_incident_rays_and_mount():
    static = Path(__file__).parents[2] / "optomech/view/static"
    script = (static / "bench/alignment.js").read_text() + """
import assert from 'node:assert/strict';
const data = {
  sources:[{name:'laser',first_ray:0}],rays:[[0],[0]],surface_elements:['cube','cube','other'],
  seg_info:[[0,0,0],[1,0,0],[0,1,1],[0,2,2],[0,-1,3]],
  segments:[[0,0,0,3,0,0,633],[0,1,0,3,1,0,633],[3,0,0,4,0,0,633],
            [4,0,0,8,0,0,633],[8,0,0,10,0,0,633]]
};
const rays = incoming(data,'cube');
// The two directly incident rays come first, then unrelated chief segments.
// Neither of the internal or departing cube segments is an input.
assert.deepEqual(rays.map(r=>[r.id,r.bounce]),[[0,0],[1,0],[0,3]]);
assert.deepEqual(rays[0].segment,data.segments[0]);
assert.deepEqual(mountAxes({}),[]);
const limits = {adjust_yaw_deg:[-4,4],adjust_pitch_deg:[-5,3],adjust_height_mm:[-4.2,10]};
assert.deepEqual(mountAxes(limits).map(a=>a.key),Object.keys(limits));
assert.deepEqual(mountAxes(limits).map(a=>a.unit),['°','°','mm']);
"""
    subprocess.run(["node", "--input-type=module", "-e", script], check=True)
