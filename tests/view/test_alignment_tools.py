"""Alignment math, mount limits and implicit settings."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from optomech.scene import SceneError
from optomech.view.editing import editable_defaults, numeric_draft, patch_scene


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
def test_mirror_target_and_mount():
    static = Path(__file__).parents[2] / "optomech/view/static"
    script = (static / "arrange.js").read_text().replace("import * as THREE from 'three';", "")
    script += (static / "alignment.js").read_text().split("\n", 1)[1] + """
import assert from 'node:assert/strict';
// The plane y=x turns horizontal rays upward, even off centre.
for (const y of [0,1,-1]) {
  const n = mirrorNormal([-5,y,0],[0,y,0],[0,0,0],[y,5,0],2);
  assert.ok(norm(minus(n,[-Math.SQRT1_2,Math.SQRT1_2,0])) < 1e-12);
}
assert.throws(()=>mirrorNormal([-5,1,0],[0,1,0],[0,0,0],[1,5,0],1),/aperture/);
assert.throws(()=>mirrorNormal([-5,0,0],[0,0,0],[0,0,0],[1,0,0],1),/reachable/);
assert.deepEqual(mountAxes({}),[]);
const stack = {adjust_range_deg:4,parts:{optic_mount:{mechanical:{
  xy_travel:{vertical_mm:.5,transverse_mm:.5}}}}};
assert.deepEqual(mountAxes(stack).map(a=>a.key),['yaw','pitch','across','up']);
const item = {entry:{yaw_deg:90},axis:[0,1,0],position:[1,2,3],stack};
assert.deepEqual(mountChange(item,{up:.2,across:.5}).position,[.5,2,3.2]);
assert.throws(()=>mountChange(item,{pitch:5}),/travel/);
assert.deepEqual(mountChange(item,{pitch:2,yaw:1}),{yaw_deg:91,pitch_deg:2});
"""
    subprocess.run(["node", "--input-type=module", "-e", script], check=True)
