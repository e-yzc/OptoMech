"""Measure labels share projected space with each other and ordinary component labels."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_coincident_dimension_labels_separate_and_release_their_space(tmp_path):
    if not shutil.which("node"):
        pytest.skip("Needs node")
    static = Path(__file__).parents[2] / "optomech/view/static"
    shutil.copyfile(static / "three/three.module.min.js", tmp_path / "three.mjs")
    script = (static / "bench/labels.js").read_text().replace("from 'three'", "from './three.mjs'")
    subprocess.run(["node", "--input-type=module", "-"], text=True, check=True, cwd=tmp_path, input=script + """
import assert from 'node:assert/strict';
const lines = new Set();
const document = {createElementNS:()=>({
  style:{},dataset:{},setAttribute(){},append(child){this.firstChild=child;},
  remove(){lines.delete(this);}
})};
const layer = {prepend(node){node.append=child=>lines.add(child);}};
const stage = {clientWidth:400, clientHeight:220, querySelector:key=>key==='#labels' ? layer : null};
const labels = movableLabels(stage,()=>new THREE.Box3(new THREE.Vector3(-.05,-.45,0),new THREE.Vector3(.05,.45,0)));
const view = {projectionMatrix:new THREE.Matrix4(),matrixWorldInverse:new THREE.Matrix4()};
const label = () => ({position:new THREE.Vector3(),userData:{},element:{dataset:{},style:{},offsetWidth:70,offsetHeight:20}});
const [component,angle,height] = [label(),label(),label()];
const location = {pathname:'/'};
labels.attach(component,'L1','test.yaml','schematic');
labels.setDimensions([angle,height]);
const coords = l => l.element.style.translate.split(' ').map(parseFloat);
for (const x of [0,.95,-.95]) {
  view.projectionMatrix.makeTranslation(x,0,0);
  labels.layout(view);
  for (const [a,b] of [[angle,height],[angle,component],[height,component]]) {
    const [ax,ay] = coords(a), [bx,by] = coords(b);
    assert.ok(Math.abs(ax-bx)>=74 || Math.abs(ay-by)>=24);
    assert.ok(Math.abs(200*x+ax)+35<=200 && Math.abs(ay)+10<=110);
    assert.deepEqual(a.position.toArray(),[0,0,0]);
  }
}
assert.equal(lines.size,2);
labels.setDimensions([]);
labels.layout(view);
assert.equal(lines.size,0);
""")
