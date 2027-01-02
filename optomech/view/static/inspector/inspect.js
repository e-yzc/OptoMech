// Optical inspector for the standalone native engine and the offline worker.
import * as T from 'three';
import {OrbitControls} from './OrbitControls.js';
import {lightScene,wavelengthRGB} from './lighting.js';

const $ = id => document.getElementById(id);
const stage = $('stage'), view = new T.WebGLRenderer({antialias:true});
stage.append(view.domElement);
const scene = new T.Scene(), camera = new T.PerspectiveCamera(38,1,.01,100000);
camera.up.set(0,0,1);
const controls = new OrbitControls(camera,view.domElement);
lightScene(scene,T);
const draw = () => view.render(scene,camera);
controls.addEventListener('change',draw);
window.addEventListener('optomech-theme', () => {
  scene.background.set(getComputedStyle(document.documentElement).getPropertyValue('--canvas').trim());
  draw();
});
new ResizeObserver(() => {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  camera.aspect = w/h;
  camera.updateProjectionMatrix();
  view.setPixelRatio(Math.min(2,devicePixelRatio));
  view.setSize(w,h,false);
  draw();
}).observe(stage);

const optics = new T.Group(), hardware = new T.Group(), rays = new T.Group(), ghosts = new T.Group();
scene.add(optics,hardware,rays,ghosts);
for (const [name,group] of Object.entries({hardware,rays,ghosts})) {
  $(name).onchange = () => { group.visible = $(name).checked; draw(); };
}
function fit(top=false) {
  const box = new T.Box3().setFromObject(optics);
  if (box.isEmpty()) return;
  const radius = Math.max(.01,box.getSize(new T.Vector3()).length()/2);
  box.getCenter(controls.target);
  const dir = top ? new T.Vector3(0,-.00001,1) : new T.Vector3(.42,-1,.65);
  const distance = 3.5*radius/Math.min(camera.aspect,1);
  camera.position.copy(controls.target).addScaledVector(dir.normalize(),distance);
  camera.near = radius/5000;
  camera.far = distance*100;
  camera.updateProjectionMatrix();
  controls.update();
}
$('fit').onclick = () => fit();
$('top').onclick = () => fit(true);
function clear(group) {
  for (const item of group.children) {
    item.geometry.dispose();
    item.material.dispose();
  }
  group.clear();
}

// Retain meshes and camera pose when only the sampled rays have changed.
let previousShape, initial = true;
function geometry(data) {
  const key = JSON.stringify([data.elements,data.bodies]);
  if (key === previousShape) return;
  previousShape = key;
  clear(optics);
  clear(hardware);
  for (const el of data.elements) {
    const r = el.diameter/2 || 1.5;
    const sensor = ['detector','monitor'].includes(el.type);
    const glass = el.type === 'lens' || el.cube;
    const color = el.source ? 0xffb15a : sensor ? 0x6bdfbd : glass ? 0x75baff : 0xadc0d7;
    const shape = el.cube ? new T.BoxGeometry(el.cube,el.cube,el.cube) :
      el.profile ? new T.LatheGeometry(el.profile.map(([x,y]) => new T.Vector2(x,y)),48) :
      new T.CylinderGeometry(r,r,el.thickness || Math.max(.1,r*.09),48);
    const mesh = new T.Mesh(shape, new T.MeshStandardMaterial({
      color,side:T.DoubleSide,roughness:.32,transparent:true,opacity:glass ? .43 : .8,depthWrite:false}));
    mesh.position.fromArray(el.position);
    mesh.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),new T.Vector3(...el.axis).normalize());
    optics.add(mesh);
  }
  for (const [center,size,yaw,pitch,round] of data.bodies) {
    const shape = round ? new T.CylinderGeometry(size[0]/2,size[0]/2,size[2],32).rotateX(Math.PI/2)
                        : new T.BoxGeometry(...size);
    const mesh = new T.Mesh(shape,new T.MeshStandardMaterial({color:0x485d73,roughness:.65}));
    mesh.position.fromArray(center);
    mesh.rotation.set(0,-pitch,yaw,'ZYX');
    hardware.add(mesh);
  }
  if (initial) { fit(); initial=false; }
}

function display(buffer) {
  const n = new DataView(buffer).getUint32(0,true);
  const data = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,n)));
  const lines = new Float32Array(buffer,4+n);
  geometry(data);
  for (const group of [rays,ghosts]) {
    clear(group);
    const positions = [], colors = [];
    for (let i=0;i<lines.length;i+=8) {
      if ((lines[i+7]<0) !== (group===ghosts)) continue;
      const rgb = wavelengthRGB(lines[i+6]);
      positions.push(...lines.subarray(i,i+6));
      colors.push(...rgb,...rgb);
    }
    if (!positions.length) continue;
    const g = new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(positions,3));
    g.setAttribute('color',new T.Float32BufferAttribute(colors,3));
    group.add(new T.LineSegments(g,new T.LineBasicMaterial({
      vertexColors:true,transparent:true,opacity:group===ghosts ? .22 : .55,depthWrite:false})));
  }
  draw();
  $('title').textContent = data.name || 'Optical inspector';
  if (!data.report) return;
  $('report').textContent = JSON.stringify(data.report,null,2);
  for (const [name,d] of Object.entries(data.report.detectors)) {
    const row = document.createElement('div'), value = document.createElement('span');
    value.textContent = d.rays+' rays · '+Number(d.power).toPrecision(5)+' power';
    row.append(name,value);
    $('summary').append(row);
  }
  status(data.drawn+' of '+data.rays+' rays shown · '+data.report.diagnostics.length+' diagnostics');
}

const source = $('yaml');
let active, timer;
function status(text,error=false) {
  $('state').textContent = text;
  $('state').toggleAttribute('data-error',error);
}
async function request(path,yaml,signal) {
  if (window.nativeOptics) return window.nativeOptics(path,yaml,signal);
  const res = await fetch('./'+path,{method:'POST',headers:{'X-OptoMech':'inspect'},body:yaml,signal});
  if (!res.ok) throw Error(await res.text());
  return res.arrayBuffer();
}
function schedule(now=false) {
  clearTimeout(timer);
  active?.abort();
  $('report').textContent = '';
  $('summary').replaceChildren();
  if (!now && !$('auto').checked) {
    status('Edited · trace to update the drawing');
    return;
  }
  const yaml = source.value, job = active = new AbortController();
  status('Tracing…');
  timer = setTimeout(async () => {
    try {
      for (const path of ['preview','evaluate']) {
        if (job.signal.aborted) return;
        const frame = await request(path,yaml,job.signal);
        if (job.signal.aborted) return;
        display(frame);
        if ($('report').textContent) break; // cached final frame
        status('Geometric preview · computing final report…');
      }
    } catch (e) {
      if (!job.signal.aborted) status('Trace unavailable. '+e.message,true);
    }
  },now ? 0 : 220);
}
function edit(on) {
  source.hidden = !on;
  $('report').hidden = on;
  $('edit').setAttribute('aria-pressed',on);
  $('show').setAttribute('aria-pressed',!on);
}
$('edit').onclick = () => edit(true);
$('show').onclick = () => edit(false);
$('run').onclick = () => schedule(true);
$('auto').onchange = () => { if ($('auto').checked) schedule(true); };
$('load').onclick = () => $('file').click();
$('file').onchange = async () => {
  const file = $('file').files[0];
  if (!file) return;
  source.value = await file.text();
  $('file').value = '';
  initial = true;
  edit(true);
  schedule(true);
};
$('save').onclick = () => {
  const a = document.createElement('a');
  a.download = 'bench.yaml';
  a.href = URL.createObjectURL(new Blob([source.value],{type:'text/plain;charset=utf-8'}));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),10000);
};
source.oninput = () => schedule();
try {
  const original = window.nativeOptics ? window.initialScene : await (await fetch('./source')).text();
  if (!source.value) { source.value = original; schedule(true); }
} catch (e) { status(e.message,true); }
