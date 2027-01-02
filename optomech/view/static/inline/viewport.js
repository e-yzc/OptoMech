import * as THREE from 'three';
import { lightScene, wavelengthRGB } from './lighting.js';
import { icon, toolbar, commandPalette } from './tools.js';
import { sceneTree } from './scene-tree.js';
import { numericField } from './fields.js';
import { alignmentTools } from './alignment.js';
import { fieldRecovery, captureFields } from './recovery.js';
import { componentLocks, componentMenu, confirmRemoval } from './components.js';
import { componentGroups } from './groups.js';
import { dimensions, pointCount, positionOf, surfaceAnchor } from './measures.js';
import { installMovement } from './movement.js';
import { designKeys, focusDrag, installDrag, selectHit, wavelengths } from './interaction.js';
import { diagramTriangles, schematicPaths, splitWaists, lensProfile } from './schematic.js';
import { docks } from './docks.js';
import { optimizerPanel } from './optimizer.js';
import { benchTolerance } from "./bench-tolerance.js";
import { analysisPanel, detectorPanel, lengthLabel } from './analysis.js';
import { interfaceWatcher, liveMeasurements, liveRays, readReply, traceProgress } from './live.js';
import { arrangement, mountPitchError, pitchBounds, previewPose, placementScene } from './arrange.js';
import { profiles, planeAt } from './profile.js';
import { movableLabels } from './labels.js';
import { mounting } from './mounts.js';
import { raiseWindow } from './floating.js';
import { picker } from './picker.js';
import { boxSelection, planeSize, planes, viewCube } from './navigation.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

// ------------------------------------------------------------------ renderer, cameras, controls
const stage = document.getElementById('stage');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
} catch (error) {
  window.optomechViewerError = 'The 3D viewer could not start WebGL 2. Enable hardware acceleration and reload, or try another browser with WebGL 2 support. You can still run optomech trace from the command line.';
  throw error;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;  // the plates of a kinematic mount are cut from one vendor body
stage.prepend(renderer.domElement);
const labelRenderer = new CSS2DRenderer({ element: document.getElementById('labels') });

const scene = new THREE.Scene();
lightScene(scene, THREE);
const persp = new THREE.PerspectiveCamera(35, 1, 1, 50000);
persp.up.set(0, 0, 1);
const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, -100000, 100000);
let camera = persp;
const controlsP = new OrbitControls(persp, renderer.domElement);
controlsP.enableDamping = false;
const controlsO = new OrbitControls(ortho, renderer.domElement);
controlsP.zoomSpeed = controlsO.zoomSpeed = 3;
controlsO.enableRotate = false; controlsO.enabled = false; controlsO.screenSpacePanning = true;
let controls = controlsP;
// Wheel deltas are CSS units. Cancel OrbitControls' integer display-density
// divisor so a Retina trackpad travels as far as a standard display.
function wheelZoomSpeed(mode, density) {
  const pixels = mode === 1 ? 16 : mode === 2 ? 100 : 1;
  return 6 * pixels * Math.max(1, Math.floor(density));
}
renderer.domElement.addEventListener('wheel', event => {
  controls.zoomSpeed = wheelZoomSpeed(event.deltaMode, devicePixelRatio);
}, {capture:true, passive:true});
// Keep drag and touch sensitivity independent of the wheel and scroll gestures.
renderer.domElement.addEventListener('wheel', () => { controls.zoomSpeed = 3; }, {passive:true});
let content = new THREE.Group(); scene.add(content);
const overlay = new THREE.Group(); scene.add(overlay);      // hover and selection boxes, the picked ray
const measureGroup = new THREE.Group(); scene.add(measureGroup);
const noteGroup = new THREE.Group(); scene.add(noteGroup);
let grid = null;

// Recompute the viewing area on dock/window resize, keeping the user's zoom and pan.
let fittedSize = null, fittedCentre = null;
function orthoHeight(size,w,h) {
  const projected = planeSize(size,view);
  return Math.max(projected.y, projected.x*h/w) * .63 + 10;
}
let lastWidth = 0, lastHeight = 0;
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  const ratio = Math.min(devicePixelRatio,2);
  if (w === lastWidth && h === lastHeight && renderer.getPixelRatio() === ratio) return;
  lastWidth = w; lastHeight = h;
  renderer.setDrawingBufferSize(w,h,ratio);
  labelRenderer.setSize(w, h);
  stage.style.setProperty('--opticWidth',Math.max(0,w-24)+'px');
  stage.style.setProperty('--opticHeight',Math.max(0,h-70)+'px');
  persp.aspect = w / h; persp.updateProjectionMatrix();
  let hh = (ortho.top - ortho.bottom) / 2;
  if (fittedSize && camera === ortho) {
    hh = orthoHeight(fittedSize,w,h);
  }
  ortho.top = hh; ortho.bottom = -hh;
  ortho.left = -hh * w / h; ortho.right = hh * w / h; ortho.updateProjectionMatrix();
}
// Setting the WebGL buffer clears it. Resize only immediately before painting,
// never between the animation frame and browser compositing.

// ------------------------------------------------------------------ helpers
const css = rgb => new THREE.Color(...rgb).getStyle();
const $ = id => document.getElementById(id);
const viewControls = toolbar($);
$('fitView').append(icon('fit'));
window.addEventListener('optomech-theme', () => {
  scene.background.set(getComputedStyle(document.documentElement).getPropertyValue('--canvas').trim());
  if (lastData && view === 'schematic') draw(lastData);
});
$('snapCue').prepend(icon('snapBtn'));
if (window.frameElement) document.querySelector('header').hidden = true;
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  if (tag === 'button' && attrs?.['aria-label'] && !e.title) e.title = attrs['aria-label'];
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function num(v, sig = 5) {
  if (typeof v !== 'number') return v;
  if (v === 0) return '0';
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return String(v);
  const a = Math.abs(v);
  return a >= 1e-3 && a < 1e6 ? String(+v.toPrecision(sig)) : v.toExponential(3);
}
function val(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') return num(v);
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (Array.isArray(v)) return v.every(x => typeof x !== 'object' || x === null) ? '[' + v.map(val).join(', ') + ']' : JSON.stringify(v);
  if (typeof v === 'object') return Object.entries(v).map(([k, x]) => `${k}: ${val(x)}`).join(', ');
  return String(v);
}
function dl(rows) {
  const d = h('dl');
  for (const [k, v] of rows) if (v !== undefined) {
    const nested = Array.isArray(v) && v.some(x => x && typeof x === 'object');  // a list of records: as JSON, full width
    if (nested) d.append(h('dt', { text: k, style: 'grid-column: 1 / -1' }), h('dd', { style: 'grid-column: 1 / -1; text-align: left' }, h('pre', { text: JSON.stringify(v, null, 1) })));
    else d.append(h('dt', { text: k }), h('dd', {}, v instanceof Node ? v : val(v)));
  }
  return d;
}
const fmt = (v, d = 3) => v === null || v === undefined ? '—' : Number(v).toFixed(d);
const startTrace = traceProgress($);
const traceTasks = {edit:'Tracing changes',preview:'Tracing draft',profile:'Computing profile',
  throughput:'Measuring power',moments:'Computing beam moments',optimize:'Optimizing',ghosts:'Tracing ghost rays'};
async function getJSON(url, opts) {
  const task = traceTasks[url.split('?')[0].split('/').pop()];
  const finish = task && startTrace(task);
  try {
    const r = await fetch(url, opts); const j = await readReply(r);
    // A preview can become stale during Save & Exit. The save owns its
    // confirmation poll, so a background refresh must not supersede it.
    if (j && j.stale) setTimeout(() => poll());
    if (j && j.error && r.status !== 200) throw Object.assign(new Error(j.error), { stale: !!j.stale });
    return j;
  } finally { finish?.(); }
}

const MATERIALS = {
  lens: new THREE.MeshPhysicalMaterial({ color: 0xa8d7ff, transparent: true, opacity: 0.32, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false }),
  prism: new THREE.MeshPhysicalMaterial({ color: 0xa8d7ff, transparent: true, opacity: 0.32, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false }),
  ideal_lens: new THREE.MeshPhysicalMaterial({ color: 0xffd27a, transparent: true, opacity: 0.45, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false }),
  mirror: new THREE.MeshStandardMaterial({ color: 0xd9dde3, metalness: 0.19, roughness: 0.8, side: THREE.DoubleSide }),
  beamsplitter: new THREE.MeshStandardMaterial({ color: 0xb48cff, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }),
  filter: new THREE.MeshPhysicalMaterial({ color: 0xe0563a, transparent: true, opacity: 0.45, roughness: 0.1, side: THREE.DoubleSide, depthWrite: false }),
  grating: new THREE.MeshStandardMaterial({ color: 0x9fb4c8, metalness: 0.14, roughness: 0.8, side: THREE.DoubleSide }),
  phase_plate: new THREE.MeshStandardMaterial({ color: 0x4f6b8a, metalness: 0.4, roughness: 0.3, side: THREE.DoubleSide }),
  polarizer: new THREE.MeshPhysicalMaterial({ color: 0x3d4450, transparent: true, opacity: 0.6, roughness: 0.2, side: THREE.DoubleSide, depthWrite: false }),
  waveplate: new THREE.MeshPhysicalMaterial({ color: 0xc8e6a8, transparent: true, opacity: 0.4, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false }),
  faraday_rotator: new THREE.MeshStandardMaterial({ color: 0xa0402a, metalness: 0.6, roughness: 0.35, side: THREE.DoubleSide }),
  detector: new THREE.MeshStandardMaterial({ color: 0x2f9e62, roughness: 0.6, side: THREE.DoubleSide }),
  block: new THREE.MeshStandardMaterial({ color: 0x23272e, roughness: 0.9, side: THREE.DoubleSide }),
  monitor: new THREE.MeshBasicMaterial({ color: 0x2f9e62, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }),
  hardware: new THREE.MeshStandardMaterial({ color: 0x38424c, metalness: 0.064, roughness: 0.8, side: THREE.DoubleSide }),
  post: new THREE.MeshStandardMaterial({ color: 0xd9dfe8, metalness: 0.11, roughness: 0.8 }),
  laser: new THREE.MeshStandardMaterial({ color: 0x2f4468, metalness: 0.3, roughness: 0.6 }),
  clash: new THREE.MeshStandardMaterial({ color: 0xff4d4d, emissive: 0x5a0d0d, metalness: 0.2, roughness: 0.6 }),
  table: new THREE.MeshStandardMaterial({ color: 0x8d96a0, metalness: 0.12, roughness: 0.8 }),
  cube: new THREE.MeshPhysicalMaterial({ color: 0xa8d7ff, transparent: true, opacity: 0.32, roughness: 0.05, side: THREE.DoubleSide, depthWrite: false }),  // glass, as a lens
};

const componentLabels = movableLabels(stage, boxOf);
function label(text, position, cls = '') {
  const div = document.createElement('div');
  div.className = 'label ' + cls; div.textContent = text;
  const obj = new CSS2DObject(div);
  obj.position.copy(position); return obj;
}
function tag(obj, pick) { obj.traverse(o => { o.userData.pick = pick; }); return obj; }
