// ------------------------------------------------------------------ views
let view = 'persp';
// Bottom has its own grid in place of the solid board. In the other views,
// default to a grid when there is no board until the user sets a preference.
const gridPreferences = new Map();
function fit(region = bounds) {
  const size = region.getSize(new THREE.Vector3()), centre = region.getCenter(new THREE.Vector3());
  const reach = Math.max(size.x, size.y, size.z, 50);
  if (view === 'persp') {
    controlsP.target.copy(centre);
    persp.position.copy(centre).add(new THREE.Vector3(-0.55, -1.0, 0.75).multiplyScalar(reach * 1.35));
    persp.near = reach / 500; persp.far = reach * 50; persp.updateProjectionMatrix();
  } else {
    const w = Math.max(1,stage.clientWidth), hgt = Math.max(1,stage.clientHeight);
    fittedSize = size;
    fittedCentre = region === bounds ? centre : null;
    const half = orthoHeight(size,w,hgt);
    ortho.top = half; ortho.bottom = -half; ortho.left = -half * w / hgt; ortho.right = half * w / hgt; ortho.zoom = 1;
    controlsO.target.copy(centre);
    const [normal,up] = planes[view] || planes.top;
    ortho.up.set(...up);
    ortho.position.copy(centre).addScaledVector(new THREE.Vector3(...normal),reach * 10);
    ortho.lookAt(centre); ortho.updateProjectionMatrix();
  }
  controls.update();
}
// Schematic coordinates are compressed independently of world units.
let worldFrame = null;
function currentFrame() {
  const centre = controls.target.clone();
  const half = camera === persp
    ? persp.position.distanceTo(centre) * Math.tan(persp.fov * Math.PI / 360)
    : (ortho.top - ortho.bottom) / (2 * ortho.zoom);
  return {centre,half};
}
function restoreFrame({centre,half}) {
  fit();
  const direction = camera.position.clone().sub(controls.target);
  controls.target.copy(centre);
  if (camera === persp) {
    direction.setLength(half / Math.tan(persp.fov * Math.PI / 360));
    persp.near = Math.min(persp.near,half / 500);
    persp.far = Math.max(persp.far,half * 50);
  } else {
    ortho.zoom = (ortho.top - ortho.bottom) / (2 * half);
    fittedSize = null;
  }
  camera.position.copy(centre).add(direction);
  camera.updateProjectionMatrix();
  controls.update();
}
function setView(v) {
  if (v === 'fit') { fit(); return; }
  if (v === view || !(viewControls.has(v) || Object.hasOwn(planes,v))) return;
  // A fitted elevation can be much shorter than the bench is deep.
  // Refit on a change of plane unless the user zoomed or panned.
  if (fitted && view !== 'schematic') {
    const fullPlane = camera === ortho && fittedSize && fittedCentre && ortho.zoom === 1 &&
      controls.target.distanceToSquared(fittedCentre) < 1e-8;
    worldFrame = fullPlane ? null : currentFrame();
  }
  const redraw = [view,v].some(name => name === 'schematic' || name === 'bottom');
  view = v;
  viewControls.show(v === 'schematic' ? v : 'persp');
  camera = v === 'persp' ? persp : ortho;
  controlsP.enabled = v === 'persp'; controlsO.enabled = v !== 'persp';
  controls = v === 'persp' ? controlsP : controlsO;
  $('scalebar').hidden = view === 'schematic';
  updatePickTools();
  if (redraw && lastData) {
    rayToggles(draftRays || lastData);
    draw(lastData); drawNotes();
    if (selected?.kind === 'ray') renderInspect();
  }
  if (fitted && worldFrame && v !== 'schematic') restoreFrame(worldFrame);
  else fit();
}
document.querySelectorAll('button[data-view]').forEach(b => b.addEventListener('click', () => setView(b.dataset.view)));

function updateScale() {
  if (view === 'schematic') return;  // no single scale applies to the compressed diagram
  const w = stage.clientWidth, hgt = stage.clientHeight;
  let mmPerPx;
  if (camera === ortho) mmPerPx = (ortho.top - ortho.bottom) / ortho.zoom / hgt;
  else mmPerPx = 2 * persp.position.distanceTo(controlsP.target) * Math.tan(THREE.MathUtils.degToRad(persp.fov / 2)) / hgt;
  if (!isFinite(mmPerPx) || mmPerPx <= 0) return;
  const target = mmPerPx * 120, p = Math.pow(10, Math.floor(Math.log10(target)));
  const nice = [1, 2, 5, 10].map(k => k * p).filter(v => v <= target).pop() || p;
  $('scaleline').style.width = (nice / mmPerPx) + 'px';
  $('scaletext').textContent = `${num(nice)} mm${camera === persp ? ' (at the orbit centre)' : ''}`;
}

// ------------------------------------------------------------------ picking, hover, selection
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
function pickAt(ev, preferItem = false) {
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(mouse, camera);
  const mmPerPx = camera === ortho ? (ortho.top - ortho.bottom) / ortho.zoom / r.height : null;
  raycaster.params.Line.threshold = mmPerPx ? mmPerPx * 4 : Math.max(bounds.getSize(new THREE.Vector3()).length() / 400, 0.3);
  const hits = raycaster.intersectObjects(pickables.filter(obj => obj.visible), true).filter(x => x.object.userData.pick);
  // A ray drawn in front of a body wins; otherwise the nearest thing.
  const firstItem = preferItem && hits[0]?.object.userData.pick.kind !== 'table' && hits.find(x => ['element','source'].includes(x.object.userData.pick.kind));
  let hit = mode === 'select'
    ? selectHit(hits,selected,ev.shiftKey,h => (draftRays || lastData).seg_info[rayIndex[Math.floor(h.index/2)]]?.[0])
    : firstItem || hits[0] || null;
  if (hit && hit.object.userData.pick.kind === 'ray') {
    // Reduced traces use different launch IDs. Only the final draft can be inspected.
    if ((trialDrafts || drafts).size && (draftRays?.quality !== 'full' || mode === 'note')) return null;
    const rays = draftRays || lastData;
    const j = Math.floor(hit.index / 2), i = rayIndex[j];
    const [rayId, surf, bounce] = rays.seg_info[i];
    const s = rays.segments[i], a = new THREE.Vector3(s[0], s[1], s[2]), b = new THREE.Vector3(s[3], s[4], s[5]);
    const da = new THREE.Vector3(...place(s.slice(0, 3))), db = new THREE.Vector3(...place(s.slice(3, 6)));  // as drawn
    const t = Math.min(1, Math.max(0, hit.point.clone().sub(da).dot(db.clone().sub(da)) / Math.max(db.distanceToSquared(da), 1e-12)));
    return { kind: 'ray', id: rayId, bounce, branch: rays.seg_branch[i], t, segment: i, point: a.clone().lerp(b, t) };
  }
  if (hit) return { ...hit.object.userData.pick, point: hit.point.clone() };
  // Nothing hit: the point on the grid plane (the table top), for notes and measures.
  const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), -(grid ? grid.userData.z : 0));
  const p = new THREE.Vector3();
  if (raycaster.ray.intersectPlane(plane, p)) return { kind: 'point', point: p };
  return null;
}

const hoverBox = new THREE.Box3Helper(new THREE.Box3(), 0x9aa7b8); hoverBox.visible = false; overlay.add(hoverBox);
const selBox = new THREE.Box3Helper(new THREE.Box3(), 0x4fb3ff); selBox.visible = false; overlay.add(selBox);
let rayHighlight = null, ghostHighlight = null;
let hovered = null, selected = null, selectionNames = [];
const extraBoxes = [], optimizerBoxes = [];
let optimizerNames = [];
function outlineOptimizer() {
  const names = $('tab-optimizer').classList.contains('on') ? optimizerNames.filter(n => byName.get(n)?.some(o => o.visible)) : [];
  while (optimizerBoxes.length < names.length) {
    const box = new THREE.Box3Helper(new THREE.Box3(),0xffc15f);
    box.material.depthTest = false;
    box.material.transparent = true;
    box.renderOrder = 9;
    overlay.add(box);
    optimizerBoxes.push(box);
  }
  optimizerBoxes.forEach((box,i) => {
    box.visible = i < names.length;
    if (box.visible) box.box.copy(boxOf(names[i])).expandByScalar(3.5);
  });
}

function boxOf(name, role) {
  const b = new THREE.Box3();
  for (const o of byName.get(name) || []) {
    if (!role || o.userData.pick?.role === role) b.expandByObject(o);
  }
  // A simplified mount may share the optic's mesh. Select its assembly in that case.
  return role && b.isEmpty() ? boxOf(name) : b;
}
const hiddenComponents = new Set();
function toggleVisibility(name) {
  if (!hiddenComponents.delete(name)) hiddenComponents.add(name);
  applyIsolation();
  refreshHighlights();
  buildTree.visibility();
}
function applyIsolation() {
  const toggle = $('isolateSelection');
  toggle.disabled = !selectionNames.length;
  if (toggle.disabled) toggle.checked = false;
  const visible = toggle.checked ? new Set(selectionNames) : null;
  for (const [name,objects] of byName) {
    const show = !hiddenComponents.has(name) && (!visible || visible.has(name));
    for (const obj of objects) obj.visible = show;
  }
  componentLabels.invalidate();
}
$('isolateSelection').onchange = () => { applyIsolation(); refreshHighlights(); };
function refreshHighlights() {
  outlineOptimizer();
  const extra = selectionNames.filter(n => n !== selected?.name && byName.get(n)?.some(o => o.visible));
  while (extraBoxes.length < extra.length) {
    const box = new THREE.Box3Helper(new THREE.Box3(),0x4fb3ff);
    overlay.add(box); extraBoxes.push(box);
  }
  extraBoxes.forEach((box,i) => {
    box.visible = i < extra.length;
    if (box.visible) box.box.copy(boxOf(extra[i])).expandByScalar(1.5);
  });
  hoverBox.visible = !!(hovered && hovered.name && byName.get(hovered.name)?.some(o => o.visible) && (!selected || selected.name !== hovered.name));
  if (hoverBox.visible) hoverBox.box.copy(boxOf(hovered.name)).expandByScalar(1);
  selBox.visible = !!(selected && selected.name && byName.get(selected.name)?.some(o => o.visible));
  if (selBox.visible) selBox.box.copy(boxOf(selected.name)).expandByScalar(1.5);
  if (rayHighlight) { overlay.remove(rayHighlight); rayHighlight.geometry.dispose(); rayHighlight = null; }
  if (ghostHighlight) { overlay.remove(ghostHighlight); ghostHighlight.geometry.dispose(); ghostHighlight = null; }
  if (selected && selected.kind === 'ray' && selected.ghosts && selected.ghosts.length && $('ghostRays').checked && view !== 'schematic') {  // all its ghost segments, fetched
    const gp = new Float32Array(selected.ghosts.length * 6);
    selected.ghosts.forEach((s, i) => gp.set(s.slice(0, 6), i * 6));
    ghostHighlight = lineSegments(gp, { color: 0xe08af0, transparent: true, opacity: 0.6, depthTest: false });
    ghostHighlight.renderOrder = 9; overlay.add(ghostHighlight);
  }
  if (selected && selected.kind === 'ray' && lastData) {
    const pts = [];
    const rays = draftRays || lastData;
    rayIndex.forEach(i => { if (rays.seg_info[i][0] === selected.id) pts.push(...place(rays.segments[i].slice(0, 3)), ...place(rays.segments[i].slice(3, 6))); });
    rayHighlight = lineSegments(new Float32Array(pts), { color: 0xffffff, depthTest: false });
    rayHighlight.renderOrder = 10; overlay.add(rayHighlight);
  }
  document.querySelectorAll('.tree-i').forEach(e => {
    e.classList.toggle('sel', selectionNames.includes(e.dataset.name) || selected?.name === e.dataset.name);
    e.classList.toggle('hover', !!hovered && hovered.name === e.dataset.name);
  });
}
function setHover(p) {
  const key = p && p.name ? p.name : null;
  if ((hovered && hovered.name) === key) return;
  hovered = key ? { name: key } : null;
  refreshHighlights();
}
