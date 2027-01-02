// ------------------------------------------------------------------ recorded sessions
let epStep = null, epFollow = false, sessionOpened = false;
let shown = null;  // the last stepped payload received, also one whose step could not be drawn
function stepped(d) { return d ? d.session : null; }
const pj = v => JSON.stringify(v, null, 1).replace(/\[\s*([^\[\]{}]*?)\s*\]/g, (m, inner) => "[" + inner.split(/,\s*/).map(s => s.trim()).join(", ") + "]");  // short arrays on one line
function stepPanel(data) {
  const step = stepped(data);
  if (!step) return;
  $("hint").textContent = "drag to orbit right-drag to pan scroll to zoom click to inspect ← → step through the " + data.mode;
  $('epTab').style.display = '';
  $('epbar').style.display = 'block';
  if (!sessionOpened) { sessionOpened = true; switchTab('session'); }
  const slider = $('epSlider');
  $('epPrev').disabled = step.step === 0;
  $('epNext').disabled = step.step === step.steps;
  slider.max = step.steps;
  slider.value = step.step;
  $('epLabel').textContent = `step ${step.step} / ${step.steps}`;
  drawTicks();
  const box = $('session');
  box.replaceChildren();
  sessionPanel(step, box);
}
function drawTicks() {
  const ep = stepped(shown);
  if (!ep) return;
  const t = $('epticks'); t.replaceChildren();
  const noted = new Set(notes.map(n => n.step ?? 0));
  for (let k = 0; k <= ep.steps; k++) {
    const call = k ? ep.calls[k - 1] : null;
    const a = k ? call.tool : 'start';
    t.append(h('span', { class: (k === ep.step ? 'on' : '') + (noted.has(k) ? ' has-note' : '') + (call && call.ok === false ? ' failed' : ''), title: `step ${k}: ${a}`, text: `${k} ${a.replace('_scene', '')}`, onclick: () => goStep(k) }));
  }
}
function sessionPanel(se, box) {
  const c = se.call || {};
  $('epAction').textContent = se.step ? `${c.tool}${c.ok === false ? ' refused' : ''}` : 'the request';
  const last = se.step === se.steps && se.final;
  const bench = se.bench_step === null ? 'No bench available' : !se.step ? 'Initial bench'
    : se.bench_step === se.step ? 'Bench from this step' : 'Bench unchanged since step '+se.bench_step;
  const outcome = !se.step ? 'Start' : c.ok === false ? 'Refused' : c.ok ? 'Completed' : 'No result';
  box.append(h('div',{class:'row'},h('h1',{text:'Step '+se.step+' of '+se.steps+' · '+(c.tool || 'Request')}),
    h('span',{class:'pill'+(c.ok === false ? ' miss' : c.ok ? ' ok' : ''),text:outcome})),
    h('p',{class:'meta',text:bench}),
    h('p',{class:'stepText',text:se.step ? c.say || '' : se.instruction || ''}));
  if (c.ok === false) box.append(h('p',{class:'diag',text:c.error || 'Request refused'}));
  if (last) box.append(h('p',{class:'stepText',text:se.final}));
  if (se.step) box.append(...section('Original request',h('p',{class:'stepText',text:se.instruction || ''})),
    ...section('Tool arguments',h('pre',{text:pj(se.args ?? {})})),
    ...section('Raw response',h('pre',{text:typeof se.result === 'string' ? se.result : pj(se.result ?? null)})));
  box.append(...section('Session details',h('p',{text:[se.title,se.agent,se.scene_file,
      se.final ? 'Finished' : 'In progress'].filter(Boolean).join(' · ')})),
    ...section('Notes on this step',h('div',{id:'sessionNotes'},notesFor(()=>true))));
}
async function goStep(k) {
  epFollow = false; $('epFollow').checked = false;
  epStep = k; version = null; await poll(true);
}
function stepBy(d) { const ep = stepped(shown); if (ep) goStep(Math.max(0, Math.min(ep.steps, ep.step + d))); }
$('epSlider').addEventListener('change', e => goStep(+e.target.value));
$('epSlider').addEventListener('input', e => { $('epLabel').textContent = `step ${e.target.value} / ${stepped(shown).steps}`; });
$('epPrev').addEventListener('click', () => stepBy(-1));
$('epNext').addEventListener('click', () => stepBy(1));
$('epFollow').addEventListener('change', e => { epFollow = e.target.checked; if (epFollow) { epStep = null; version = null; poll(true); } });

// ------------------------------------------------------------------ polling
// version: of the last scene reply; shownVersion: of what is drawn (a scene error keeps the last good bench drawn, a
// step without a bench draws none), which every request about rays, ghosts, beams and notes names.
let version = null, shownVersion = null, polling = false, pollSeq = 0;
const dot = $('dot');
function showBench(data) {
  $('ghostRays').checked = ghostPreference ?? !!data.report.ghost_order;
  const noCAD = data.cad_available === false;
  $('preview').hidden = noCAD;
  $('vendorBodiesOption').hidden = noCAD;
  $('approximate').hidden = !noCAD;
  // The recording timeline may refresh while the same step still shows the same trace.
  if ((lastData?.bench_version ?? shownVersion) !== (data.bench_version ?? data.version)) {
    down = null;
    pending = [];
    updateModeHint();
    rulers.load(data);
  }
  // The scene can omit the ray count. Use the resolved default for editing and draft recovery.
  for (const src of data.sources) {
    if (src.entry && src.type !== 'rays' && data.editor?.rays == null) src.entry.rays ??= src.rays;
  }
  lastData = data; shownVersion = data.version;
}
// A step without a bench (or whose bench could not be traced): every display drawn from a bench goes, so that nothing
// of the step before is shown as this one's: the 3D content and note pins, the measurements, the tree, the scene tab,
// the inspector and the ray counts. Its notes are read again by the caller.
function clearBench(data) {
  $('approximate').hidden = true;

  resetContent();
  activeColour?.close();
  $('srcToggles').replaceChildren(); delete $('srcToggles').dataset.sources;
  $('sourceLayers').hidden = true;
  $('bodyNote').textContent = '';
  $('tree').replaceChildren(); lastData = null; selected = null; hovered = null;
  shownVersion = data.version;
  refreshHighlights();
  disposeGroup(noteGroup); noteGroup.clear();
  pending = [];
  updateModeHint();
  rulers.load({});
  drawMeasures();
  $('traceDevice').textContent = $('partTotal').textContent = '';
  $('openParts').disabled = true;
  $('partsReport').close();
  $('title').title = $('title').textContent = data.file || ''; $('meta').textContent = `step ${stepped(data).step}: no bench drawn`;
  for (const id of ['detectors', 'elements', 'parts']) $(id).replaceChildren(h('p', { class: 'meta', text: '—' }));
  $('raySample').textContent = '';
  for (const k of ['arriving', 'stopped', 'clipped', 'escaped', 'unfinished', 'diffracted', 'ghost']) $('n-' + k).textContent = '';
  renderInspect();
}
// Only carry edits back to the same file version. Keep this handoff in the
// current browser tab; nothing is written to the design or its notes.
const reloadKey = 'optomech.reload:' + location.pathname;
let reloading = false, pointerDown = false;
addEventListener('pointerdown', () => pointerDown = true, true);
for (const event of ['pointerup','pointercancel','blur']) addEventListener(event, () => pointerDown = false, true);
function canReload() {
  return !!lastData && !trialDrafts && !saving && !reloading && !drag && !pointerDown && !draft && !pending.length &&
    !mountUI.isOpen() && !document.querySelector('dialog:modal,#partDialog[open],textarea:focus,input:focus,select:focus') &&
    ![...document.querySelectorAll('textarea')].some(t => t.value && t.isConnected && !t.hidden);
}
function prepareReload() {
  if (!canReload()) return false;
  const state = {version:shownVersion,view,current:snapshotDrafts(),pendingHistory,
    tabs:[...document.querySelectorAll('[data-tab].on')].map(el => el.dataset.tab),
    position:camera.position.toArray(),target:controls.target.toArray(),zoom:camera.zoom,
    profile:profile.snapshot(),profilePinned:profile.pinned(),measures:rulers.handoff()};
  try {
    sessionStorage.setItem(reloadKey,JSON.stringify(state,(k,v) => v instanceof Map ? [...v] : v));
    reloading = true;
    return true;
  } catch { return false; }
}
function resumeInterface() {
  let state;
  try { state = JSON.parse(sessionStorage.getItem(reloadKey)); } catch { return; }
  if (!state) return;
  sessionStorage.removeItem(reloadKey);
  if (state.version !== shownVersion) return;
  pendingHistory.blockRedo = state.pendingHistory.blockRedo;
  for (const op of ['undo','redo']) {
    for (const entry of state.pendingHistory[op]) {
      pendingHistory[op].push(entry.drafts ? {...entry,drafts:new Map(entry.drafts)} : entry);
    }
  }
  if (viewControls.has(state.view) || Object.hasOwn(planes,state.view)) {
    setView(state.view);
    camera.position.fromArray(state.position);
    camera.zoom = state.zoom;
    camera.updateProjectionMatrix();
    controls.target.fromArray(state.target);
    controls.update();
  }
  restorePending(state.current);
  for (const tab of state.tabs) if ($('tab-'+tab)) switchTab(tab);
  rulers.resume(state.measures);
  drawMeasures();
  const detector = lastData.elements.find(el => el.name === state.profile?.detector);
  if (detector) profile.open(detector,state.profile,true);
  if (state.profilePinned) profile.pin(true);
}
const checkInterface = interfaceWatcher(() => {
  if (prepareReload()) location.reload();
});
async function checkCollisions(data) {
  const status = $('collisionStatus');
  status.hidden = data.report.mechanics?.collision_bodies?.mode !== 'pending';
  if (status.hidden) return;
  const active = () => lastData === data && version === data.version;
  try {
    const response = await fetch('./api/collisions?version=' + encodeURIComponent(data.version));
    const result = await response.json();
    if (!active()) return;
    if (!response.ok || result.version !== data.version) throw Error(result.error || 'Unexpected scene version.');
    const report = data.report;
    report.collisions = result.collisions;
    report.mechanics.collision_bodies = result.collision_bodies;
    report.diagnostics = result.diagnostics;
    data.diagnostic_targets = result.diagnostic_targets;
    for (const group of ['elements','sources']) {
      for (const item of data[group]) item.diagnostics = result[group][item.name];
    }
    // Replace only the diagnostic rows. Rebuilding the inspector would discard typed edits.
    const item = [...data.elements,...data.sources].find(i => i.name === selected?.name);
    if (item) {
      $('itemDiagnostics')?.replaceChildren(diagBlock(item.diagnostics));
      $('itemCollisions')?.replaceChildren(...collisionRows(report.collisions.filter(c =>
        c.a.element === item.name || c.b.element === item.name)));
    }
    if (!proposal && !draftRays && !drag) {
      showCollisions(report.collisions);
      if (view !== 'schematic' && report.collisions.length) {
        drawHardware(data,data.shapes,null,s => $('vendorBodies').checked && s.vendor && partGeometry.get(s.part));
        refreshHighlights();
      }
    }
    if (result.collision_bodies.note) setIssues('Collision check',[{text:result.collision_bodies.note}]);
  } catch (error) {
    if (!active()) return;
    data.report.mechanics.collision_bodies = {mode:'failed'};
    setIssues('Collision check',[{text:'Collision check failed. '+error.message,error:true}]);
  } finally {
    if (active()) { status.hidden = true; renderIssues(); }
  }
}
async function poll(force = false) {
  if (($('deleteDialog').open && !force) || $('recoverFields').open || ((saving || polling || drag || pointerDown) && !force)) return;
  polling = true;
  // Each request is tagged with what it was made for (its sequence number and the step asked for): a reply that comes
  // back after a newer request was made, or after the step to show changed, is dropped, so an older step never
  // replaces a newer one.
  const seq = ++pollSeq, want = epStep !== null && !epFollow ? epStep : null;
  const current = () => seq === pollSeq;
  const finish = startTrace('Tracing scene',!lastData);
  try {
    const q = new URLSearchParams({ have: version ?? '', defer_collisions:'1' });
    if (want !== null) q.set('step', want);
    if (!lastData && !version) q.set('opening','1');
    let response = await fetch('./api/scene?' + q);
    let data = await response.json();
    if (data.opening && current()) {
      // A sampled first frame has no saved version, inspector, or measurements.
      // Always request the authoritative report, even if the file changes meanwhile.
      q.delete('opening');
      const stage = $('stage');
      stage.inert = true;
      try {
        draw(data);
        statusText('Preview · checking optics and hardware…');
        response = await fetch('./api/scene?' + q);
        data = await response.json();
      } finally {
        stage.inert = false;
        if (!lastData) { resetContent(); fitted = false; }
      }
    }
    if (current() && response.ok) checkInterface(response.headers.get('X-OptoMech-UI'));
    if (response.ok) setIssues('Connection',[]);
    if ((!force && (drag || pointerDown)) || !current() || want !== (epStep !== null && !epFollow ? epStep : null) || data.unchanged) return;
    mountUI.close();
    resetRayPreview();
    if (data.version !== version) dismissed.clear();
    issuesByGroup.clear();
    $('collisionStatus').hidden = true;
    version = data.version;
    if (stepped(data)) shown = data;
    stepPanel(data);
    if (stepped(data) && (epStep === null || epFollow)) epStep = stepped(data).step;
    if (data.error) {
      $('rayCount').hidden = true;
      $('docState').textContent = 'Error';
      $('selectionTools').hidden = $('mountTools').hidden = $('arrange').hidden = $('distributeTools').hidden = true;
      $('reviewCounts').hidden = $('addTools').hidden = $('addMonitor').hidden = $('addSource').hidden = $('add').hidden = $('history').hidden = true;
      $('editor')?.remove();
      $('opticTools').replaceChildren();
      analysis.load(null);
      profile.load(null);
      refreshLive();
      readouts.clear();
      statusText('Trace unavailable');
      setIssues('Scene',[{title:lastData ? 'Scene error — showing last good trace' : 'Trace unavailable',text:data.error,error:true}]);
      if (stepped(data)) {  // a step is its own bench: never show another step's in its place
        clearBench(data);
        await loadNotes();  // this step's notes (listed: no bench to pin them on), not the step before's
        if (current()) stepPanel(data);
      }
      return;
    }

    drag = null;
    const ownEdit = savedEdit?.version === data.version;
    const external = drafts.size && !ownEdit ? captureFields(lastData,drafts) : null;
    if (external) drafts.clear();
    if (!ownEdit) {
      pendingHistory.undo.length = pendingHistory.redo.length = 0;
      pendingHistory.blockRedo = false;
    }
    savedEdit = null;
    showBench(data);
    if (selected?.name && ![...data.sources,...data.elements].some(e => e.name === selected.name)
        && !Object.hasOwn(data.report.mechanics?.cages || {}, selected.name)) select(null);
    $('componentMenu').hidePopover();
    workbench(data);
    loadBodies(data);
    rayToggles(data);
    draw(data); panel(data);
    void checkCollisions(data);
    await loadNotes();
    if (!current()) return;  // a newer request is under way: it draws the rest
    tree(data);
    stepPanel(data);
    if (selected) renderInspect();
    resumeInterface();
    recovery.review(data,external,drafts.size > 0);
    if (!drafts.size) recovery.save(data,drafts);
    dot.classList.add('flash'); setTimeout(() => dot.classList.remove('flash'), 500);
  } catch (e) {
    if (current()) setIssues('Connection',[{text:'Lost contact with the OptoMech server.',error:true}]);
  } finally { finish(); if (current()) polling = false; }
}
switchTab('scene');
setView('schematic');  // initialize after the picking and measurement tools
resize(); poll(); setInterval(() => { if (!window.frameElement?.inert) poll(); }, 1000);
window.__viewer = { editAction, canReload, prepareReload, cancelReload:() => { reloading = false; sessionStorage.removeItem(reloadKey); },
  dirty, sceneDirty, saveForClose, discardRecovery:recovery.discard, saving: () => saving || pendingNotes > 0, select, setView, setMode, goStep, state: () => ({ selected, view, mode, measures: measures.map(m => ({ kind: m.kind, text: m.text })), notes }) };

const drawAxes = viewCube($('axisKey'),setView);
renderer.setAnimationLoop(() => {
  if (window.frameElement?.inert) return;
  resize();
  viewport.set(lastWidth,lastHeight);
  controls.update(); updateScale(); sizeSourceMarkers(); renderer.render(scene,camera);
  labelRenderer.render(scene,camera); componentLabels.layout(camera); arrange.render(); drawAxes(camera,view);
  drawFocalGuides();
});
window.optomechViewerStarted = true;  // the renderer and controls initialized (see the script above)
