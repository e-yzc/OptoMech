// Position drafts move the rendered assembly on its original projection.
const pendingHistory = {undo:[], redo:[]};
function snapshotDrafts() {
  return {drafts:new Map(drafts), selection:selected, names:selectionNames};
}
function remember(before) {
  pendingHistory.undo.push(before);
  if (pendingHistory.undo.length > 80) pendingHistory.undo.shift();
  if (pendingHistory.redo.some(entry => entry.saved)) pendingHistory.blockRedo = true;
  pendingHistory.redo.length = 0;
}
// Collapse field edits into one server undo step. Keep earlier saved entries
// paired with their group changes, along with local lock and group operations.
function recordSave() {
  pendingHistory.undo = pendingHistory.undo.filter(entry => !entry.drafts);
  remember({saved:true});
  pendingHistory.blockRedo = false;
  if (drafts.size) remember({drafts:new Map(), selection:selected, names:selectionNames});
}
// Deletion is saved immediately. Keep its place between local edits, dropping only
// the discarded fields so undo restores deleted components at their saved values.
function recordDeletion(names) {
  function discard(fields) {
    for (const key of fields.keys()) if (names.includes(JSON.parse(key)[1])) fields.delete(key);
  }
  discard(drafts);
  let next = drafts;
  for (let i = pendingHistory.undo.length - 1; i >= 0; i--) {
    const entry = pendingHistory.undo[i];
    if (!entry.drafts) continue;
    discard(entry.drafts);
    if (JSON.stringify([...next]) === JSON.stringify([...entry.drafts])) pendingHistory.undo.splice(i,1);
    else next = entry.drafts;
  }
  remember({saved:true,groupChange:groups.remove(names)});
  pendingHistory.blockRedo = false;
}
function previewPosition(group,item) {
  if (item.livePose) return item.livePose.position;
  const values = (trialDrafts || drafts).get(JSON.stringify([group,item.name]))?.position;
  if (!values?.every(x => x !== '' && Number.isFinite(+x))) return item.position;
  // Position fields locate the installation. Keep the optical offset while dragging.
  return values.map((x,i) => +x + (item.position[i] - (item.entry?.position?.[i] ?? item.position[i])));
}
function previewPositions() {
  if (!lastData) return;
  for (const item of lastData.elements) {
    if (item.livePose && item.liveDraft !== JSON.stringify((trialDrafts || drafts).get(JSON.stringify(['elements',item.name]))))
      item.livePose = undefined;
  }
  componentLabels.invalidate?.();
  mountUI.refresh();
  rayPreview.update(!!drag);
  if (!(trialDrafts || drafts).size) void loadGhostLayer(lastData);
  refreshLive();
  displayPoses();
}
function displayPoses() {
  for (const group of ['elements','sources']) for (const item of lastData[group]) {
    const next = previewPosition(group,item);
    const shift = new THREE.Vector3(...place(next)).sub(new THREE.Vector3(...place(item.position)));
    for (const obj of byName.get(item.name) || []) {
      if (obj.userData.installed) continue;
      previewPose(obj,item,(trialDrafts || drafts).get(JSON.stringify([group,item.name])),new THREE.Vector3(...place(item.position)),shift,view==='schematic');
      if (obj.isCSS2DObject && view === 'schematic' && group === 'elements') {
        const elevated = Math.abs(next[2] - lastData.sources[0].position[2]) > 0.01;
        const text = elevated ? item.name+' Z '+num(next[2])+' mm' : item.name;
        if (obj.element.textContent !== text) {
          obj.element.textContent = text;
          componentLabels.invalidate();
        }
      }
    }
  }
  drawMeasures();
  refreshHighlights();
}
function restorePending(snapshot) {
  drafts.clear();
  for (const [key, value] of snapshot.drafts) drafts.set(key, value);
  select(snapshot.selection,snapshot.names);
  previewPositions();
  historyButtons();
}
function history(op) {
  if (saving || drag || $(op).disabled) return;
  const state = pendingHistory[op].at(-1);
  if (state && !state.saved) {
    pendingHistory[op].pop();
    const opposite = pendingHistory[op === 'undo' ? 'redo' : 'undo'];
    statusText('');
    if (state.measureChange) {
      opposite.push({measureChange:rulers.apply(state.measureChange)});
      drawMeasures();
      historyButtons();
      return;
    }
    if (state.groupChange) {
      opposite.push({groupChange:groups.apply(state.groupChange)});
      refreshGroups();
      return;
    }
    if (state.lockChange) {
      const {names,lock} = state.lockChange;
      opposite.push({lockChange:{names,lock:!lock}});
      return locks.apply(state.lockChange);
    }
    opposite.push(snapshotDrafts());
    restorePending(state);
  } else return saveEdit({op}, shownVersion);
}
function draftEntries() { return entriesFrom(drafts); }
function previewEntries() { return entriesFrom(trialDrafts || drafts); }
function entriesFrom(fields) {
  const entries = [];
  for (const [key,pending] of fields) {
    const [group,name] = JSON.parse(key), changes = {};
    for (const [prop,values] of Object.entries(pending)) {
      if (prop === 'wavelength_nm') { changes[prop] = wavelengths(values.join(',')); continue; }
      if (values.some(x => x === '' || !Number.isFinite(+x))) throw new Error('Check '+name+' '+prop);
      changes[prop] = values.length === 1 ? Number(values[0]) : values.map(Number);
    }
    entries.push({group,name,changes});
  }
  return entries;
}
function saveAll() {
  if (trialDrafts) return reviewTrial();
  if ($('recoverFields').open || version !== shownVersion) return;
  if (!drafts.size) return statusText(draft?.textarea.value || editing.size ? 'Save the note in its editor' : '');
  try { saveEdit({op:'save', entries:draftEntries()}, shownVersion); }
  catch (error) { statusText(error.message,true); }
}
$('saveAll').onclick = saveAll;
async function saveForClose() {
  if (trialDrafts) throw Error('Keep or discard the optimizer trial before saving.');
  if ($('partDialog').open) throw Error('Finish or cancel component placement before saving.');
  if ($('recoverFields').open || version !== shownVersion) throw Error('Review the changes to this design before saving.');
  if (saving || pendingNotes || drag) throw Error('Finish the current edit and try again.');
  const entries = draftEntries(), base = shownVersion;
  // Pinned notes refer to the current scene version. Store them before retracing.
  if (draft?.textarea.value) {
    const {note,textarea,step,version} = draft;
    await noteOp('create',{...note,text:textarea.value},{step,version,forClose:true});
    draft = null;
    $('noteForm').replaceChildren();
    updateDocumentState();
  }
  for (const [id,{revision,text}] of editing) {
    await noteOp('update',{id,revision,text},{forClose:true});
    editing.delete(id);
    renderNotes();
    updateDocumentState();
  }
  if (entries.length && (base !== shownVersion || $('recoverFields').open)) {
    throw Error('The design changed. Review your edits before saving.');
  }
  if (entries.length && !await saveEdit({op:'save',entries},base)) {
    throw Error($('status').textContent || 'Could not confirm the save. Review the design and try again.');
  }
}
function pickSelection(hit,event) {
  if (!lastData.editor || !(event.metaKey || event.ctrlKey)) return select(hit);
  selectNames(groups.toggle(selectionNames,hit.name));
}
function selectNames(names) {
  const name = names.at(-1);
  const p = name ? {name,kind:lastData.sources.some(s => s.name === name) ? 'source' : 'element'} : null;
  select(p,names);
}
const selectionState = () => ({data:lastData,names:selectionNames,
  enabled:!trialDrafts && !!lastData?.editor && !$('partDialog').open && !saving && !drag && shownVersion === version});
function refreshGroups() {
  if (!lastData) return;
  $('componentMenu').hidePopover();
  $('arrangeMenu').hidePopover();
  $('distributeMenu').hidePopover();
  if (!drag && selected?.name) select(selected,selectionNames);
  tree(lastData);
}
const groups = componentGroups({state:selectionState,remember,status:statusText,refresh:refreshGroups});
const locks = componentLocks({h,state:selectionState,remember,status:statusText,
  refresh(selectionChanged) {
    if (!lastData) return;
    loadOptimizer.selection(selectionNames);
    $('componentMenu').hidePopover();
    tree(lastData);
    if (!drag && selectionChanged) renderInspect();
  }});
const editState = () => {
  const state = selectionState();
  return {...state,view,camera,place,snapping,focusHint:drag?.focusHint,members:groups.members,isLocked:locks.isLocked,enabled:mode === 'select' && state.enabled};
};
function focusItems() {
  const data = placementScene(lastData,drafts);
  return ['elements','sources'].flatMap(group => data[group].map((item,i) => {
    const original = lastData[group][i];
    const f = item.type === 'ideal_lens' && Number(drafts.get(JSON.stringify([group,item.name]))?.focal_length?.[0]);
    return {...item,position:previewPosition(group,original),focal_offsets:f ? [-f,f] : item.focal_offsets};
  }));
}
function focusPixel(world) {
  const p = new THREE.Vector3(...place(world)).project(camera);
  return [(1+p.x)*lastWidth/2,(1-p.y)*lastHeight/2,p.z];
}
function startSlide(name) {
  if (!beginTransform()) return false;
  drag.slide = focusDrag(focusItems(),[name,...selectionNames.filter(n=>n!==name)]);
  drag.offset = [0,0,0];
  return true;
}
function snappedSlide(delta,fixed,axis,enabled) {
  const match = drag.slide.snap(delta,fixed,axis,focusPixel,enabled);
  drag.offset = match?.delta || delta;
  drag.focusHint = match ? match.a.label+' ↔ '+match.b.label+' Alt to release' : '';
  return match?.delta;
}
function drawFocalGuides() {
  const layer = $('focalGuides');
  const placement = openPicker.foci?.();
  if (placement && layer.hasAttribute('aria-hidden')) layer.removeAttribute('aria-hidden');
  if (!placement && !layer.hasAttribute('aria-hidden')) layer.setAttribute('aria-hidden','true');
  if ((!drag && !placement) || !lastData) {
    if (layer.childElementCount) layer.replaceChildren();
    return;
  }
  const {left:ox,top:oy} = stage.getBoundingClientRect();
  const labels = [...$('labels').querySelectorAll('.label')].map(node => node.getBoundingClientRect());
  labels.push($('modehint').getBoundingClientRect(),$('opticTools').getBoundingClientRect(),$('viewCluster').getBoundingClientRect());
  const {guides,match} = drag?.slide || placement || focusDrag(focusItems(),[]);
  let count = 0;
  for (const guide of guides) {
    const point = guide.moving ? guide.point.map((v,k)=>v+drag.offset[k]) : guide.point;
    const [x,y,z] = focusPixel(point);
    let node = layer.children[count++];
    if (node && (node.firstChild.tagName==='BUTTON') !== !!placement) {
      layer.replaceChildren();
      node = null;
    }
    if (!node) {
      const caption = placement ? h('button',{type:'button'}) : h('span');
      node = h('div',{class:'focus'},caption);
      if (placement) {
        caption.onclick = e => openPicker.placeFocus(node.guide,e);
        caption.onpointerenter = e => openPicker.previewFocus(node.guide,e);
        caption.onpointerleave = openPicker.clearCue;
      }
      layer.append(node);
    }
    node.guide = guide;
    node.hidden = !(x>=0 && x<=lastWidth && y>=0 && y<=lastHeight && Math.abs(z)<=1);
    if (node.hidden) continue;
    node.classList.toggle('snapped',match?.a===guide || match?.b===guide);
    node.style.transform = 'translate('+x+'px,'+y+'px) translate(-50%,-50%)';
    const label = node.firstChild;
    if (label.textContent !== guide.label) label.textContent = guide.label;
    const w = label.offsetWidth, height = label.offsetHeight;
    const left = Math.max(2,Math.min(lastWidth-w-2,x-w/2));
    // Pick a lane once per drag. Crossing another label must not make the
    // caption oscillate between opposite sides of its marker.
    const lanes = guide.moving ? [-58,38,-80,60,-36,16] : [-36,16,-58,38,-80,60];
    guide.lane ??= lanes.find(dy => y+dy>=0 && y+dy+height<=lastHeight &&
      !labels.some(r => ox+left<r.right+2 && ox+left+w>r.left-2 &&
        oy+y+dy<r.bottom+2 && oy+y+dy+height>r.top-2));
    label.style.visibility = guide.lane === undefined ? 'hidden' : '';
    if (guide.lane === undefined) continue;
    labels.push(new DOMRect(ox+left,oy+y+guide.lane,w,height));
    label.style.left = left-x+4+'px';
    label.style.top = guide.lane+4+'px';
  }
  while (layer.childElementCount>count) layer.lastChild.remove();
}
function beginTransform() {
  if (!editState().enabled) return false;
  drag = {...snapshotDrafts(), units:groups.units(selectionNames)};
  return true;
}
function finishTransform(cancel) {
  if (!drag) return;
  const {units,selection,names,drafts:prior} = drag;
  const before = {selection,names,drafts:prior};
  drag = null;
  if (!before.selection) return;
  const changed = !groups.unchanged(before.names,units);
  if (cancel || changed || locks.blocked(before.names)) restorePending(before);
  else if (JSON.stringify([...drafts]) !== JSON.stringify([...before.drafts])) remember(before);
  renderInspect();
  historyButtons();
  rayPreview.update(false);
  refreshLive();
  if (changed) statusText('Grouping changed in another window. Transform cancelled.',true);
}
const arrange = arrangement({$,h,state:editState,drafts,begin:beginTransform,startSlide,snappedSlide,
  finish:finishTransform,preview() { previewPositions(); historyButtons(); }});
function movementDirections() {
  const scene = placementScene(lastData,drafts), choices = [];
  const reference = [...scene.sources,...scene.elements].find(el => el.name === selected?.name);
  function offer(label,axis) {
    const norm = Math.hypot(...axis);
    if (Number.isFinite(norm) && norm > 0) choices.push({label,axis:axis.map(v => v/norm)});
  }
  if (reference?.axis) offer('Optical axis · '+reference.name,reference.axis);
  if (beamReference?.rays === (draftRays || lastData) && (!drafts.size || draftRays?.quality === 'full')) {
    const {rays,id,bounce,segment} = beamReference;
    const s = rays.segments[segment];
    if (s) offer('Ray '+id+' · bounce '+bounce,[0,1,2].map(i => s[i+3]-s[i]));
  }
  return choices;
}
const openDisplacement = installMovement({$,h,state:editState,arrange,status:statusText,directions:movementDirections,
  showPitch() {
    const slider = $('opticTools').querySelector('input[type=range][data-prop=adjust_pitch_deg]');
    if (!slider) return;
    slider.closest('details').open = true;
    slider.focus({preventScroll:true});
  }
});
function moveExactly() {
  if (mode !== 'select') setMode('select');
  openDisplacement();
}
$('moveExactly').onclick = moveExactly;
const startBox = boxSelection(renderer.domElement,$('selectionBox'),(area,add,{data,startView}) => {
  if (data !== lastData || view !== startView || !editState().enabled) return;
  const names = new Set(add ? selectionNames : []);
  for (const group of ['elements','sources']) for (const item of data[group]) {
    if (!byName.get(item.name)?.some(obj => obj.visible)) continue;
    const [x,y] = focusPixel(previewPosition(group,item));
    if (x >= area.left && x <= area.left+area.width && y >= area.top && y <= area.top+area.height)
      names.add(item.name);
  }
  selectNames([...names]);
});
const refreshDrag = installDrag({
  box(event,data,startView) {
    down = [event.clientX,event.clientY];
    startBox(event,{data,startView});
  },
  canvas:renderer.domElement, pick:pickAt, click:pickSelection,
  select:hit => select(hit,selectionNames.includes(hit.name) ? selectionNames : undefined),
  state:() => document.querySelector('#opticTools details[open] select[data-pick-centre]') ? {enabled:false} : editState(),
  snapDrag(position,fixed,enabled,axis,origin) {
    const match = snappedSlide(position.map((v,i)=>v-origin[i]),fixed,axis,enabled);
    if (!match) return openPicker.snapDrag(position,fixed,enabled,axis);
    openPicker.clearCue();
    return origin.map((v,i)=>v+match[i]);
  },
  start:name => arrange.startGroup() && startSlide(name),
  move(name,offset) { drag.offset = offset; arrange.moveGroup(name,offset); },
  end(cancel) { openPicker.clearCue(); finishTransform(cancel); }
});
const editAction = designKeys({
  state:() => ({...selectionState(),view,drafts,groups:groups.units(selectionNames)}),
  groupSelection:groups.group, ungroupSelection:groups.ungroup,
  save:saveEdit, saveAll, history, moveExactly, remove:removeSelection, status:statusText,
  help:() => showCommands(),
  search:() => { switchTab('scene'); $('search').focus(); $('search').select(); },
  add:() => $('add').click(), source:() => $('addSource').click()
});
function updateSelectionTools() {
  const editable = selectionNames.length > 0 && selectionNames.every(name =>
    lastData.sources.some(s => s.name === name && s.entry) || lastData.elements.some(e => e.name === name && e.entry));
  const group = $('groupSelection'), lock = $('lockSelection');
  const canGroup = editable && groups.canGroup(selectionNames);
  const ungroup = editable && !canGroup && groups.canUngroup(selectionNames);
  const unlock = editable && selectionNames.every(locks.isLocked);
  for (const [button,label,key] of [[group,ungroup ? 'Ungroup' : 'Group',ungroup ? 'Ctrl/⌘ Shift G' : 'Ctrl/⌘ G'],
    [lock,unlock ? 'Unlock' : 'Lock','L']]) {
    button.querySelector('span').textContent = label;
    button.setAttribute('aria-label',label);
    button.dataset.hint = label+' selection ('+key+')';
  }
  group.disabled = !canGroup && !ungroup;
  group.classList.toggle('on',ungroup);
  lock.classList.toggle('on',unlock);
  lock.disabled = !editable;
  $('moveExactly').disabled = !editable || selectionNames.some(locks.isLocked);
}
$('groupSelection').onclick = () => editAction(groups.canGroup(selectionNames) ? 'group' : 'ungroup');
$('lockSelection').onclick = locks.toggle;
$('arrangeMenu').addEventListener('beforetoggle', event => {
  if (event.newState !== 'open') return;
  const multiple = groups.canGroup(selectionNames);
  $('alignmentTools').hidden = !multiple;
  $('arrangeHint').hidden = multiple;
});
function removeSelection() {
  if (!selectionNames.length) return statusText('Select a component first.');
  if (saving || drag || !lastData?.editor || version !== shownVersion || $('deleteDialog').open) return;
  if (locks.blocked(selectionNames)) return;
  confirmRemoval({$,h,getJSON,data:lastData,names:[...selectionNames],notes,drafts,locks,groups,save:saveEdit,
    measurementCount:rulers.countAttached(selectionNames)});
}
function deleteButton(item) {
  return lastData.editor && item.entry ? h('button',{class:'btn danger removeComponent',
    ...(selectionNames.some(locks.isLocked) ? {disabled:''} : {}),
    text:selectionNames.length > 1 ? 'Delete selection ('+selectionNames.length+')' : 'Delete component',
    onclick:removeSelection}) : null;
}
componentMenu({$,h,stage,canvas:renderer.domElement,pick:pickAt,select,inspectSelection,editAction,locks,groups,replaceAction,
  state() {
    const state = selectionState();
    return {...state,enabled:state.enabled && !mountUI.isOpen()};
  }, moveExactly,
  frame(names) {
    const box = new THREE.Box3();
    for (const name of names) box.union(boxOf(name));
    if (!box.isEmpty()) fit(box.expandByScalar(12));
  },
  mount:() => openMounts(), profile:item => openProfile(item),
  note:item => startNote({kind:selected.kind,name:item.name,point:new THREE.Vector3(...item.position)}),
  fit:() => fit()});
$('keys').onclick = () => editAction('?');
function opticCommand(label,selector,aliases) {
  const panel = () => $('opticTools').querySelector(selector);
  return {label,aliases,enabled:() => !!panel(),run() {
    const tool = panel();
    if (!tool) return;
    if (mode !== 'select') setMode('select');
    tool.open = true;
    tool.querySelector('summary').focus({preventScroll:true});
  }};
}
const showCommands = commandPalette($, key => {
  if (['n','l','o'].includes(key)) window.parent.workspaceAction(key);
  else if (key === 'snap') $('snapBtn').click();
  else if (key === 'lock') locks.toggle();
  else editAction(key);
}, [
  {label:'Mounts',aliases:'hardware post breadboard auto-mount',enabled:() => !$('mountTools').hidden,
    run:() => openMounts()},
  opticCommand('Fine tune','details.fineAdjust','adjust knobs pitch yaw height'),
  opticCommand('Auto-target','details.autoTarget','aim align center beam'),
  ...[...document.querySelectorAll('#app [data-tab]')].map(tab => ({
    label:'Show '+tab.firstChild.textContent,
    aliases:tab.dataset.tab === 'analysis' ? 'detectors clipping throughput' : '',
    enabled:() => !tab.hidden && tab.style.display !== 'none' && !tab.disabled,
    run:() => switchTab(tab.dataset.tab)
  }))
]);
$('workspaceKeys').hidden = !window.frameElement;

function workbench(data) {
  $('selectionTools').hidden = $('mountTools').hidden = !data.editor;
  updateSelectionTools();
  $('arrange').hidden = $('distributeTools').hidden = !data.editor;
  loadOptimizer(data);
  loadBenchTolerance(data);
  analysis.load(data);
  profile.load(data);
  refreshLive(true);
  $('filename').textContent = data.file || data.mode;
  updatePickTools();
  $('addTools').hidden = $('keys').hidden = $('addMonitor').hidden = $('addSource').hidden = $('add').hidden = $('history').hidden = !data.editor;
  historyButtons();
  $('reviewCounts').onclick = openReview;
  statusText('');
  readouts.load(data, drafts.size ? 'pending' : 'saved');
}
