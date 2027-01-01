// ------------------------------------------------------------------ workbench
let saving = false, drag = null, savedEdit = null;
const drafts = new Map();
const recovery = fieldRecovery({$,h,restore:fields => {
  remember(snapshotDrafts());
  const [group,name] = JSON.parse(fields.keys().next().value);
  restorePending({drafts:fields,selection:{kind:group === 'sources' ? 'source' : 'element',name}});
}});
let trialDrafts = null;
function sceneDirty() {
  return !!(trialDrafts || drafts.size || $('partDialog').open || $('recoverFields').open);
}
function dirty() {
  return sceneDirty() || !!draft?.textarea.value || editing.size > 0;
}
const scalarLabels = {
  cylinder_deg:'Cylinder angle (°)', sound_deg:'Sound angle (°)', rf_mhz:'RF (MHz)',
  order:'Order', groove_deg:'Groove angle (°)', fast_axis_deg:'Fast axis (°)', opening:'Opening (mm)',
  transmission_axis_deg:'Transmission axis (°)', half_angle_deg:'Half-angle (°)', waist_position:'Waist position (mm)',
  rotation_deg:'Rotation (°)', yaw_deg: 'Yaw (°)', pitch_deg: 'Pitch (°)', roll_deg: 'Roll (°)', wavelength_nm: 'Wavelength (nm)',
  diameter: 'Diameter (mm)', waist_diameter: 'Waist diameter (mm)', power: 'Power', rays: 'Rays',
  divergence_deg: 'Divergence (°)', na: 'Numerical aperture', focal_length: 'Focal length (mm)',
  thickness: 'Thickness (mm)', clear_aperture: 'Clear aperture (mm)'
};
function statusText(message, error = false) {
  setIssues('Editor',error && message ? [{text:message,error:true}] : []);
  $('status').title = $('status').textContent = message;
  $('status').classList.toggle('error', error);
}
function updateRayCount() {
  if (!lastData) return;
  const button = $('rayCount');
  const count = lastData.sources.reduce((sum,src) => {
    const pending = drafts.get(JSON.stringify(['sources',src.name]));
    let lines = src.wavelength_nm;
    if (pending?.wavelength_nm) {
      try { lines = wavelengths(pending.wavelength_nm.join(',')); } catch { /* still typing */ }
    }
    return sum + Number(pending?.rays?.[0] ?? src.rays)*[lines].flat().length;
  },0);
  button.textContent = count.toLocaleString() + (count === 1 ? ' ray' : ' rays');
  button.hidden = false;
  button.disabled = saving || !lastData.editor || version !== shownVersion || lastData.editor.rays != null ||
    !lastData.sources.some(src => src.entry && src.type !== 'rays');
  button.title = lastData.editor?.rays != null ? 'Ray budget fixed by --rays' :
    button.disabled ? 'Ray count is read-only' : 'Edit ray budget';
}
$('budgetCancel').onclick = () => $('rayBudget').close();
$('rayCount').onclick = () => {
  const dialog = $('rayBudget'), fields = $('budgetFields'), data = lastData;
  fields.replaceChildren();
  const rows = data.sources.map(src => {
    const key = JSON.stringify(['sources',src.name]);
    const input = h('input',{type:'number',min:src.wave ? 200 : 1,step:1,required:'',
      value:drafts.get(key)?.rays?.[0] ?? src.rays});
    input.disabled = !src.entry || src.type === 'rays';
    fields.append(h('label',{},src.name + (input.disabled ? ' (fixed)' : ' (rays per wavelength)'),input));
    return {src,key,input};
  });
  $('budgetHint').textContent = 'Apply to preview. Save to update the scene.' +
    (data.sources.some(s => s.wave) ? ' Field sources need at least 200 rays.' : '');
  dialog.querySelector('form').onsubmit = event => {
    event.preventDefault();
    dialog.close();
    if (data !== lastData || $('rayCount').disabled) return;
    const changed = rows.filter(({input}) => !input.disabled && input.value !== input.defaultValue);
    if (!changed.length) return;
    remember(snapshotDrafts());
    for (const {src,key,input} of changed) {
      const pending = {...drafts.get(key)};
      if (input.valueAsNumber === src.rays) delete pending.rays;
      else pending.rays = [String(input.valueAsNumber)];
      if (Object.keys(pending).length) drafts.set(key,pending);
      else drafts.delete(key);
    }
    if (selected?.kind === 'source') renderInspect();
    historyButtons();
    previewPositions();
  };
  dialog.showModal();
  rows.find(row => !row.input.disabled).input.select();
};
function historyLabel(op, next, saved, drafts) {
  const verb = op === 'undo' ? 'Undo' : 'Redo';
  const scope = names => {
    const unique = [...new Set(names)];
    return unique.length > 3 ? unique.length+' components' : unique.join(', ');
  };
  if (!next || next.saved) {
    const action = saved ? saved.action+' '+scope(saved.names) : 'saved edit';
    return verb+' '+action.trim()+' (writes scene file)';
  }
  if (next.lockChange) return verb+' lock change for '+scope(next.lockChange.names)+' (local)';
  if (next.measureChange) return verb+' measurement change (local)';
  if (next.groupChange) return verb+' grouping change for '+
    scope([...next.groupChange.before,...next.groupChange.after].flat())+' (local)';
  const keys = new Set([...drafts.keys(),...next.drafts.keys()]);
  const changed = [...keys].filter(k => JSON.stringify(drafts.get(k)) !== JSON.stringify(next.drafts.get(k)));
  return verb+' draft changes'+(changed.length ? ' to '+scope(changed.map(k=>JSON.parse(k)[1])) : '');
}
function historyButtons() {
  loadOptimizer.draftChanged();
  updateRayCount();
  if (!drag && !saving) recovery.save(lastData,drafts);
  for (const row of document.querySelectorAll('.tree-i')) {
    row.classList.toggle('dirty', drafts.has(JSON.stringify([row.dataset.group, row.dataset.name])));
  }
  for (const op of ['undo','redo']) {
    const next = pendingHistory[op].at(-1);
    const available = next ? !next.saved || lastData?.editor?.[op] :
      !drafts.size && lastData?.editor?.[op] && !(op === 'redo' && pendingHistory.blockRedo);
    $(op).disabled = saving || !!trialDrafts || !available;
    const label = available ? historyLabel(op,next,lastData?.editor?.[op+'_scope'],drafts) : op === 'undo' ? 'Undo' : 'Redo';
    $(op).setAttribute('aria-label',label);
    $(op).dataset.hint = label+(op === 'undo' ? ' (Ctrl/Cmd Z)' : ' (Ctrl/Cmd Shift Z)');
    $('commandList').querySelector('[data-command="'+(op === 'undo' ? 'z' : 'y')+'"]').firstChild.textContent = label+' ';
  }
  $('reviewTrial').hidden = !trialDrafts;
  $('saveAll').dataset.hint = trialDrafts ? 'Keep or discard the optimizer trial first' : 'Save all drafts and trace (Ctrl/Cmd S)';
  $('saveAll').disabled = !!trialDrafts || saving || !drafts.size || version !== shownVersion;
  updateDocumentState();
}
function updateDocumentState() {
  const state = $('docState');
  state.textContent = saving ? 'Tracing…' : $('recoverFields').open ? 'Review edits' :
    trialDrafts ? 'Optimizer trial' : $('partDialog').open ? 'Placing part' : drafts.size ? 'Preview '+drafts.size+' unsaved' :
    draft?.textarea.value || editing.size ? 'Unsaved note' : lastData?.editor ? 'Saved' : 'Trace';
  state.classList.toggle('dirty', dirty());
}
for (const dialog of [$('partDialog'),$('recoverFields')]) {
  new MutationObserver(updateDocumentState).observe(dialog,{attributes:true,attributeFilter:['open']});
}
document.addEventListener('input', e => {
  if (e.target.matches('textarea')) updateDocumentState();
});
function reviewTrial() {
  switchTab('optimizer');
  statusText('Keep or discard the optimizer trial before editing or saving.');
}
$('reviewTrial').onclick = reviewTrial;
async function saveEdit(request, base, keepOpen = false) {
  if (trialDrafts) return reviewTrial();
  if (saving || drag) return;
  saving = true;
  $('app').inert = true;
  historyButtons();
  statusText('');
  try {
    const result = await getJSON('./api/edit?defer_collisions=1&version=' + encodeURIComponent(base), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request)
    });
    savedEdit = {version:result.version};
    if (request.op === 'delete') {
      recordDeletion(request.names);
      select(null);
    } else if ((request.op === 'paste' && request.items) || request.op === 'replace' || request.op === 'add') {
      remember({saved:true, groupChange:request.op === 'paste' ? groups.add(request.groups || []) : undefined});
      pendingHistory.blockRedo = false;
    } else if (['undo','redo'].includes(request.op)) {
      const opposite = request.op === 'undo' ? 'redo' : 'undo';
      const entry = pendingHistory[request.op].pop() ?? {saved:true};
      if (entry.groupChange) entry.groupChange = groups.apply(entry.groupChange);
      pendingHistory[opposite].push(entry);
    } else {
      if (request.op === 'save' || (request.op === 'mounts' && request.entries)) drafts.clear();
      if (request.op === 'edit') drafts.delete(JSON.stringify([request.group, request.name]));
      recordSave();
    }
    await poll(true);
    if (shownVersion !== result.version) return;
    if (request.op === 'replace') {
      $('partDialog').close();
      select({kind:'element',name:request.name});
    } else if (!keepOpen && ['add','mount','paste'].includes(request.op)) {
      $('partDialog').close();
      const items = request.op === 'paste' ? request.items : null;
      const first = items?.[0] || request;
      select({kind:first.group === 'sources' ? 'source' : 'element', name:first.name},items?.map(item => item.name));
      fit();
      if (request.type === 'monitor') openProfile(selectedOptic());
    }
    statusText(request.op === 'undo' ? 'Edit undone' : request.op === 'redo' ? 'Edit restored' : '');
    return true;
  } catch (error) {
    if (request.op === 'mounts' || request.op === 'delete') throw error;
    if ($('partDialog').open) $('partError').textContent = error.message;
    statusText(error.message, true);
  } finally {
    $('app').inert = false;
    saving = false;
    historyButtons();
  }
}
for (const op of ['undo', 'redo']) $(op).onclick = () => history(op);
addEventListener('beforeunload', e => {
  if (!reloading && (dirty() || saving)) { e.preventDefault(); e.returnValue = true; }
});
const openPicker = picker({$, h, setIssues, getJSON, wavelengths, scene, canvas:renderer.domElement,
  focalGuides:() => focusDrag(focusItems(),[]).guides,
  bench:() => ({camera, view, place, selected, names:selectionNames, snapping, rays:draftRays || lastData,
    diagram:rayGroup.children.find(line => line.userData.rows), rayLines, rayIndex}),
  plane:() => planeAt(placementScene(draftRays || lastData,drafts),selected),
  data:() => placementScene(lastData,drafts), save:saveEdit, status:statusText,
  unsavedReference(name) {
    if (name === null) return drafts.size > 0;
    return ['sources','elements'].some(group => {
      const pending = drafts.get(JSON.stringify([group,name]));
      return pending && (pending.position || pending.axis || pending.yaw_deg || pending.pitch_deg);
    });
  },
  canReplace:item => {
    if (locks.blocked([item.name])) return false;
    const pending = drafts.get(JSON.stringify(['elements',item.name]));
    if (Object.keys(pending || {}).some(key => !['position','axis','yaw_deg','pitch_deg'].includes(key))) {
      statusText('Save or reset changes to the optical properties of '+item.name+' before replacing it.',true);
      return false;
    }
    return true;
  }});
function replaceAction(item) {
  if (!lastData.editor || !item.entry || !['lens','mirror','detector','filter','beamsplitter','waveplate','prism',
    'grating','block','faraday_rotator','polarizer'].includes(item.type)) return null;
  return () => openPicker('replace',item);
}
function selectedOptic() { return lastData?.elements.find(el => el.name === selected?.name); }
$('add').onclick = () => openPicker('optic', selectedOptic());
$('addMonitor').onclick = () => openPicker('monitor', selectedOptic());
$('addSource').onclick = () => openPicker('source', selectedOptic());
function properties(item, group) {
  const entry = item.entry;
  if (!lastData.editor || version !== shownVersion || !entry) return null;
  const name = item.name, key = JSON.stringify([group, name]);
  const form = h('form', {id:'editor'});
  const controls = new Map();
  function field(prop, caption, external = false) {
    const angle = !entry.axis && ['yaw_deg','pitch_deg'].includes(prop) && ('yaw_deg' in entry || 'pitch_deg' in entry);
    const original = entry[prop] ?? item.defaults?.[prop] ?? (angle ? 0 : undefined);
    if (prop === 'wavelength_nm' && original != null) {
      const input = h('input',{type:'text',required:'',value:[original].flat().join(', '),
        'aria-label':caption,'data-prop':prop,style:'width:100%;box-sizing:border-box'});
      controls.set(prop,[input]);
      const saved = drafts.get(key)?.[prop];
      if (saved) input.value = saved.join(', ');
      form.append(h('label',{},'Wavelengths (nm)',input),
        h('div',{class:'meta',text:'One value or a list, e.g. 488, 532, 640. Equal power per wavelength.'}));
      return;
    }
    const vector = Array.isArray(original);
    const values = vector ? original : [original];
    if (!values.every(Number.isFinite) || (vector && values.length !== (prop === 'size' ? 2 : 3))) return;
    const inputs = values.map((value, i) => h('input', {
      type:'number', required:'', step: ['rays','order'].includes(prop) ? 1 : 'any', value,
      'aria-label': caption + (vector ? ' ' + 'XYZ'[i] : ''), 'data-prop':prop
    }));
    const unit = caption.match(/\(([^)]+)\)$/)?.[1] || '';
    controls.set(prop, inputs);
    const saved = drafts.get(key)?.[prop];
    if (saved) inputs.forEach((input,i) => input.value = saved[i]);
    if (external) return inputs[0];
    const label = unit ? caption.slice(0,-unit.length-3) : caption;
    if (vector) form.append(h('h2', {text:label}));
    form.append(h('div', {class:prop in (item.defaults || {}) ? 'field implicit' : 'field'}, inputs.map((input,i) =>
      numericField(h,input,vector ? 'XYZ'[i] : label,unit,() => remember(snapshotDrafts()),() => {
        update();
        previewPositions();
      }))));
  }
  field('position', item.stack ? 'Installation position (mm)' : 'Position (mm)');
  const poseFields = ['yaw_deg','pitch_deg','roll_deg'];
  field('axis', item.type === 'mirror' ? 'Surface normal' : 'Axis vector');
  const beforePose = form.childElementCount;
  for (const prop of poseFields) field(prop,scalarLabels[prop]);
  if (!entry.axis && form.children[beforePose]) form.children[beforePose].before(h('h2',{text:'Orientation'}));
  const beforeOptics = form.childElementCount;
  if (item.type === 'monitor') field('size', 'Aperture (mm)');
  for (const [prop, caption] of Object.entries(scalarLabels)) {
    if (poseFields.includes(prop)) continue;
    if (prop !== 'rays' || lastData.editor.rays == null) field(prop, caption);
  }
  form.children[beforeOptics]?.before(h('h2',{text:group === 'sources' ? 'Source settings' :
    ['monitor','detector'].includes(item.type) ? 'Measurement settings' : 'Optical properties'}));
  if (!controls.size) return null;
  let tools;
  if (group === 'elements' && selectionNames.length === 1 && !locks.isLocked(name)) {
    tools = alignmentTools({h,item,
      field:(prop,label) => field(prop,label,true),
      async solve(request) {
        const base = shownVersion, entries = draftEntries();
        const result = await getJSON('./api/align?version='+encodeURIComponent(base),{
          method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...request,entries})});
        if (!form.isConnected || base !== shownVersion || JSON.stringify(entries)!==JSON.stringify(draftEntries()))
          throw Error('The bench changed. Select the ray again.');
        return result;
      },
      state:() => !drafts.size ? lastData : draftRays?.quality === 'full' ? draftRays : null,
      position:el => previewPosition('elements',el),
      apply(changes) {
        if (locks.blocked([name]) || version !== shownVersion) throw Error('Check the selection and lock state.');
        if (Object.keys(changes).some(prop => !controls.has(prop))) throw Error('This pose is not editable.');
        const candidate = {...drafts.get(key)};
        for (const [prop,value] of Object.entries(changes)) candidate[prop] = [value].flat();
        const issue = mountPitchError(item,candidate);
        if (issue) throw Error(issue);
        remember(snapshotDrafts());
        for (const [prop,value] of Object.entries(changes)) {
          controls.get(prop).forEach((input,i) => input.value = [value].flat()[i]);
        }
        update();
        previewPositions();
      }});
    $('opticTools').append(tools);
  }
  const reset = h('button', {class:'btn', text:'Reset', type:'button', onclick:() => { remember(snapshotDrafts()); form.reset(); update(); previewPositions(); }});
  const hint = h('div', {class:'meta'});
  form.append(h('div', {class:'row'}, reset, hint));
  function update() {
    // Multi-selection and locked parts have no viewer sliders. Keep draft
    // adjustments that are outside this form when changing the selection.
    const pending = {...drafts.get(key)};
    for (const [prop, inputs] of controls) {
      for (const input of inputs) input.classList.toggle('changed', input.value !== input.defaultValue);
      if (inputs.some(i => i.value !== i.defaultValue)) pending[prop] = inputs.map(i => i.value);
      else delete pending[prop];
    }
    const issue = mountPitchError(item,pending);
    if (issue && ['pitch_deg','axis','adjust_pitch_deg'].some(prop => pending[prop] || drafts.get(key)?.[prop])) {
      // Keep the last valid draft, including any unrelated unsaved edits.
      for (const prop of ['pitch_deg','axis','adjust_pitch_deg']) {
        controls.get(prop)?.forEach((input,i) => {
          input.value = drafts.get(key)?.[prop]?.[i] ?? input.defaultValue;
          input.classList.toggle('changed',input.value !== input.defaultValue);
        });
      }
      tools?.sync(pitchBounds(item,drafts.get(key)));
      hint.textContent = issue;
      statusText(issue);
      return;
    }
    tools?.sync(pitchBounds(item,pending));
    const dirty = Object.keys(pending).length > 0;
    form.classList.toggle('hasDraft',dirty);
    if (dirty) drafts.set(key, pending); else drafts.delete(key);
    historyButtons();
    reset.disabled = !form.querySelector('input.changed');
    hint.textContent = dirty ? 'Draft · Ctrl/⌘ S saves all edits' : 'Drag labels to adjust · Alt for fine steps';
  }
  // Keep live previews per keystroke, but undo the complete field edit.
  let typing;
  form.addEventListener('focusout', () => { typing = null; });
  form.oninput = event => {
    if (!drag && (typing?.input !== event.target || typing.before !== pendingHistory.undo.at(-1))) {
      const before = snapshotDrafts();
      remember(before);
      typing = {input:event.target,before};
    }
    update();
    previewPositions();
  };
  if (tools) {
    tools.oninput = event => {
      if (event.target.dataset.prop) form.oninput(event);
    };
    tools.onchange = tools.onfocusout = () => { typing = null; };
  }
  form.onkeydown = e => {
    if (e.key === 'Escape') reset.click();
    if (e.key === 'Enter' && e.target.matches('input')) {
      e.preventDefault();
      if (!e.isComposing && e.target.reportValidity()) e.target.blur();
    }
  };
  form.onsubmit = e => e.preventDefault();
  update();
  if (locks.isLocked(name)) {
    form.classList.add('locked');
    for (const control of form.elements) control.disabled = true;
    hint.textContent = 'Locked Press L to unlock';
  }
  return form;
}
