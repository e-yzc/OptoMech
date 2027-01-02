function measurementTools(el) {
  const buttons = h('div',{class:'row propertyActions'},
    h('button',{class:'btn primary',text:'Beam profile',onclick:() => openProfile(el)}),
    h('button',{class:'btn',text:'Throughput',onclick:() => switchTab('analysis')}),
    lastData.editor ? h('button',{class:'btn',text:'Use as optimization target',onclick:() => useOptimizationTarget(el.name)}) : null);
  if (el.type === 'monitor' && lastData.editor && el.entry) {
    const choose = h('select',{id:'monitorDirection','aria-label':'Monitor direction'},
      ['forward','backward','both'].map(dir => h('option',{value:dir,text:dir})));
    choose.value = el.entry.direction || 'both';
    choose.onchange = async () => {
      choose.disabled = true;
      await saveEdit({op:'direction',name:el.name,direction:choose.value},shownVersion);
      choose.disabled = false;
      choose.value = el.entry.direction || 'both';
    };
    buttons.append(h('label',{class:'meta'}, 'Record ', choose, ' · Saves immediately'));
  }
  return h('div',{},h('div',{id:'livePower','data-name':el.name},h('div',{class:'meta',text:'Updating…'})),buttons);
}

async function renderInspect() {
  updateSelectionTools();
  $('opticTools').replaceChildren();
  let box = $('inspect');
  const scope = JSON.stringify(selectionNames);
  const previous = box.querySelector('.individualProperties[open]');
  const keepOpen = previous?.dataset.scope === scope;
  box.replaceChildren();
  const data = lastData;
  if (!selected || !data) { box.append(h('p', { class: 'meta', text: 'Click an element, a source, a ray or a detector card to inspect it. Hover highlights.' })); return; }
  if (selected.kind === 'ray') return renderRay(box, selected);
  const el = data.elements.find(e => e.name === selected.name);
  const src = data.sources.find(s => s.name === selected.name);
  const r = data.report;
  const cages = Object.entries(r.mechanics?.cages || {});
  const fixture = cages.find(([name]) => name === selected.name);
  if (fixture) {
    const [name, cage] = fixture;
    const pieces = data.shapes.filter(s => s.owner === name);
    box.append(h('h1', { text: name }), h('div', { class: 'meta', text: 'Vertical cage custom fixture' }),
      dl([['centre (mm)', cage.center_mm], ['bolt hole (mm)', cage.bolt_hole_mm],
          ['base (mm)', pieces.find(s => s.role === 'cage_base')?.size],
          ['rods', pieces.filter(s => s.role === 'cage_rod').length]]),
      ...section('Mounted optics', ...cage.members.map(member => {
        const optic = data.elements.find(e => e.name === member);
        return h('button', { class: 'btn', text: member + ' z = ' + fmt(optic.position[2], 1) + ' mm',
          onclick: () => select({ kind: 'element', name: member }) });
      })));
    return;
  }
  const support = cages.find(([, cage]) => cage.members.includes(selected.name));
  const multiple = data.editor && selectionNames.length > 1;
  if (multiple && (el || src)) {
    const individual = individualProperties(el || src,scope,keepOpen || !!selected.role);
    box.append(selectionProperties(el || src),individual);
    individual.ontoggle = () => {
      if (individual.open && individual.isConnected && !keepOpen && !selected?.role)
        individual.scrollIntoView({block:'start'});
    };
    box = individual;
  }
  const addNote = h('button', { class: 'btn', text: 'Pin a note here', onclick: () => {
    const p = new THREE.Vector3(...(el || src).position);
    startNote({ kind: el ? 'element' : 'source', name: selected.name, point: p.add(new THREE.Vector3(0, 0, el ? el.diameter / 2 + 8 : 10)) });
  } });
  if (src) {
    box.append(h('div',{class:'componentProperties'},componentHeading(src), properties(src, 'sources'),
      data.editor && src.entry && src.type === 'collimated' ? h('div',{class:'row propertyActions'},
        h('button', {id:'fieldToggle',class:'btn',
          text:src.entry.diffraction ? 'Disable diffraction' : 'Enable diffraction & interference',
          onclick:() => saveEdit({op:'diffraction',name:src.name,diffraction:!src.entry.diffraction},shownVersion)}),
        h('span',{class:'meta',text:'Saves immediately'})) : null),
      ...section('Source · saved', dl([['position', src.position], ['axis', src.axis], [Array.isArray(src.wavelength_nm) ? 'rays per wavelength' : 'rays', src.rays], ['ray ids', `${src.first_ray} – ${src.first_ray + src.rays*[src.wavelength_nm].flat().length - 1}`], ['power', src.power], ['diameter', src.diameter], ['field traced', src.wave]])),
      ...section('Chief ray · saved', chiefBlock(r.chief_rays[src.name])),
      ...section('Diagnostics · saved', h('div',{id:'itemDiagnostics'},diagBlock(src.diagnostics))),
      ...section('Notes', notesFor(n => n.anchor && n.anchor.element === src.name), addNote),
      ...section('YAML · saved',entryBlock(src.entry)));
    if (!multiple && data.editor && src.entry) box.append(deleteButton(src));
    return;
  }
  if (!el) { box.append(h('p', { class: 'miss', text: `'${selected.name}' is not in this scene any more.` })); return; }
  const stat = r.elements[el.name] || {};
  const blocked = (r.blocked || []).filter(b => b.element === el.name);
  const coll = (r.collisions || []).filter(c => c.a.element === el.name || c.b.element === el.name);
  const replace = replaceAction(el);
  box.append(h('div',{class:'componentProperties'},componentHeading(el),properties(el,'elements'),
    h('div',{class:'row propertyActions'},
      data.editor && el.entry && !support && mountSelection().includes(el.name) ? h('button', {
        class:'btn',text:'Edit mount',onclick:() => openMounts([el.name])}) : null,
      replace ? h('button',{class:'btn',text:'Replace…',disabled:locks.isLocked(el.name) ? '' : null,onclick:replace}) : null),
    el.stack ? h('p',{id:'mountSummary',class:'meta',text:mountSummary(el)}) : null),
    ...section('Mount stack · saved', support ? h('button', { class: 'btn', text: 'Vertical cage ' + support[0],
      onclick: () => select({ kind: 'element', name: support[0] }) }) : stackBlock(el.stack)),
    h('div',{class:'propertyReadings'},
      h('div',{id:'liveElement','data-name':el.name},h('div',{class:'meta',text:'Updating…'})),
      ['monitor','detector'].includes(el.type) ? measurementTools(el) : null),
    ...section('Prescription · saved', dl([['position', el.position], ['axis', el.axis.map(v => +v.toFixed(6))], ['yaw', `${num(el.yaw_deg)}°`], ['pitch', `${num(el.pitch_deg)}°`],
      ['flip', el.entry ? !!el.entry.flip : undefined], ['diameter', el.diameter], ['clear aperture', el.clear_aperture],
      ...Object.entries(el.polarization || {}).map(([k, v]) => [k.replace(/_/g, ' '), v])]),surfacesBlock(el.surfaces)),
    ...section('Trace · saved', dl([['rays hit', stat.rays_hit], ['rays clipped', stat.rays_clipped]]),
      blocked.length ? h('div', {}, blocked.map(b => h('div', { class: 'diag', text: `${b.what || b.role + ' ' + b.part}: stopped ${b.rays} rays, power ${num(b.power, 4)}` }))) : null,
      h('div', {id:'itemCollisions'}, collisionRows(coll))),
    ...(el.type === 'detector' || el.type === 'monitor' ? section('Detector · saved', detectorBlock(el.name, r.detectors[el.name], el)) : []),
    ...section('Diagnostics · saved', h('div',{id:'itemDiagnostics'},diagBlock(el.diagnostics))),
    ...section('Notes', notesFor(n => n.anchor && n.anchor.element === el.name), addNote),
    ...section('Catalog record', recordBlock(el.record)),
    ...section('YAML · saved',entryBlock(el.entry)));
  if (!multiple && data.editor && el.entry) box.append(deleteButton(el));
  readouts.inspect(el.name);
  if ($('livePower')) refreshLive(true);
}
function collisionRows(collisions) {
  return collisions.map(c => h('div', { class: 'diag', text: `collision: ${c.a.element} ${c.a.role} × ${c.b.element} ${c.b.role}` + (c.depth_mm ? ` (${num(c.depth_mm)} mm)` : '') }));
}
function componentHeading(item) {
  const editable = lastData.editor && item.entry;
  const caption = [item.type,item.part,selected.role].filter(Boolean).join(' · ');
  return h('div',{class:'row componentHeading'},
    h('div',{},h('h1',{},item.name,h('span',{class:'propertyDraft',text:'Draft'})),
      h('div',{class:'meta',text:caption})),
    editable && selectionNames.length === 1 ? locks.actionButton() : null);
}
function selectionProperties(item) {
  const names = selectionNames;
  const members = groups.members(item.name);
  const group = names.length === members.length ? groups.list().indexOf(members)+1 : 0;
  const mounts = mountSelection();
  const locked = names.some(locks.isLocked);
  const controls = h('div',{class:'row propertyActions'},
    h('button',{class:'btn',text:'Move…',onclick:moveExactly,disabled:locked ? '' : null}),
    h('button',{class:'btn',text:'Rotate…',onclick:() => $('arrange').click(),disabled:locked ? '' : null}),
    h('button',{class:'btn',text:group ? 'Ungroup' : 'Group',onclick:() => $('groupSelection').click(),
      disabled:$('groupSelection').disabled ? '' : null}),
    mounts.length ? h('button',{class:'btn',text:'Edit mounts ('+mounts.length+')',onclick:() => openMounts(mounts)}) : null);
  const inputs = [...'XYZ'].map(axis => h('input',{type:'number',step:'any',required:'',value:0,
    'aria-label':'Offset selection '+axis+' (mm)',disabled:locked ? '' : null}));
  const offsets = h('form',{class:'selectionOffsets'},
    h('strong',{text:'Relative displacement (mm)'}),
    inputs.map((input,i) => h('label',{},'Δ'+'XYZ'[i],input)),
    h('button',{class:'btn primary',type:'submit',text:'Apply',disabled:locked ? '' : null}));
  offsets.onsubmit = e => {
    e.preventDefault();
    if (!offsets.isConnected || names !== selectionNames) return;
    if (arrange.translate(inputs.map(input => input.valueAsNumber))) offsets.reset();
    else statusText('Check that all selected components have editable positions.',true);
  };
  return h('div',{class:'selectionProperties'},
    h('div',{class:'row componentHeading'},
      h('h1',{text:(group ? 'Group '+group+' · ' : '')+names.length+' selected'}),locks.actionButton()),
    h('div',{class:'meta selectionMembers',text:names.join(', ')}),controls,offsets,
    locked ? h('div',{class:'meta',text:'Unlock all selected components to move them.'}) : null,
    deleteButton(item));
}
function individualProperties(item,scope,open) {
  const choose = h('select',{id:'inspectMember','aria-label':'Edit one selected component'},
    selectionNames.map(name => h('option',{text:name,value:name})));
  choose.value = item.name;
  choose.onchange = () => {
    const name = choose.value;
    select({kind:lastData.sources.some(s => s.name === name) ? 'source' : 'element',name},selectionNames);
    $('inspectMember')?.focus({preventScroll:true});
  };
  // Keep the editor mounted even while collapsed. Canvas drags access its
  // position inputs and translate the other selected assemblies by that delta.
  return h('details',{class:'individualProperties','data-scope':scope,open:open ? '' : null},
    h('summary',{text:'Edit individual component'}),
    h('label',{class:'memberPicker'},'Edit only',choose));
}
function chiefBlock(chief) {
  if (!chief || !chief.length) return h('p', { class: 'meta', text: '—' });
  const t = h('table', { class: 'small' }, h('tr', {}, h('th', { text: '#' }), h('th', { text: 'hits' }), h('th', { class: 'n', text: 'length mm' })));
  for (const c of chief) t.append(h('tr', {}, h('td', { text: c.bounce }), h('td', { text: c.hits || c.stopped_by || 'escapes' }), h('td', { class: 'n', text: num(c.length_mm) })));
  return t;
}
let rayRequest = 0;
async function renderRay(box, sel) {
  box.append(h('h1', { text: `Ray ${sel.id}` }), h('div', { class: 'meta', text: 'loading its path…' }));
  // What is fetched here is of the scene version shown now: a reply that comes back after the scene or step changed is
  // dropped (the redraw for the new version asks again), and the ghost segments are kept per version. The version is
  // the one drawn (a scene error keeps the last good one drawn), which the server answers from or refuses.
  const v = shownVersion;
  sel.ghosts = null;
  refreshHighlights();
  let p;
  const draft = draftRays;
  const request = ++rayRequest;
  const current = () => request === rayRequest && selected === sel && v === shownVersion && draft === draftRays;
  const ghosts = $('ghostRays').checked && view !== 'schematic' &&
    (draft ? !draft.ghosts_deferred : !!lastData.report.ghost_order || lastData.ghostLayer === 'ready');
  try {
    if (draft) {
      p = await getJSON('./api/preview?'+stepQ().slice(1), {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({entries:previewEntries(),ray_quality:'full',ray_id:sel.id,ghosts})});
    } else p = await getJSON(`./api/ray?id=${sel.id}${stepQ()}${ghosts ? '&ghosts=1' : ''}`);
  } catch (e) {
    if (current()) box.replaceChildren(h('p', { class:'miss', text:e.message }));
    return;
  }
  if (!current()) return;
  sel.ghosts = p.ghosts || [];
  refreshHighlights();
  box.replaceChildren(h('h1', { text: `Ray ${p.ray}${p.chief ? ' (chief)' : ''}` }),
    h('div', { class: 'row' }, h('span', { class: 'pill', text: p.source }), h('span', { class: 'pill ' + (p.status === 'arriving' ? 'ok' : p.status === 'stopped' || p.status === 'clipped' ? 'bad' : ''), text: p.status === 'mixed' ? p.fates.join(' + ') : p.status }),
      p.diffracted ? h('span', { class: 'pill', text: 'diffracted' }) : null, p.ghost_segments ? h('span', { class: 'pill', text: `${p.ghost_segments} ghost segments` }) : null));
  if (lastData.editor) box.append(h('button',{class:'btn',text:'Place monitor at picked point',onclick:() => $('addMonitor').click()}));
  const segPol = p.segments.some(s => s.field);
  const cx2 = c => `${num(c[0], 3)}${c[1] < 0 ? '−' : '+'}${num(Math.abs(c[1]), 3)}i`;
  const t = h('table', { class: 'small' }, h('tr', {}, ...['#', 'ends at', 'medium (n)', 'length', 'n·L', 'OPL at end', 'power', ...(segPol ? ['E (x, y, z)', 'S1 S2 S3 / S0'] : [])].map((x, i) => h('th', { class: i > 2 ? 'n' : '', text: x }))));
  const matches = s => s.bounce === (sel.bounce ?? 0) && s.branch === (sel.branch ?? null);
  for (const s of p.segments) {
    const where = (s.ends === 'blocked' ? `blocked: ${s.blocked_by}` : s.ends === 'escaped' ? 'escapes' : `${s.surface} ${s.ends}`)
      + (s.clipped_by ? ` (passed outside ${s.clipped_by})` : '') + (s.added_opl_mm ? ` (+${num(s.added_opl_mm, 6)} mm at its start)` : '');
    t.append(h('tr', { class: matches(s) ? 'click sel' : 'click', onclick: () => {
      sel.bounce = s.bounce; sel.branch = s.branch; sel.t = 0.5;
      t.querySelectorAll('tr.click').forEach((row, i) => row.classList.toggle('sel', matches(p.segments[i])));
    } }, h('td', { text: s.bounce }), h('td', { text: where }),
      h('td', { text: s.medium ? `${s.medium} (${num(s.index, 6)})` : `n ${num(s.index, 6)}` }),
      h('td', { class: 'n', text: num(s.length_mm) }), h('td', { class: 'n', text: num(s.opl_mm) }),
      h('td', { class: 'n', text: num(s.path_opl_mm, 7) }), h('td', { class: 'n', text: num(s.power, 4) }),
      ...(segPol ? [h('td', { class: 'n', text: s.field ? s.field.map(cx2).join(', ') : '—' }), h('td', { class: 'n', text: s.stokes ? s.stokes.map(v => num(v, 3)).join(' ') : '—' })] : [])));
  }
  box.append(...section('Path, segment by segment', t,
    h('p', { class: 'meta', text: `As the tracer recorded each piece: the index of the medium it crossed, n·L along it, the optical path the ray carries at its end (what a detector there records; a split ray's branches share its id, rows of the same # are branches; what an ideal lens or a phase surface adds is shown at the piece after it), the power it carries, and an aperture it passed just outside of.` + (segPol ? ' E is the field along the piece in world x, y, z (unit: its power is apart); the Stokes vector is over S0 in horizontal (in the table plane, across the ray) and vertical.' : '') })));
  if (p.arrivals.length) {
    const pol = p.arrivals.some(x => x.jones);
    const cols = ['detector', 'x mm', 'y mm', 'power', 'OPL mm', ...(pol ? ['Jones (Ex, Ey)', 'S1 S2 S3 / S0'] : [])];
    const a = h('table', { class: 'small' }, h('tr', {}, ...cols.map((x, i) => h('th', { class: i ? 'n' : '', text: x }))));
    const cx = c => `${num(c[0], 4)}${c[1] < 0 ? '−' : '+'}${num(Math.abs(c[1]), 4)}i`;
    for (const x of p.arrivals) a.append(h('tr', {}, h('td', { text: x.detector + (x.pol_copy ? ' (copy y)' : '') }), h('td', { class: 'n', text: num(x.x_mm) }), h('td', { class: 'n', text: num(x.y_mm) }), h('td', { class: 'n', text: num(x.power, 4) }), h('td', { class: 'n', text: num(x.opl_mm, 8) }),
      ...(pol ? [h('td', { class: 'n', text: x.jones ? x.jones.map(cx).join(', ') : '—' }), h('td', { class: 'n', text: x.stokes ? x.stokes.map(v => num(v, 4)).join(' ') : '—' })] : [])));
    box.append(...section('Arrives', a, pol ? h('p', { class: 'meta', text: 'The shortest rotation that aligns the ray with the detector axis (+z forward, −z backward) carries its field into local x and y. Stokes values are divided by S0 (S3 +1 is right circular). An unpolarized source is traced as two copies along its x and y, each with half the power. The y copy is marked.' }) : null));
  }
  box.append(...section('Notes', notesFor(n => n.anchor && n.anchor.ray && (n.ray_now ?? n.anchor.ray.id) === p.ray),
    draft ? h('p',{class:'meta',text:'Save the draft before pinning a ray note.'}) :
    view === 'schematic' ? h('p', { class: 'meta', text: 'Switch to a physical view to pin a ray note.' })
    : h('button', { class: 'btn', text: 'Pin a note on this ray', onclick: () => {
      const s = p.segments.find(matches);
      if (!s || selected !== sel || v !== shownVersion) { alert('Pick a segment in the current ray path first.'); return; }
      const t = sel.t ?? 0.5;
      startNote({ kind: 'ray', id: p.ray, bounce: s.bounce, branch: s.branch, t,
        point: new THREE.Vector3(...s.from_mm).lerp(new THREE.Vector3(...s.to_mm), t) });
    } })));
}

// ------------------------------------------------------------------ measuring
let pending = [];
let measures = [];
const rulers = dimensions({remember,status:statusText,refresh() {
  drawMeasures();
  if (lastData?.editor) historyButtons();
}});
// All picks stored by a tool are in world mm. Schematic symbols have no physical surface to pick.
function physicalPick(p, snap) {
  if (!lastData) return null;
  if (view === 'schematic' || snap) {
    for (const group of ['elements','sources']) {
      const item = p.name && lastData[group].find(e => e.name === p.name);
      if (item) return { ...p, centre:group, point: new THREE.Vector3(...previewPosition(group,item)) };
    }
    if (view === 'schematic') return null;
  }
  return p;
}
function measurePick(hit, snap = snapping, fixed = false) {
  const p = physicalPick(hit, snap && !fixed);
  if (!p) return;
  const what = p.kind === 'ray' ? `ray ${p.id}` : p.name || (p.kind === 'table' ? 'table' : 'point');
  let anchor = {point:p.point.toArray(),what};
  if (p.centre) anchor = {group:p.centre,name:p.name};
  else if (!fixed && p.kind === 'ray') {
    const rays = draftRays || lastData;
    anchor.ray = {segment:p.segment,path:rays.segments[p.segment],info:rays.seg_info[p.segment]};
  } else if (!fixed && (p.kind === 'element' || p.role)) {
    anchor = surfaceAnchor(p,lastData,previewPosition,drafts,proposal || draftRays?.hardware) || anchor;
  }
  pending.push(anchor);
  if (pending.length < pointCount[mode]) { updateModeHint(); return drawMeasures(); }
  const anchors = pending;
  pending = [];
  updateModeHint();
  rulers.add(mode,anchors);
}
function reading({id,kind,anchors}) {
  const positions = anchors.map(a => positionOf(a,lastData,previewPosition,drafts,
    a.role ? proposal || draftRays?.hardware : null,
    a.ray ? ((trialDrafts || drafts).size ? draftRays?.quality === 'full' && draftRays : lastData) : null));
  const types = anchors.map(a => a.ray ? 'path' : a.point ? 'fixed' : a.role || (a.local ? 'surface' : 'centre'));
  const whats = anchors.map((a,i) => (a.point ? a.what : a.name)+' ('+types[i]+')');
  if (positions.some(p => !p)) return {id,kind,whats,text:'Stale',detail:'Endpoint unavailable. Check the trace or pick again.'};
  const [a,b,c] = positions.map(p => new THREE.Vector3(...p));
  let m;
  if (kind === 'distance') {
    const d = b.clone().sub(a);
    const xy = Math.hypot(d.x,d.y);
    const bearing = xy ? ' at '+num(THREE.MathUtils.radToDeg(Math.atan2(d.y,d.x)),4)+'° from +X' : '';
    m = {pts:[a,b],text:num(d.length(),6)+' mm',
      detail:`ΔX ${num(d.x,6)} ΔY ${num(d.y,6)} ΔZ ${num(d.z,6)} mm\nXY plane ${num(xy,6)} mm${bearing}`};
  } else if (kind === 'angle') {
    const u = a.clone().sub(b), v = c.clone().sub(b);
    const text = u.length() && v.length() ? `${num(THREE.MathUtils.radToDeg(u.angleTo(v)),5)}°` : 'Undefined angle';
    m = {pts:[a,b,c],text,detail:`At ${whats[1]} with arms ${num(u.length())} and ${num(v.length())} mm`};
  } else {
    const z0 = lastData.table ? lastData.table.top_z : 0;
    m = { pts: [a, new THREE.Vector3(a.x, a.y, z0)], text: `z ${num(a.z - z0, 5)} mm`, detail: `${lastData.table ? 'above the table top' : 'z (no table in this scene)'} at (${num(a.x)}, ${num(a.y)})` };
  }
  return {id,kind,whats,types,...m};
}
// A source is drawn as a ball of 2.2 mm, but never more than SOURCE_MARKER_PX across on screen: zoomed in on a
// sample a few mm wide, a fixed ball would hide it (and half sunk in a mirror's face, look like a dome on it).
const SOURCE_MARKER_MM = 2.2, SOURCE_MARKER_PX = 6;
const sourceMarkers = [];
function sizeSourceMarkers() {
  const h = renderer.domElement.clientHeight || 1;
  for (const m of sourceMarkers) {
    const mmPerPx = camera === ortho ? (ortho.top - ortho.bottom) / ortho.zoom / h
      : 2 * Math.tan(THREE.MathUtils.degToRad(persp.fov) / 2) * camera.position.distanceTo(m.position) / h;
    m.scale.setScalar(Math.min(SOURCE_MARKER_MM, SOURCE_MARKER_PX / 2 * mmPerPx));
  }
}
function markerSize() { return Math.max(bounds.getSize(new THREE.Vector3()).length() / 400, 0.4); }
const markerGeometry = new THREE.SphereGeometry(1,12,8);
markerGeometry.userData.shared = true;
const markerMaterial = new THREE.MeshBasicMaterial({color:0x9fe8ff,depthTest:false});
const rulerMaterial = new THREE.LineDashedMaterial({color:0x9fe8ff,depthTest:false});
function drawMeasures() {
  if (!measures.length && !pending.length && !rulers.list().length && !measureGroup.children.length) return;
  disposeGroup(measureGroup); measureGroup.clear();
  measures = lastData ? rulers.list().map(reading).filter(Boolean) : [];
  const displayed = v => new THREE.Vector3(...place(v.toArray()));
  const size = markerSize();
  rulerMaterial.dashSize = size * 3;
  rulerMaterial.gapSize = size * 2;
  const mark = p => {
    const dot = new THREE.Mesh(markerGeometry,markerMaterial);
    dot.position.copy(p); dot.scale.setScalar(size); dot.renderOrder = 11; measureGroup.add(dot);
  };
  for (const anchor of pending) {
    const point = positionOf(anchor,lastData,previewPosition,drafts,proposal || draftRays?.hardware,draftRays || lastData);
    if (point) mark(new THREE.Vector3(...place(point)));
  }
  for (const m of measures) {
    if (!$('measuresOn').checked || !m.pts) continue;
    const pts = m.pts.map(displayed);
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),rulerMaterial);
    line.computeLineDistances(); line.renderOrder = 11; measureGroup.add(line);
    pts.forEach(mark);
    const at = m.kind === 'angle' ? pts[1] : pts[0].clone().lerp(pts[1],0.5);
    const types = [...new Set(m.types)];
    measureGroup.add(label(m.text+' · '+types.join('/'),at,'meas'));
  }
  componentLabels.setDimensions(measureGroup.children.filter(o => o.isCSS2DObject));
  $('showMeasures').hidden = !measures.length;
  $('measureCount').textContent = measures.length;
  const box = $('measures'); box.replaceChildren();
  if (!measures.length) return;

  for (const m of measures) {
    const endpoints = m.whats.join(' → ');
    const title = m.kind[0].toUpperCase()+m.kind.slice(1);
    box.append(h('div',{class:'card'},h('div',{class:'row'},h('strong',{text:title}),h('b',{text:m.text}),
      h('button',{class:'btn',style:'margin-left:auto',text:'×','aria-label':'Remove '+m.kind+' measurement '+endpoints,
        onclick:() => rulers.clear(m.id)})),
      h('div',{text:endpoints}),h('div',{class:'meta',text:m.detail})));
  }
}
$('showMeasures').addEventListener('click',e => e.stopPropagation());
$('clearListed').onclick = () => {
  down = null;
  pending = [];
  updateModeHint();
  rulers.clear();
};
