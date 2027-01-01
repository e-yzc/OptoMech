// ------------------------------------------------------------------ the inspector
const switchTab = docks({$,h,changed:() => { outlineOptimizer(); if (lastData) refreshLive(); }});

function inspectSelection(p) {
  select(p);
  switchTab('inspect');
}
function select(p, names) {
  const target = document.querySelector('#opticTools details[open] select[data-pick-centre]');
  if (target && p?.kind === 'element' && p.name !== selected?.name) {
    target.value = p.name;
    target.dispatchEvent(new Event('change'));
    return;
  }
  selectionNames = groups.expand(names || (p?.name && ['source','element'].includes(p.kind) ? [p.name] : []));
  loadOptimizer.selection(selectionNames);
  $('arrange').querySelector('span').textContent = selectionNames.length > 1 ? 'Arrange ('+selectionNames.length+')' : 'Arrange';
  selected = p ? (p.kind === 'ray' ? { kind: 'ray', id: p.id, bounce: p.bounce, branch: p.branch, t: p.t } : { kind: p.kind, name: p.name, role: p.role }) : null;
  mountUI.selection(mountSelection());
  profile.follow(selected);
  buildTree.selection(selectionNames,selected?.name);
  if ($('noteSelection').checked) renderNotes();
  if ($('selectedIssues').checked) renderIssues();
  if ($('isolateSelection').checked) applyIsolation();
  $('isolateSelection').disabled = !selectionNames.length;
  refreshHighlights(); renderInspect();
}

function section(title, ...kids) {
  const contents = kids.filter(k => k !== null && k !== undefined);
  if (!contents.length) return [];
  return [h('details',{},h('summary',{text:title}),...contents)];
}
function entryBlock(entry) {
  if (!entry) return h('p', { class: 'meta', text: 'Not in the scene file as written (added by the engine).' });
  return h('pre', { text: toYAML(entry) });
}
function toYAML(v, ind = '') {  // the entry as the scene file has it
  if (Array.isArray(v)) return v.every(x => typeof x !== 'object' || x === null) ? '[' + v.map(x => typeof x === 'string' ? x : val(x)).join(', ') + ']'
    : v.map(x => `\n${ind}- ` + toYAML(x, ind + '  ').replace(/^\n\s*/, '')).join('');
  if (v && typeof v === 'object') return Object.entries(v).map(([k, x]) => {
    const s = toYAML(x, ind + '  ');
    return `\n${ind}${k}:` + (s.startsWith('\n') ? s : ' ' + s);
  }).join('').replace(/^\n/, ind ? '\n' : '');
  return v === null ? 'null' : String(v);
}
function recordBlock(r) {
  if (!r) return h('p', { class: 'meta', text: 'No catalog part: the element is described in the scene file.' });
  if (r.error) return h('p', { class: 'miss', text: r.error });
  const rows = [['part', r.part_number], ['vendor', r.vendor + (r.synthetic ? ' (generated)' : '')], ['kind', r.kind]];
  if (r.focal_length_mm !== null && r.focal_length_mm !== undefined) rows.push(['focal length', `${num(r.focal_length_mm)} mm`]);
  if (r.coating) rows.push(['coating', r.coating]);
  if (r.band_nm) rows.push(['band', `${r.band_nm[0]}–${r.band_nm[1]} nm`]);
  for (const [k, v] of Object.entries(r.optical || {})) rows.push([k, v]);
  for (const [k, v] of Object.entries(r.mechanical || {})) rows.push([k, v]);
  if (r.nominal) rows.push(['nominal', r.nominal]);
  rows.push(['price', r.price_usd === null || r.price_usd === undefined ? '—' : `$${r.price_usd.toFixed(2)}`]);
  rows.push(['vendor body audit', r.audit || (r.synthetic ? 'synthetic' : '—')]);
  const out = [h('div', { class: 'meta', text: r.description || '' }), dl(rows)];
  const links = h('div', { class: 'row', style: 'margin-top:6px' });
  if (r.url) links.append(h('a', { href: r.url, target: '_blank', rel: 'noopener', text: 'vendor page' }));
  if (r.record_file) links.append(h('span', { class: 'meta', text: r.record_file.split('/').slice(-3).join('/') }));
  out.push(links);
  return h('div', {}, out);
}
function stackBlock(st) {
  if (!st) return h('p', { class: 'meta', text: 'Not mounted.' });
  const rows = [];
  for (const k of ['beam_height_mm', 'reachable', 'post_inserted_mm', 'height_range_mm', 'post_position_mm', 'bolt_hole_mm', 'base_deg', 'tilt_deg', 'adjust_range_deg'])
    if (k in st) rows.push([k.replace(/_/g, ' '), st[k]]);
  const t = h('table', { class: 'small' }, h('tr', {}, h('th', { text: 'Role' }), h('th', { text: 'Part' }), h('th', { class: 'n', text: 'Price' })));
  let total = 0, priced = !st.placeholder_holder && Object.keys(st.parts || {}).length > 0;
  for (const [role, r] of Object.entries(st.parts || {})) {
    if (r?.price_usd == null) priced = false;
    else total += r.price_usd;
    t.append(h('tr', {class:role === selected?.role ? 'stack-selected' : ''}, h('td', { text: role.replace('_', ' ') }), h('td', {}, r ? r.part_number : '—', h('small', { text: r ? r.description || '' : '' })),
      h('td', { class: 'n', text: r?.price_usd != null ? '$' + r.price_usd.toFixed(2) : '—' })));
  }
  t.append(h('tr', {}, h('td'), h('td', { text: 'stack total' }), h('td', { class: 'n', text: priced ? '$' + total.toFixed(2) : '—' })));
  return h('div', {}, dl(rows), t);
}
function surfacesBlock(surfaces) {
  const t = h('table', { class: 'small' }, h('tr', {}, ...['Surface', 'R / mm', 'medium', 'hit', 'power', 'clipped', 'stopped'].map((x, i) => h('th', { class: i > 2 ? 'n' : '', text: x }))));
  for (const s of surfaces) {
    const extra = [s.kind, s.conic ? `k ${num(s.conic)}` : null, s.asphere ? 'asphere' : null, s.cylinder ? 'cylinder' : null, `ap r ${num(s.aperture_radius_mm)}`, s.aperture !== 'circle' ? s.aperture : null,
      s.coating_reflectance !== null && s.coating_reflectance !== undefined ? `AR ${num(s.coating_reflectance)}` : null].filter(Boolean).join(' ');
    t.append(h('tr', {}, h('td', {}, s.name, h('small', { text: extra })), h('td', { text: val(s.radius_mm) }),
      h('td', { text: `${val(s.material_before)} → ${val(s.material_after)}` }),
      h('td', { class: 'n', text: val(s.rays_hit) }), h('td', { class: 'n', text: s.power_hit === null ? '—' : num(s.power_hit, 4) }),
      h('td', { class: 'n' + (s.rays_clipped ? ' clip' : ''), text: s.rays_clipped ? `${s.rays_clipped} (${num(s.power_clipped, 3)})` : '0' }),
      h('td', { class: 'n' + (s.rays_stopped ? ' clip' : ''), text: s.rays_stopped ? `${s.rays_stopped} (${num(s.power_stopped, 3)})` : '0' })));
  }
  return t;
}
function diagBlock(list) {
  if (!list.length) return h('div', { class: 'meta', text: 'No trace diagnostics name this item.' });
  return h('div', {}, list.map(d => h('div', { class: 'diag', text: d })));
}
// The ray spot and geometric power count every crossing. Only the integrated port
// includes interference. Use the same coupling model as the human-readable report.
function detectorValues(d, el) {
  const rows = [];
  if (d.wave?.port_power != null) rows.push(['port power', d.wave.port_power]);
  if (d.power != null) rows.push(['geometric power', d.power]);
  const coupling = d.fiber?.coupling != null ? d.fiber : d.wave;
  if (coupling?.coupling != null) {
    const model = coupling.model || 'field';
    rows.push(['coupling', coupling.coupling], ['coupling model', model]);
    if (coupling.coupled_power != null) rows.push(['coupled power', coupling.coupled_power]);
  }
  if (el.optimizer_coupling_model) rows.push(['optimizer model', el.optimizer_coupling_model]);
  return rows;
}
function detectorBlock(name, d, el) {
  if (!d) return h('p', { class: 'meta', text: 'Nothing reached it.' });
  const rows = Object.entries(d).filter(([k]) => !['power', 'wave', 'fiber', 'ghosts', 'polarization'].includes(k));
  const out = [h('p', { class: 'meta', text: 'The spot shows ray hits. Geometric power sums their powers without interference.' }),
    dl([...detectorValues(d, el), ...rows])];
  if (d.fiber) out.push(h('h2', { text: 'Fibre coupling' }), dl(Object.entries(d.fiber)));
  if (d.polarization) {
    const { field, ...rays } = d.polarization;
    out.push(h('h2', { text: 'Polarization' }), dl(Object.entries(rays)),
      h('p', { class: 'meta', text: 'Stokes S1..S3 over S0 from the rays, each weighed by its power (S1 along the detector\'s x against y, S2 +45° against −45°, S3 right against left circular); pol angle from the detector\'s x toward its y; ellipticity minor over major axis, + right-handed.' }));
    if (field) out.push(h('h2', { text: 'Polarization (summed field)' }), dl(Object.entries(field)));
  }
  if (d.ghosts) out.push(h('h2', { text: 'Ghosts' }), dl(Object.entries(d.ghosts)));
  if (d.wave) {
    out.push(h('h2', { text: 'Traced field (wave)' }), dl(Object.entries(d.wave)));
    const img = h('img', { style: 'width:100%;margin-top:8px;border-radius:6px;display:none;background:#fff' });
    const btn = h('button', { class: 'btn', text: 'Draw the beam image', onclick: () => {
      btn.textContent = 'Drawing…'; btn.disabled = true;
      img.onload = () => { img.style.display = 'block'; btn.remove(); };
      img.onerror = async () => { btn.textContent = 'No image: ' + ((await getJSON(beamURL(name)).catch(e => ({ error: e.message }))).error || 'failed'); };
      img.src = beamURL(name);
    } });
    if (!window.browserWorkspace) out.push(h('div', { style: 'margin-top:8px' }, btn), img);
  }
  const c = h('canvas', { style: 'width:224px;height:224px;margin-top:8px;background:#0a0c10;border-radius:6px' });
  out.unshift(c);
  requestAnimationFrame(() => drawSpot(c, lastData.spots[name], el.diameter / 2, el.outline, el.hole_radius));
  return h('div', {}, out);
}
// Every request about what is drawn names the step and the version drawn (shownVersion): the server answers it from
// exactly that trace, or refuses it as stale (getJSON then loads the scene again), never from a newer file.
const stepQ = () => (stepped(shown) ? `&step=${stepped(shown).step}` : '') + (shownVersion !== null ? `&version=${encodeURIComponent(shownVersion)}` : '');
const mountUI = mounting({$, h, setIssues, getJSON, stepQ, data:() => lastData, entries:draftEntries,
  preview:previewMounts, apply:saveEdit, parts:() => getJSON('./api/mount-parts')});
function mountSelection() {
  const cages = Object.values(lastData?.report.mechanics?.cages || {});
  return selectionNames.filter(name => lastData?.elements.some(el => el.name === name && el.type !== 'monitor' && el.entry)
    && !cages.some(cage => cage.members.includes(name)));
}
function openMounts(names) {
  if (trialDrafts) return reviewTrial();
  if (mode !== 'select') setMode('select');
  const targeting = $('opticTools').querySelector('details[open] [data-pick-centre]');
  if (targeting) targeting.closest('details').open = false;
  if (!names && mountUI.isOpen()) return raiseWindow($('mountPanel'));
  mountUI.open(names || mountSelection());
}
$('mountTools').onclick = () => openMounts();
const beamURL = name => `./api/beam?detector=${encodeURIComponent(name)}${stepQ()}`;

function useOptimizationTarget(name) {
  if (trialDrafts) return reviewTrial();
  if (loadOptimizer.useGoal(name)) switchTab('optimizer');
}
const profile = profiles({$,h,num,switchTab,setIssues,useAsGoal:useOptimizationTarget,isTrial:()=>!!trialDrafts,
  powerSettings:() => analysis.settings(),syncPower:settings => analysis.selectPower(settings),refresh:() => refreshLive(true),data:() => lastData});
const openProfile = profile.open;
function optimizationSnapshot(entries) {
  const next = snapshotDrafts();
  for (const {group,name,changes} of entries) {
    const key = JSON.stringify([group,name]), pending = {...next.drafts.get(key)};
    const original = lastData[group].find(item => item.name === name).entry;
    for (const [prop,value] of Object.entries(changes)) {
      if (JSON.stringify(value) === JSON.stringify(original[prop] ?? 0)) delete pending[prop];
      else pending[prop] = [value].flat().map(String);
    }
    if (Object.keys(pending).length) next.drafts.set(key,pending);
    else next.drafts.delete(key);
  }
  return next;
}
const loadBenchTolerance = benchTolerance({$, h, getJSON, ready:base => base === version && base === shownVersion && !saving && !drag && !drafts.size && !trialDrafts && !mountUI.isOpen()});
const loadOptimizer = optimizerPanel({$,h,num,setIssues,getJSON,locks,draftEntries,selectionNames:()=>selectionNames,
  highlight(names) { optimizerNames = names; outlineOptimizer(); },
  ready:base => lastData && base === version && base === shownVersion && !saving && !drag && !mountUI.isOpen(),
  trialChanged(entries) {
    trialDrafts = entries ? optimizationSnapshot(entries).drafts : null;
    for (const id of ['inspect','opticTools','addTools','mountTools','rayCount','selectionTools','arrange','distributeTools']) $(id).inert = !!trialDrafts;
    statusText('');
    historyButtons();
    previewPositions();
    // Keep can reuse an identical trace, so its receive callback may not fire.
    if (draftRays?.quality === 'full') {
      rayStatus('full',trialDrafts ? 'Optimizer trial' : 'Live draft',draftRays.rays_launched);
      showCollisions(draftRays.hardware?.collisions ?? draftRays.collisions ?? lastData.report.collisions,
        trialDrafts ? 'Trial' : 'Draft');
    }
    renderIssues();
    refreshLive(true);
    if (trialDrafts) switchTab('optimizer');
  },
  apply(entries) {
    const next = optimizationSnapshot(entries);
    remember(snapshotDrafts());
    restorePending(next);
  }});
const readouts = detectorPanel({$,h,num,trial:()=>!!trialDrafts,select,drawSpot});
const analysis = analysisPanel({$,h,num,trial:()=>!!trialDrafts,setIssues,syncProfile:profile.selectPower,
  inspecting:() => !!$('livePower') && $('tab-inspect').classList.contains('on'),
  inspectPower(report,baseline,draft) {
    const slot = $('livePower');
    if (!slot) return;
    if (!report) {
      slot.style.opacity = '.55';
      slot.firstChild.textContent = 'Updating…';
      return;
    }
    slot.style.opacity = '';
    const row = report.rows?.find(r => r.name === slot.dataset.name);
    const before = baseline?.rows.find(r => r.name === slot.dataset.name)?.power;
    const value = row?.power;
    const change = Number.isFinite(value) && Number.isFinite(before) && before !== value ?
      ' ('+(value > before ? '+' : '')+num(value-before)+')' : '';
    const {model,source} = analysis.settings();
    slot.replaceChildren(h('div',{class:'meta',text:(trialDrafts ? 'Trial' : draft ? 'Draft' : 'Saved')+' · '+(source || 'All sources')}),
      h('div',{text:value == null ? report.error || row?.message || 'Power unavailable' :
        (model === 'field' ? 'Port power ' : 'Geometric power ')+num(value)+change}));
  },refresh:() => refreshLive(true),openProfile,select:inspectSelection});
const refreshLive = liveMeasurements({getJSON,stepQ,entries:previewEntries,moving:() => !!drag,
  waiting:() => rayPreview.waiting(),panels:{profile,throughput:analysis}});
function rayStatus(quality,text,count) {
  const badge = $('rayPreview');
  badge.hidden = !text;
  badge.dataset.quality = quality;
  badge.textContent = text;
  if (count != null) {
    const label = count.toLocaleString() + (count === 1 ? ' ray' : ' rays');
    badge.append(' ', $('rayCount').disabled ? label :
      h('button',{text:label,title:'Edit ray budget','aria-haspopup':'dialog',onclick:() => $('rayCount').click()}));
  }
}
function showMountStatus(layout, quality) {
  const summary = $('mountSummary');
  if (summary) summary.textContent = mountSummary(selectedOptic(),layout);
  const badge = $('mountStatus');
  const issues = [...(layout?.updates?.items || []).filter(item=>item.error).map(item=>({text:item.error,error:true,target:{element:item.name,hardware:true}})),
    ...(layout?.diagnostics || []).map(text=>({text}))];
  setIssues('Draft mounts',quality === 'full' ? issues : []);
  const parts = [];
  for (const [name, stack] of Object.entries(layout?.assemblies || {})) {
    const saved = lastData.elements.find(el => el.name === name)?.stack;
    if (!saved) continue;
    const changed = ['optic_mount','post','post_holder','adapter','base'].filter(k => saved[k] !== stack[k]);
    if (changed.length) parts.push(name+' '+changed.map(k => stack[k] || k+' removed').join(' + '));
  }
  badge.textContent = parts.length ? 'Auto-mount '+parts.join(' ') : '';
  badge.hidden = !badge.textContent || quality !== 'full';
}
function mountSummary(el, layout = draftRays?.hardware) {
  if (!el?.stack) return '';
  const stack = layout?.assemblies?.[el.name] || el.stack;
  const mode = el.entry?.mount_locks ? 'Auto' : 'Manual';
  const parts = [stack.optic_mount,stack.post,stack.post_holder].filter(Boolean);
  const range = stack.height_range_mm?.join('–');
  return [mode, ...parts, range && range+' mm'].filter(Boolean).join(' ');
}
function resetRayPreview() {
  showMountStatus(null);
  setIssues('Preview',[]);
  rayPreview.reset();
  draftRays = null;
  rayStatus('saved','');
}
const rayPreview = liveRays({getJSON,stepQ,entries:previewEntries,
  layers:() => ({schematic:view === 'schematic',ghosts:view !== 'schematic' && $('ghostRays').checked}),
  pending() {
    $('mountStatus').hidden = true;
    // Retain the last confirmed collisions until the next preview replaces them.
    if (draftRays) draftRays.quality = 'pending';
    readouts.pending();
    if (!drag || $('rayPreview').dataset.quality !== 'quick') rayStatus('pending','Tracing draft…');
  },
  receive(result,quality,error) {
    if (!lastData) return;
    // Measurements now share the settled drawing instead of racing a second trace.
    if (quality === 'full' || error) refreshLive();
    const priorStops = (draftRays || lastData).schematic_stops;
    draftRays = result && {...lastData,...result,quality};
    for (const item of lastData.elements) {
      item.livePose = result?.installed_poses?.[item.name];
      item.liveDraft = item.livePose && JSON.stringify((trialDrafts || drafts).get(JSON.stringify(['elements',item.name])));
    }
    displayPoses();
    showCollisions(error ? [] :
      proposal?.collisions ?? result?.hardware?.collisions ?? result?.collisions ?? lastData.report.collisions,
      proposal || result ? (trialDrafts ? 'Trial' : 'Draft') : 'Saved');
    readouts.render(lastData, quality, result?.readouts);
    setIssues('Preview',error ? [{text:error,error:true}] : []);
    if (error) {
      showMountStatus(null);
      clearRays();
      setIssues('Beam obstructions',[]);
      rayStatus('error','');
      return;
    }
    const data = draftRays || lastData;
    const count = result?.rays_launched;
    rayStatus(quality, result ? (quality === 'full' ? (trialDrafts ? 'Optimizer trial' : 'Live draft') : 'Reduced preview') : '', count);
    // Amber stop marks belong to the schematic optic, not the ray geometry.
    if (view === 'schematic' ? JSON.stringify(priorStops) !== JSON.stringify(data.schematic_stops)
        : !proposal && showingDraftHardware !== !!result?.hardware) draw(lastData);
    else {
      drawRays(data);
      if (!proposal && result?.hardware && view !== 'schematic') {
        drawHardware(lastData, result.hardware.shapes, null, () => null, result.hardware);
      }
    }
    showMountStatus(result?.hardware, quality);
    rayToggles(data);
    if (quality === 'full' && selected?.kind === 'ray') renderInspect();
    refreshHighlights();
  }
});
