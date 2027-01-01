// ------------------------------------------------------------------ the scene tab, the tree
function drawSpot(canvas, spot, radius, outline, hole) {
  const px = 224; canvas.width = canvas.height = px;
  const g = canvas.getContext('2d'), scale = (px / 2 - 8) / radius;
  g.strokeStyle = '#2b3442'; g.lineWidth = 2;
  g.beginPath();
  if (outline) {
    outline.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](px / 2 + x * scale, px / 2 - y * scale));
    g.closePath();
  } else g.arc(px / 2, px / 2, radius * scale, 0, 2 * Math.PI);
  if (hole) { g.moveTo(px / 2 + hole * scale, px / 2); g.arc(px / 2, px / 2, hole * scale, 0, 2 * Math.PI); }
  g.stroke();
  g.beginPath(); g.moveTo(px / 2, 8); g.lineTo(px / 2, px - 8); g.moveTo(8, px / 2); g.lineTo(px - 8, px / 2); g.stroke();
  if (!spot) return;
  spot.x.forEach((x, i) => {
    g.fillStyle = css(wavelengthRGB(spot.wavelength_nm[i]));
    g.fillRect(px / 2 + x * scale - 1.5, px / 2 - spot.y[i] * scale - 1.5, 3, 3);
  });
}

function openReview() { switchTab('errors'); }
const issuesByGroup = new Map(), dismissed = new Set();
function setIssues(group,items) {
  if (!items.length && !issuesByGroup.has(group)) return;
  if (items.length && JSON.stringify(issuesByGroup.get(group)) === JSON.stringify(items)) return;
  if (items.length) issuesByGroup.set(group,items);
  else issuesByGroup.delete(group);
  renderIssues();
}
function issueBodies(data,text,target) {
  if (target?.bodies) return target.bodies;
  if (target?.element) return [target];
  if (!data) return [];
  return [...data.elements,...data.sources]
    .filter(obj => obj.diagnostics?.includes(text) || text.includes("'"+obj.name+"'"))
    .map(obj => ({element:obj.name}));
}
function visibleIssues() {
  const seen = new Map(), errors = new Set();
  for (const items of issuesByGroup.values()) for (const {text,error} of items) if (error) errors.add(text);
  for (const [group,items] of issuesByGroup) for (const item of items) {
    const {text,target,error} = item;
    if (!text) continue;
    const bodies = issueBodies(lastData,text,target);
    // A generic warning must not repeat a more specific error.
    if (!error && !bodies.length && errors.has(text)) continue;
    const scope = item.scope || (group === 'Optimizer' && trialDrafts ? 'Trial' :
      ['Hardware','Optical','Collision check'].includes(group) ? 'Saved' :
      ['Draft mounts','Preview'].includes(group) ? (trialDrafts ? 'Trial' : 'Draft') : '');
    const key = JSON.stringify([text,scope,bodies.map(b => [b.element,b.role])]);
    if (!seen.has(key) || error) seen.set(key,{...item,group,bodies,key,scope});
  }
  return [...seen.values()].sort((a,b) => Number(!!b.error)-Number(!!a.error) ||
    (a.bodies[0]?.element || '').localeCompare(b.bodies[0]?.element || '') || a.group.localeCompare(b.group));
}
function renderIssues() {
  const list = $('diagnostics');
  const opened = new Set([...list.querySelectorAll('details[open]')].map(d=>d.dataset.key));
  list.replaceChildren();
  let errors = 0, warnings = 0, hidden = 0, shown = 0;
  const selectedOnly = $('selectedIssues').checked;
  for (const {group,text,title,target,error,key,bodies,scope} of visibleIssues()) {
    if (!error && dismissed.has(key)) { hidden++; continue; }
    if (error) errors++; else warnings++;
    if (selectedOnly && !bodies.some(b => selectionNames.includes(b.element))) continue;
    shown++;
    const names = [...new Set(bodies.map(b=>b.element))];
    const caption = [error ? 'Error' : 'Warning',group,scope,...names].filter(Boolean).join(' · ');
    const detail = h('details',{},h('summary',{text:title || target?.summary ||
      (text.length > 90 ? text.slice(0,87)+'…' : text)},h('span',{class:'meta',text:caption})));
    detail.dataset.key = key;
    detail.open = opened.has(key);
    const row = h('div',{class:'issue'+(error ? ' error' : '')},detail);
    detail.append(lastData ? diagnosticCard(lastData,text,target || {},bodies,row,group) : h('div',{text}));
    if (!error) row.append(h('button',{class:'dismiss',text:'×',title:'Dismiss warning','aria-label':'Dismiss warning',
      onclick:()=>{ dismissed.add(key); renderIssues(); }}));
    list.append(row);
  }
  if (lastData?.report?.mechanics?.collision_bodies?.mode === 'pending')
    list.append(h('p',{class:'meta',text:'Checking saved design for collisions…'}));
  if (!shown) list.append(h('p',{class:'meta',text:selectedOnly ?
    (selectionNames.length ? 'No issues for this selection.' : 'Select a component to filter issues.') :
    hidden ? 'Warnings dismissed.' : 'No issues reported.'}));
  $('dismissWarnings').hidden = !warnings;
  $('restoreWarnings').hidden = !hidden;
  const counts = [errors && errors+' error'+(errors===1?'':'s'),warnings && warnings+' warning'+(warnings===1?'':'s')].filter(Boolean).join(' ');
  $('issueCounts').textContent = (selectedOnly ? shown+' shown · ' : '') + (counts || 'No issues');
  const review = $('reviewCounts');
  review.hidden = !counts;
  review.textContent = counts;
  review.onclick = openReview;
  for (const el of [review,$('errorsTab')]) {
    el.classList.toggle('warning',warnings>0);
    el.classList.toggle('error',errors>0);
  }
}
$('dismissWarnings').onclick = () => {
  for (const {key,bodies,error} of visibleIssues()) {
    if (!error && (!$('selectedIssues').checked || bodies.some(b=>selectionNames.includes(b.element)))) dismissed.add(key);
  }
  renderIssues();
};
$('selectedIssues').onchange = renderIssues;
$('restoreWarnings').onclick = () => { dismissed.clear(); renderIssues(); };
function reviewCounts(data) {
  const mechanical = Object.values(data.diagnostic_targets || {}).filter(t => t.hardware).length;
  return {optical:data.report.diagnostics.length-mechanical, hardware:hardwareReview(data.report).length+mechanical};
}
function diagnosticCard(data,text,target,bodies,row,group) {
  const card = h('div',{class:'diag'});
  if (target.summary) {
    const caption = [target.element,target.part];
    if (target.rays) caption.push(target.rays+' ray'+(target.rays === 1 ? '' : 's')+(target.chief ? ' incl. chief ray' : ''));
    if (caption.some(Boolean)) card.append(h('div',{class:'meta',text:caption.filter(Boolean).join(' ')}));
  }
  card.append(text);

  const mounting = target.hardware || ['Hardware','Collisions','Draft mounts'].includes(group);
  for (const {element:name,role} of bodies) {
    const el = data.elements.find(e => e.name === name);
    if (!el && !data.sources.some(s => s.name === name)) continue;
    const hit = {kind:el ? 'element' : 'source', name, role};
    const locate = () => {
      setView('persp');
      select(hit);
      const box = boxOf(name,role);
      if (!box.isEmpty()) fit(box.expandByScalar(12));
    };
    const inspect = () => {
      inspectSelection(hit);
      if (el?.stack && role) {
        const stack = [...$('inspect').querySelectorAll('details')].find(d => d.querySelector('summary')?.textContent.startsWith('Mount stack'));
        if (stack) { stack.open = true; stack.scrollIntoView({block:'nearest'}); }
      }
    };
    const actions = h('div',{class:'reviewActions'},
      bodies.length > 1 ? h('span',{class:'meta',text:[name,role].filter(Boolean).join(' ')}) : null,
      h('button',{class:'btn',text:'Locate',title:'Locate '+name+' in 3D',onclick:locate}),
      h('button',{class:'btn',text:el?.stack && role ? 'Inspect mount' : 'Inspect',onclick:inspect}));
    if (mounting && data.editor && el?.entry && el.type !== 'monitor')
      actions.append(h('button',{class:'btn',text:'Open Mounts',onclick:()=>openMounts([name])}));
    (bodies.length > 2 ? card : row).append(actions);
  }
  return card;
}
function hardwareReview(r, links) {
  const m = r.mechanics || {}, parts = r.parts_list || {};
  const checks = [];
  if (m.unmounted?.length) {
    links?.push(m.unmounted);
    checks.push('Unmounted elements — ' + m.unmounted.join(', '));
  }
  const holders = Object.entries(m.assemblies || {}).filter(([, stack]) => stack.placeholder_holder).map(([name]) => name);
  if (holders.length) {
    links?.push(holders);
    checks.push('Choose holders to replace placeholders for ' + holders.join(', '));
  }
  if (parts.not_in_catalog?.length) checks.push('Outside the parts catalog — ' + parts.not_in_catalog.join(', '));
  if (parts.not_orderable?.length) checks.push('Parts that cannot be ordered — ' + parts.not_orderable.join(', '));
  return checks;
}
function panel(data) {
  const r = data.report;
  $('title').title = $('title').textContent = r.scene;
  const count = data.sources.length + data.elements.length;
  $('meta').textContent = count+' component'+(count === 1 ? '' : 's');
  $('traceDevice').textContent = [r.device,r.dtype].filter(Boolean).join(' ');
  $('openParts').disabled = false;
  const hardware = [], optical = [], links = [];
  // showCollisions owns these messages for both saved and draft geometry.
  const collisions = new Set((r.collisions || []).map(c => c.message));
  r.diagnostics.forEach((text,i) => {
    if (collisions.has(text)) return;
    const target = data.diagnostic_targets?.[i];
    (target?.hardware ? hardware : optical).push({text,target,error:target?.severity==='error' || /^(error|stopped):/i.test(text)});
  });
  hardwareReview(r,links).forEach((text,i) => hardware.push({text,target:{bodies:(links[i] || []).map(element=>({element}))}}));
  setIssues('Optical',optical);
  setIssues('Hardware',hardware);
  renderIssues();
  $('detCount').textContent = Object.keys(r.detectors).length;
  $('partTotal').textContent = r.parts_list.items.length;
  const dets = $('detectors'); dets.replaceChildren();
  for (const [name, d] of Object.entries(r.detectors)) {
    const canvas = h('canvas');
    const focus = d.collimated ? 'collimated' : d.best_focus_shift_mm == null ? '—' : `${fmt(d.best_focus_shift_mm, 2)} mm`;
    const rms = lengthLabel(d.rms_radius_mm) + (d.rms_radius_px == null ? '' : ` ${fmt(d.rms_radius_px, 0)} px`);
    const el = data.elements.find(e => e.name === name);
    const rows = detectorValues(d, el);
    if (d.rays && !d.dark) rows.push(['RMS radius', rms], ['divergence', `${fmt(d.divergence_rms_mrad)} mrad`], ['focus', focus]);
    else rows.push(['rays', d.rays || 0]);
    if (d.wave && d.wave.m2) rows.push(['M²', d.wave.m2.map(v => fmt(v, 2)).join(' × ')]);
    if (d.polarization) rows.push(['polarization', `DOP ${fmt(d.polarization.dop, 3)}` + (d.polarization.pol_angle_deg == null ? '' : ` ${fmt(d.polarization.pol_angle_deg, 1)}°`) + (Math.abs(d.polarization.stokes_s3) > 1e-3 ? ` S3 ${fmt(d.polarization.stokes_s3, 3)}` : '')]);
    if (d.ghosts && d.ghosts.rays) rows.push(['ghosts', `${d.ghosts.power.toPrecision(2)}` + (d.ghosts.share_of_signal == null ? '' : ` ${d.ghosts.share_of_signal.toPrecision(2)} of signal`)]);
    const details = h('div', {}, h('h3', { text: name }), dl(rows));
    if (d.wave?.deferred_moments) {
      const measure = h('button',{class:'btn',text:'Calculate M²',onclick:async event => {
        event.stopPropagation();
        measure.disabled = true;
        measure.textContent = 'Calculating M²…';
        try {
          const w = await getJSON('./api/moments?detector='+encodeURIComponent(name)+stepQ());
          measure.textContent = w.m2 ? 'M²  '+w.m2.join(' × ') : w.field_error || w.skipped || 'M² unavailable';
        } catch (error) { measure.textContent = error.message; measure.disabled = false; }
      }});
      details.append(measure);
    }
    if (d.wave?.skipped) details.append(h('div', { class: 'meta', text: 'Field unavailable. ' + d.wave.skipped }));
    if (d.fiber?.rough || d.fiber?.clipped_mismatch) details.append(h('div', { class: 'meta', text: 'Inspect the paraxial estimate before relying on it.' }));
    dets.append(h('div', { class: 'card spot', onclick: () => select({ kind: 'element', name }) },
      h('div', {}, canvas, h('div', { class: 'meta', text: 'Ray hits' })), details));
    drawSpot(canvas, data.spots[name], el.diameter / 2, el.outline, el.hole_radius);
  }

  const table = h('table', {}, h('tr', {}, h('th', { text: 'Element' }), h('th', { class: 'n', text: 'Hit' }), h('th', { class: 'n', text: 'Clipped' })));
  for (const el of data.elements) {
    const s = r.elements[el.name];
    table.append(h('tr', { class: 'click', onclick: () => select({ kind: 'element', name: el.name }) },
      h('td', {}, h('button',{class:'clipElement',type:'button',title:'Select '+el.name,text:el.name}), h('small', { text: el.part ? `${el.part} — ${el.description}` : el.type })),
      h('td', { class: 'n' + (s.rays_hit ? '' : ' miss'), text: s.rays_hit }), h('td', { class: 'n' + (s.rays_clipped ? ' clip' : ''), text: s.rays_clipped })));
  }
  $('elements').replaceChildren(table);

  renderParts(r.parts_list,r.scene);
}

$('openParts').onclick = () => $('partsReport').showModal();
function renderParts(bill,sceneName) {
  const money = value => value == null ? 'Unknown' : value.toLocaleString('en-US',{style:'currency',currency:'USD'});
  const table = h('table',{},h('thead',{},h('tr',{},['Qty','Part','Used by','Unit price'].map(text=>h('th',{text})))));
  const rows = h('tbody');
  for (const item of bill.items) {
    rows.append(h('tr',{},h('td',{class:'n',text:item.quantity}),
      h('td',{},h('strong',{text:item.part_number}),h('small',{text:[item.description,item.note].filter(Boolean).join(' · ')})),
      h('td',{text:item.used_by?.join(', ') || '—'}),h('td',{class:'n',text:money(item.price_usd)+(item.unit === 'm' && item.price_usd != null ? '/m' : '')})));
  }
  table.append(rows);
  const total = bill.total_cost_usd == null
    ? 'Priced subtotal '+money(bill.priced_subtotal_usd)+' · Total unknown'
    : 'Total '+money(bill.total_cost_usd);
  const box = $('parts');
  box.replaceChildren(h('p',{class:'meta',text:'Saved scene · '+sceneName}),h('strong',{text:total}));
  for (const [key,label] of [['not_in_catalog','Outside catalog'],['not_orderable','Not orderable'],
      ['unpriced','Missing prices'],['assumptions','Assumptions']]) {
    if (bill[key]?.length) box.append(h('p',{},h('strong',{text:label+' · '}),bill[key].join(', ')));
  }
  box.append(table,h('p',{class:'meta',text:'Verify specifications and prices with the vendor before ordering.'}));
}

$('sceneQuery').prepend(icon('search'));
const buildTree = sceneTree({$,h,locks,groups,
  inspect:inspectSelection,isHidden:name=>hiddenComponents.has(name),toggleVisibility,
  hover:setHover,mount:name => openMounts([name]),
  sourceColor,
  choose:(hit,event) => {
    if (event) return pickSelection(hit,event);
    select(hit);
    if (hit.role) {
      switchTab('inspect');
      const part = $('inspect').querySelector('.stack-selected');
      if (part) {
        part.closest('details').open = true;
        part.scrollIntoView({block:'nearest'});
      }
    }
  }
});
function tree(data) {
  buildTree(data,visibleNotes());
  buildTree.selection(selectionNames,selected?.name);
  historyButtons();
  refreshHighlights();
}
