// A source's colour: a palette, its wavelength's colour, or a hex code, in a popover beside its swatch.
const PALETTE = ['#e6194b', '#f58231', '#ffe119', '#bfef45', '#3cb44b', '#42d4f4', '#4363d8', '#911eb4',
                 '#f032e6', '#fabed4', '#ffffff', '#a9a9a9'];
let activeColour = null;
function colourPopover(anchor, src) {
  activeColour?.close();
  const set = rgb => { if (rgb) srcColor.set(src.name, rgb); else srcColor.delete(src.name); close(); recolour(); };
  const chip = (bg, title, rgb, extra = '') => {
    const c = h('span', { title, style: `width:18px;height:18px;border-radius:4px;cursor:pointer;background:${bg};box-shadow:inset 0 0 0 1px rgba(255,255,255,.2);${extra}` });
    c.addEventListener('click', () => set(rgb)); return c;
  };
  const cur = rgbHex(sourceRGB(src));
  const hex = h('input', { type: 'text', value: cur, spellcheck: 'false',
    style: 'width:70px;background:#0f141b;color:var(--text);border:1px solid var(--line);border-radius:4px;padding:2px 5px;font:inherit;font-size:11px' });
  hex.addEventListener('keydown', e => { if (e.key === 'Enter' && /^#?[0-9a-f]{6}$/i.test(hex.value.trim())) set(hexRGB('#' + hex.value.trim().replace('#', ''))); if (e.key === 'Escape') close(); });
  const wl = css(wavelengthRGB([src.wavelength_nm].flat()[0]));
  const pop = h('div', { id: 'colourPop', style: 'position:fixed;z-index:50;background:#161c25;border:1px solid var(--line);border-radius:8px;padding:8px;box-shadow:0 6px 20px rgba(0,0,0,.5);font-size:11px' },
    h('div', { style: 'margin-bottom:6px;color:var(--muted)', text: src.name }),
    h('div', { style: 'display:grid;grid-template-columns:repeat(6,18px);gap:5px' },
      ...PALETTE.map(c => chip(c, c, hexRGB(c), c === cur ? 'box-shadow:0 0 0 2px #fff' : ''))),
    h('div', { style: 'display:flex;align-items:center;gap:6px;margin-top:8px' },
      chip(wl, `back to its wavelength (${src.wavelength_nm} nm)`, null, srcColor.has(src.name) ? '' : 'box-shadow:0 0 0 2px #fff'),
      h('span', { text: 'by wavelength', style: 'flex:1;color:var(--muted)' })),
    h('div', { style: 'display:flex;align-items:center;gap:6px;margin-top:6px' }, h('span', { text: 'hex', style: 'color:var(--muted)' }), hex));
  document.body.append(pop);
  const r = anchor.getBoundingClientRect(), pr = pop.getBoundingClientRect();
  pop.style.left = Math.min(r.left, innerWidth - pr.width - 8) + 'px';
  pop.style.top = (r.bottom + pr.height + 6 > innerHeight ? r.top - pr.height - 6 : r.bottom + 6) + 'px';
  const away = e => { if (!pop.contains(e.target) && e.target !== anchor) close(); };
  const esc = e => { if (e.key === 'Escape') close(); };
  function close() {
    pop.remove(); document.removeEventListener('pointerdown', away, true); document.removeEventListener('keydown', esc);
    activeColour = null;
  }
  activeColour = { name: src.name, close };
  document.addEventListener('pointerdown', away, true); document.addEventListener('keydown', esc);
}
function recolour() {  // a source's colour changed: its swatches, marker and rays
  if (!lastData) return;
  rayToggles(draftRays || lastData); tree(lastData); draw(lastData);
}
let ghostPreference;
async function loadGhostLayer(data) {
  if (!$('ghostRays').checked || view === 'schematic' || data.report.ghost_order || data.ghostLayer) return;
  data.ghostLayer = 'loading';
  $('n-ghost').textContent = 'tracing…';
  try {
    const drawing = await getJSON('./api/ghosts?layer=1'+stepQ());
    if (data !== lastData) return;
    Object.assign(data,drawing,{ghostLayer:'ready'});
    if (!drafts.size && !draftRays) {
      drawRays(data);
      rayToggles(data);
      if (selected?.kind === 'ray') renderInspect();
      refreshHighlights();
    }
  } catch (err) {
    if (data !== lastData) return;
    delete data.ghostLayer;
    $('ghostRays').checked = ghostPreference = false;
    rayToggles(draftRays || data);
    setIssues('Ghost rays',[{text:err.message,error:true}]);
  }
}
function rayToggles(data) {
  const box = $('srcToggles');
  $('sourceLayers').hidden = !data.sources.length;
  const active = data.sources.filter(s => srcOn.get(s.name) !== false).length;
  $('sourceCount').textContent = active+' / '+data.sources.length+' on';
  const key = JSON.stringify(data.sources.map(s => [s.name, s.wavelength_nm, srcColor.get(s.name)]));
  if (box.dataset.sources !== key) {
    // Keep visibility and explicit colours by name, but refresh the wavelength
    // in both the swatch and an open colour picker when a file or step changes.
    const editing = activeColour?.name;
    activeColour?.close();
    let reopen;
    box.dataset.sources = key; box.replaceChildren();
    for (const s of data.sources) {
      if (!srcOn.has(s.name)) srcOn.set(s.name, true);
      const cb = h('input', { type: 'checkbox' }); cb.checked = srcOn.get(s.name);
      cb.addEventListener('change', () => { srcOn.set(s.name, cb.checked); redrawRayLayers(); });
      const sw = h('span', { class:'sw', role:'button', tabindex:0, 'aria-label':'Ray color for '+s.name, title:'Change ray color',
        style: `display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px;cursor:pointer;outline:1px solid rgba(255,255,255,.25);background:${sourceColor(s)}` });
      sw.addEventListener('click', e => { e.preventDefault(); e.stopPropagation(); colourPopover(sw, s); });
      sw.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sw.click(); }
      });
      box.append(h('label', {}, cb, sw, `${s.name} ${s.wavelength_nm} nm`));
      if (editing === s.name) reopen = () => colourPopover(sw, s);
    }
    const all = on => {
      for (const s of data.sources) srcOn.set(s.name, on);
      box.querySelectorAll('input[type=checkbox]').forEach(c => { c.checked = on; });
      redrawRayLayers();
    };
    box.prepend(h('div', {class:'layerActions', hidden:data.sources.length < 2 ? '' : null},
      h('button', { class: 'btn', text: 'Show all', onclick: () => all(true) }),
      h('button', { class: 'btn', text: 'Hide all', onclick: () => all(false) })));
    reopen?.();
  }
  // Shared prefixes count once in each fate, even across many branches of a single launch.
  const ids = { arriving: new Set(), stopped: new Set(), clipped: new Set(), escaped: new Set(), unfinished: new Set() };
  const schematic = view === 'schematic';
  const launches = Object.values(data.rays).filter(r => srcOn.get(data.sources[r[0]]?.name) !== false);
  if (schematic) {
    (data.schematic_fates || []).forEach((fates,i) => {
      const row = data.schematic_rays[i];
      if (srcOn.get(data.sources[row[7]]?.name) === false || !$(row[8] ? 'edgeOn' : 'chiefOn').checked) return;
      for (const fate of fates) ids[fate].add(i);
    });
    $('raySample').textContent = 'Diagram segments before outcome filtering. A split path can count toward several outcomes.';
  } else {
    (data.seg_fates || []).forEach((fates,i) => {
      const id = data.seg_info[i][0], ray = data.rays[id];
      if (srcOn.get(data.sources[ray?.[0]]?.name) === false || (ray?.[2] && !$('diffractedOn').checked)) return;
      for (const fate of fates) ids[fate].add(id);
    });
    const sampled = Object.keys(data.rays).length;
    $('raySample').textContent = `${sampled} of ${data.rays_launched ?? data.report?.rays_launched ?? sampled} launches sampled. Counts overlap for splits and clips.`;
  }
  for (const [fate, rays] of Object.entries(ids)) $('n-' + fate).textContent = rays.size;
  $('unfinishedRow').hidden = !ids.unfinished.size && !(schematic ? data.schematic_fates : data.seg_fates)?.some(f => f.includes('unfinished'));
  $('n-diffracted').textContent = launches.filter(r => r[2]).length;
  const gd = data.ghosts_drawn;
  if (!$('ghostRays').checked || view === 'schematic') {
    $('n-ghost').textContent = view === 'schematic' ? '3D only' : 'off';
    $('n-ghost').title = '';
    return;
  }
  if (data.ghosts_deferred) {
    $('n-ghost').textContent = 'deferred';
    $('n-ghost').title = 'Enable ghost rays in a physical view to trace reflections for this draft.';
    return;
  }
  $('n-ghost').textContent = !gd ? '0' : gd.left_out ? `${gd.segments} of ${gd.of} seg` : `${gd.segments} seg`;
  $('n-ghost').title = !gd ? '' : gd.left_out ? `The page was sent the ghost segments of ${gd.rays[0]} of the ${gd.rays[1]} drawn rays (at most ${gd.cap}); ${gd.left_out} left out. Select a ray to draw all of its own.` : '';
}
$('ghostRays').onchange = () => {
  ghostPreference = $('ghostRays').checked;
  setIssues('Ghost rays',[]);
  if (!lastData) return;
  rayToggles(draftRays || lastData);
  draw(lastData);
  if (selected?.kind === 'ray') renderInspect();
};
const outcomeFilters = [...$('toggles').querySelectorAll('[data-status]')];
const outcomePresets = [...$('toggles').querySelectorAll('[data-outcomes]')];
function presetIncludes(button, checkbox) {
  const preset = button.dataset.outcomes;
  return preset === 'all' || preset.split(' ').includes(checkbox.dataset.status);
}
function syncLayerView(data) {
  const schematic = view === 'schematic', bottom = view === 'bottom';
  $('schematicLayers').hidden = !schematic;
  for (const id of ['hardwareLayers','rayLayers','gridRow']) $(id).hidden = schematic;
  $('gridOn').checked = gridPreferences.get(bottom) ?? (bottom || !data.table);
  const shown = outcomeFilters.filter(cb => !cb.parentElement.hidden);
  const active = shown.filter(cb => cb.checked).length;
  $('outcomeCount').textContent = active+' / '+shown.length+' on';
  for (const button of outcomePresets) {
    button.setAttribute('aria-pressed', String(shown.every(cb => cb.checked === presetIncludes(button,cb))));
  }
}
function redrawRayLayers() {
  if (!lastData) return;
  rayToggles(draftRays || lastData);
  draw(lastData);
}
for (const button of outcomePresets) button.onclick = () => {
  for (const cb of outcomeFilters) cb.checked = presetIncludes(button,cb);
  if (lastData) draw(lastData);
};
for (const cb of outcomeFilters) cb.onchange = () => { if (lastData) draw(lastData); };
$('gridOn').onchange = () => {
  gridPreferences.set(view === 'bottom',$('gridOn').checked);
  if (lastData) draw(lastData);
};
$('resetLayers').onclick = () => {
  if (!lastData) return;
  hiddenComponents.clear();
  buildTree.visibility();
  for (const cb of $('toggles').querySelectorAll('input[type=checkbox]')) cb.checked = cb.defaultChecked;
  srcOn.clear();
  delete $('srcToggles').dataset.sources;
  gridPreferences.clear();
  ghostPreference = undefined;
  $('ghostRays').checked = !!lastData.report.ghost_order;
  setIssues('Ghost rays',[]);
  redrawRayLayers();
  drawMeasures();
  if (selected?.kind === 'ray') renderInspect();
};
for (const id of ['chiefOn','edgeOn','diffractedOn']) $(id).onchange = redrawRayLayers;
for (const id of ['hardwareOn','vendorBodies','labelsOn','sourcesOn','realSizes']) $(id).onchange = () => { if (lastData) draw(lastData); };
