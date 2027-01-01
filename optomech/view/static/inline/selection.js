let mode = 'select', snapping = true;
$('measuresOn').onchange = () => {
  if (!$('measuresOn').checked && !$('measureOptions').hidden) setMode('select');
  drawMeasures();
};
const snapKey = 'optomech.snapping';
try { snapping = localStorage.getItem(snapKey) !== 'off'; } catch {}
function setSnapping(enabled) {
  snapping = enabled;
  updatePickTools();
  openPicker.updateSnap();
  refreshDrag();
}
$('snapBtn').onclick = () => {
  setSnapping(!snapping);
  try { localStorage.setItem(snapKey,snapping ? 'on' : 'off'); } catch {}
};
addEventListener('storage', e => {
  if (e.key === snapKey) setSnapping(e.newValue !== 'off');
});
addEventListener('keydown', e => {
  if (e.key.toLowerCase() !== 's' || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.isComposing ||
      e.target.closest?.('textarea,input:not([type=checkbox]):not([type=radio]),select,[contenteditable],#profileDialog,#mountPanel') ||
      document.querySelector('dialog:modal,:popover-open')) return;
  e.preventDefault();
  if (!e.repeat) $('snapBtn').click();
});
const MODE_HINT = { distance: 'Distance: click two points', angle: 'Angle: click three points (the angle is at the second)',
  height: 'Height: click a point (z above the table top)', note: 'Note: click an element, a ray or the table to pin a note' };
function updatePickTools() {
  if (!stepped(shown)) {
    const action = view === 'schematic' ? 'Drag to select · drag parts to move' :
      view === 'persp' ? 'Drag to orbit · click cube for plane views' :
      'Drag to select · move in '+[...'XYZ'].filter((_,i) => !planes[view][0][i]).join('')+' · 3D to orbit';
    $('hint').textContent = (lastData?.editor ? action : view === 'persp' ? 'Drag to orbit' : 'Click cube for plane views') +
      ' Right-drag to pan ? for commands';
  }
  const schematic = view === 'schematic', snap = $('snapBtn');
  snap.setAttribute('aria-pressed',String(snapping));
  snap.querySelector('span').textContent = snapping ? 'on' : 'off';
  $('modehint').style.display = mode === 'select' ? 'none' : 'block';
  $('modehint').textContent = schematic
    ? (mode === 'note' ? 'Pin to an element or source centre. Switch views for surface, ray or table notes.'
      : 'Pick element or source centres. Measurements use 3D bench coordinates.')
    : (MODE_HINT[mode] || '') + (['distance','angle','height'].includes(mode)
      ? (snapping ? ' Centres · Alt for surface' : ' Linked surfaces') + ' · Ctrl/⌘ for fixed' : '');
}
function setMode(m) {
  mode = m;
  const measuring = ['distance','angle','height'].includes(m);
  if (measuring && !$('measuresOn').checked) {
    $('measuresOn').checked = true;
    drawMeasures();
  }
  $('measureOptions').hidden = !measuring;
  $('measureTools').classList.toggle('on',measuring);
  const modeName = measuring ? m[0].toUpperCase()+m.slice(1) : 'Measure';
  $('measureTools').querySelector('span').textContent = modeName;
  $('measureTools').setAttribute('aria-label',modeName);
  $('moreTools').classList.toggle('on',m === 'note');
  if (pending.length) { pending = []; drawMeasures(); }
  document.querySelectorAll('button[data-mode]').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  updatePickTools();
  renderer.domElement.style.cursor = m === 'select' ? '' : 'crosshair';
}
document.querySelectorAll('button[data-mode]').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));

let down = null, beamReference;
renderer.domElement.tabIndex = -1;
for (const type of ['pointerdown','pointerup']) renderer.domElement.addEventListener(type,e => {
  if (!e.button && mode === 'select' && !$('partDialog').open) renderer.domElement.focus({preventScroll:true});
},true);
renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || e.button !== 0) return;  // a drag orbits
  if ($('partDialog').open) return openPicker.place(e);
  const p = pickAt(e, !!pointCount[mode] && (view === 'schematic' || (snapping && !e.altKey)));
  if (mode === 'select') {
    const target = document.querySelector('#opticTools details[open] select[data-pick-centre]');
    if (target) {
      if (p?.kind === 'element' && p.name !== selected?.name) select(p);
      else if (p?.point && view !== 'schematic') {
        target.dispatchEvent(new CustomEvent('targetpoint',{detail:p.point.toArray()}));
      }
      return;
    }
    if (p?.kind === 'ray') {
      const rays = draftRays || lastData;
      beamReference = {rays,id:p.id,bounce:p.bounce,segment:p.segment};
    }
    if (p?.kind === 'element' || p?.kind === 'source') pickSelection(p,e);
    else select(p?.kind === 'ray' ? p : null);
  }
  else if (mode === 'note') { if (p) startNote(p); }
  else if (p) measurePick(p, snapping && !e.altKey, e.ctrlKey || e.metaKey);
});
let hoverQueued = null;
renderer.domElement.addEventListener('pointermove', e => {
  if (e.buttons || $('partDialog').open) return;
  if (!hoverQueued) requestAnimationFrame(() => { const ev = hoverQueued; hoverQueued = null; const p = pickAt(ev); setHover(p && p.kind !== 'ray' ? p : null); renderer.domElement.title = p && p.kind === 'ray' ? `ray ${p.id}` : (p && p.name) || ''; });
  hoverQueued = e;
});
renderer.domElement.addEventListener('pointerleave', () => setHover(null));
addEventListener('keydown', e => {
  if (e.defaultPrevented || document.querySelector('dialog:modal,#partDialog[open],:popover-open') || e.target.closest?.('textarea,input,select,#profileDialog,#mountPanel') || drag) return;
  if (e.key === 'Escape' && $('moveDialog')?.open) { $('moveDialog').close(); return; }
  if (e.key === 'Escape' && mountUI.isOpen()) { mountUI.close(); return; }
  const k = e.key.toLowerCase();
  if (saving) return;
  if (e.metaKey || e.ctrlKey) {
    if (e.shiftKey && k === 'p' && lastData?.editor) { e.preventDefault(); showCommands(); }
    return;
  }
  if (k === 'l' && !e.altKey && !e.shiftKey && !e.isComposing && lastData?.editor) {
    e.preventDefault();
    if (!e.repeat) locks.toggle();
  }
  else if (k === 'escape') { setMode('select'); select(null); }
  else if (k === 'd') setMode('distance'); else if (k === 'a') setMode('angle'); else if (k === 'h') setMode('height');
  else if (k === 'n') setMode('note'); else if (k === 'f') fit();
  else if (viewControls.keys.has(k)) setView(viewControls.keys.get(k));
  else if (stepped(shown) && (k === 'arrowleft' || k === 'arrowright')) stepBy(k === 'arrowleft' ? -1 : 1);
});
