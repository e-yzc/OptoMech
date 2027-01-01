// ------------------------------------------------------------------ notes
let notes = [], notesFile = '', notesError = '', selectedNote = null;
const editing = new Map();  // id -> draft text and the original revision, even across redraws
let notesSeq = 0, pendingNotes = 0;
async function loadNotes() {
  const s = ++notesSeq;  // a reply for a step no longer shown (a newer read was made) is dropped
  let j = null, error = '';
  try { j = await getJSON(`./api/notes?${stepQ().slice(1)}`); } catch (e) { if (e.stale) return; error = e.message; }
  if (s !== notesSeq) return;
  notesError = error;
  setIssues('Notes',error ? [{text:error,error:true}] : []);
  notes = (j && j.notes) || []; if (j) notesFile = j.file;
  drawNotes(); renderNotes();
}
function anchorText(n) {
  const a = n.anchor || {};
  if (a.element) return `on ${a.element} at (${(a.offset_mm ?? [0, 0, 0]).map(v => num(v, 4)).join(', ')}) mm in its frame`;
  if (a.ray) return `on ray ${a.ray.id}, segment ${a.ray.bounce}, t ${a.ray.t}` + (n.ray_now !== undefined ? ` (now ray ${n.ray_now}: launched nearest to it, ${num(n.ray_off_mm, 3)} mm off)` : '');
  if (a.point_mm) return `at (${a.point_mm.map(v => num(v)).join(', ')}) mm`;
  return '';
}
function visibleNotes() { return notes.filter(n => n.here === undefined || n.here); }
function drawNotes() {
  disposeGroup(noteGroup); noteGroup.clear();
  if (!lastData) return;  // no bench drawn (a step without one): its notes are listed, not pinned
  visibleNotes().forEach(n => {
    if (!n.at_mm) return;
    const div = h('div', { class: 'pin' + (n.resolved ? ' resolved' : '') + (n.orphaned ? ' orphan' : '') + (selectedNote === n.id ? ' sel' : ''), title: n.text, text: `${n.id} ${n.text.split('\n')[0].slice(0, 32)}` });
    div.addEventListener('pointerdown', e => e.stopPropagation());
    div.addEventListener('click', e => { e.stopPropagation(); revealNote(n); });
    const at = place(n.at_mm);
    const obj = new CSS2DObject(div);
    obj.position.set(...at); obj.center.set(0, 1); noteGroup.add(obj);
    const dot = new THREE.Mesh(new THREE.SphereGeometry(1, 10, 8), new THREE.MeshBasicMaterial({ color: n.resolved ? 0x6c7380 : 0xffd166, depthTest: false }));
    dot.position.set(...at); dot.scale.setScalar(markerSize() * 0.8); dot.renderOrder = 12; noteGroup.add(dot);
  });
  const open = visibleNotes().filter(n => !n.resolved).length;
  $('noteCount').style.display = open ? '' : 'none'; $('noteCount').textContent = open;
}
function notesFor(pred) {
  const list = visibleNotes().filter(pred);
  if (!list.length) return h('p', { class: 'meta', text: 'No notes pinned here.' });
  return h('div', {}, list.map(n => h('button',{class:'btn noteLink',onclick:()=>revealNote(n),
    text:(n.resolved ? 'Resolved · ' : '')+n.text,title:'Open in Notes'})));
}
function revealNote(n) {
  selectedNote = n.id;
  $('noteFilter').value = n.resolved ? 'resolved' : 'open';
  if (!selectionNames.includes(n.anchor?.element)) $('noteSelection').checked = false;
  switchTab('notes');
  renderNotes();
  drawNotes();
  $('notesList').querySelector('.note.sel')?.scrollIntoView({block:'nearest'});
}
function noteCard(n) {
  const card = h('div', { class: 'note' + (n.resolved ? ' resolved' : '') + (selectedNote === n.id ? ' sel' : '') });
  const text = h('div', { class: 't', text: n.text || '(empty)' });
  const meta = h('div', { class: 'a', text: `${n.id} ${anchorText(n)}${n.step !== undefined ? ' step ' + n.step : ''}${n.orphaned ? ' its anchor is gone: shown where it was' : ''} ${n.updated || n.created}` });
  const openEdit = () => {
    // The text typed is kept in `editing` until the server stored it: a redraw of the notes (a scene saved, the notes
    // read again) opens the form again with it, and a failed save shows why next to it.
    const draft = editing.get(n.id) ?? { text: n.text, revision: n.revision };
    const ta = h('textarea'); ta.value = draft.text;
    editing.set(n.id, draft);
    updateDocumentState();
    ta.addEventListener('input', () => { draft.text = ta.value; });
    const err = h('div', { class: 'diag', style: 'display:none' });
    card.replaceChildren(ta, err, h('div', { class: 'row', style: 'margin-top:6px' },
      h('button', { class: 'btn primary', text: 'Save', onclick: async () => {
        const text = ta.value;
        if (await noteOp('update', { id: n.id, revision: draft.revision, text }, { err }) && editing.get(n.id) === draft && draft.text === text) { editing.delete(n.id); updateDocumentState(); renderNotes(); }
      } }),
      h('button', { class: 'btn', text: 'Cancel', onclick: () => { editing.delete(n.id); updateDocumentState(); renderNotes(); } })));
    return ta;
  };
  const edit = h('button', { class: 'btn', text: 'Edit', onclick: () => openEdit().focus() });
  const ref = { id: n.id, revision: n.revision };
  const res = h('button', { class: 'btn', text: n.resolved ? 'Reopen' : 'Resolve', onclick: () => noteOp('update', { ...ref, resolved: !n.resolved }) });
  const del = h('button', { class: 'btn danger', text: 'Delete', onclick: () => { if (confirm(`Delete note ${n.id}?`)) noteOp('delete', ref); } });
  const go = h('button', { class: 'btn', text: 'Show', onclick: () => {
    if (n.at_mm) {
      const centre = new THREE.Vector3(...place(n.at_mm));
      camera.position.add(centre.clone().sub(controls.target));
      controls.target.copy(centre);
      controls.update();
    }
    if (!n.orphaned && n.anchor?.element) select({
      kind:lastData?.sources.some(s=>s.name===n.anchor.element) ? 'source' : 'element',name:n.anchor.element });
    else if (!n.orphaned && n.anchor && n.anchor.ray) select({ kind: 'ray', id: n.ray_now ?? n.anchor.ray.id, bounce: n.anchor.ray.bounce, branch: n.anchor.ray.branch, t: n.anchor.ray.t });
    selectedNote = n.id; drawNotes(); renderNotes();
  } });
  const target = n.anchor?.element || (n.anchor?.ray ? 'Ray '+n.anchor.ray.id : 'Bench point');
  card.append(h('strong',{text:target+(n.orphaned ? ' · Missing anchor' : n.resolved ? ' · Resolved' : '')}),
    text, ...section('Anchor details',meta), h('div', { class: 'row', style: 'margin-top:6px' }, go, edit, res, del));
  if (editing.has(n.id)) openEdit();
  return card;
}
$('noteFilter').onchange = $('noteSelection').onchange = renderNotes;
function matchesNote(n,status,selectedNames) {
  return (!selectedNames || selectedNames.includes(n.anchor?.element)) &&
    (status === 'all' || !!n.resolved === (status === 'resolved'));
}
function renderNotes() {
  $('notesSummary').textContent = '';
  const list = $('notesList'); list.replaceChildren();
  if (notesError) { list.append(h('div', { class: 'diag', text: notesError })); drawTicks(); return; }
  const scope = $('noteSelection').checked ? selectionNames : null;
  const filtered = notes.filter(n=>matchesNote(n,$('noteFilter').value,scope));
  const here = filtered.filter(n=>n.here !== false), other = filtered.filter(n=>n.here === false);
  $('notesSummary').textContent = here.length+' of '+visibleNotes().length;
  $('notesSummary').title = notesFile;
  if (!here.length) list.append(h('p', {class:'meta',text:scope && !scope.length
    ? 'Select a component to see its notes.' : !notes.length
    ? 'Choose Pin note, then click a component in the viewer.' : 'No matching notes on this step.'}));
  here.sort((a,b)=>Number(!!a.resolved)-Number(!!b.resolved)).forEach(n=>list.append(noteCard(n)));
  if (other.length) {
    list.append(h('h2', { text: 'Notes of other steps' }));
    other.forEach(n => list.append(h('div', { class: 'note' + (n.resolved ? ' resolved' : '') }, h('div', { class: 't', text: n.text }),
      h('div', { class: 'row' }, h('span', { class: 'a', text: `${n.id} step ${n.step}` }), h('button', { class: 'btn', text: `Go to step ${n.step}`, onclick: () => goStep(n.step) })))));
  }
  const sessionNotes = $('sessionNotes');
  if (sessionNotes) sessionNotes.replaceChildren(notesFor(()=>true));
  drawTicks();
}
let draft = null;
function startNote(hit) {
  const p = physicalPick(hit, false);
  if (!p) return;
  let anchor, what;
  if (p.kind === 'element' || p.kind === 'source') { anchor = { element: p.name, at_mm: p.point.toArray() }; what = `${p.name}${p.role ? ' (' + p.role + ')' : ''}`; }
  else if (p.kind === 'ray') {
    anchor = { ray: { id: p.id, bounce: p.bounce, branch: p.branch, t: p.t } };
    what = `ray ${p.id}, segment ${p.bounce}` + (p.branch ? ` at (${p.point.toArray().map(v => num(v)).join(', ')}) mm` : '');
  }
  else { anchor = { point_mm: p.point.toArray() }; what = `point (${p.point.toArray().map(v => num(v, 4)).join(', ')})`; }
  // The draft keeps the step and scene version it was pinned on: saved later, it goes to that bench, not to the one
  // shown at the time (the server refuses a scene file traced again since).
  const step = stepped(shown) ? stepped(shown).step : null;
  const ta = h('textarea', { placeholder: 'What you see, what to change…' });
  ta.value = draft?.textarea.value ?? '';  // repinning changes the location and preserves unsaved text
  const mine = { note: { anchor, point_mm: p.point.toArray(), ...(step !== null ? { step } : {}) }, step, version: shownVersion, textarea: ta };
  draft = mine;
  switchTab('notes');
  const err = h('div', { class: 'diag', style: 'display:none' });
  const close = () => { if (draft === mine) { $('noteForm').replaceChildren(); draft = null; updateDocumentState(); } };
  $('noteForm').replaceChildren(h('div', { class: 'card' }, h('h3', { text: `New note on ${what}${step !== null ? ' (step ' + step + ')' : ''}` }), ta, err,
    h('div', { class: 'row', style: 'margin-top:6px' },
      h('button', { class: 'btn primary', text: 'Save', onclick: async () => {
        if (await noteOp('create', { ...mine.note, text: ta.value }, { step: mine.step, version: mine.version, err })) close();  // kept until stored
      } }),
      h('button', { class: 'btn', text: 'Cancel', onclick: close }))));
  ta.focus();
  setMode('select');
}
// One edit of the notes. at.step: the step it is made on (default: the step shown); at.version: the scene version a
// new note was pinned on; at.err: an element next to the form that shows why the edit was not stored (else an alert).
// True once the server stored it; the notes shown are then read again for the step shown.
async function noteOp(op, note, at = {}) {
  const shownStep = stepped(shown) ? stepped(shown).step : null;
  const step = at.step !== undefined ? at.step : shownStep;
  const q = new URLSearchParams();
  if (step !== null) q.set('step', step);
  const ver = at.version !== undefined ? at.version : step === shownStep ? shownVersion : null;  // what it is placed on
  if (ver) q.set('version', ver);
  if (at.err) at.err.style.display = 'none';
  let j;
  pendingNotes++;
  try {
    j = await getJSON('./api/notes?' + q, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ op, note }) });
    if (j.error) throw new Error(j.error);
  } catch (e) {
    const why = 'The note was not stored: ' + e.message;
    setIssues('Notes',[{text:why,error:true}]);
    if (at.forClose) throw Error(why);
    if (at.err) { at.err.textContent = why; at.err.style.display = ''; }
    return false;
  } finally {
    pendingNotes--;
  }
  const now = stepped(shown) ? stepped(shown).step : null;
  if (j.note?.id) selectedNote = j.note.id;
  if (op === 'create' && step === now) {
    $('noteFilter').value = 'open';
    if (!selectionNames.includes(note.anchor?.element)) $('noteSelection').checked = false;
  }
  if (j.stale) return true;  // stored; the bench drawn is older than the server's: getJSON loads it and its notes again

  if (step === now && ver === shownVersion) { ++notesSeq; notesError = ''; setIssues('Notes',[]); notes = j.notes; drawNotes(); renderNotes(); }
  else await loadNotes();  // stored on another step than the one shown: place the notes on this one
  if (lastData) tree(lastData);
  if (selected) renderInspect();
  return true;
}
