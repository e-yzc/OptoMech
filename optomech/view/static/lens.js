const db = {},
  $ = id => document.getElementById(id),
  fixed = (n, d = 4) => n == null ? '—' : (Math.abs(n) < .5 * 10 ** (-d) ? 0 : n).toFixed(d);
let key = 'initial',
  trial = false,
  review = false,
  mode = 'Prescription',
  sample = 1,
  r = 1,
  c = 3,
  fields = 'Both',
  rays = true,
  dims = true,
  mesh = true,
  zoom = 1,
  side = 'Analysis',
  mobile = false,
  scale = 0,
  historyList = [],
  future = [],
  height = 0;
let cur, draft, k, s, t;
const b = (v, code, cl = '', disabled = false, title = '') => '<button class="' + cl + '" onclick="' + code + '" ' + (
  disabled ? 'disabled' : '') + ' title="' + title + '">' + v + '</button>';

function menu(name, list, unavailable = '') {
  return '<details><summary>' + name + '</summary><div class="menu">' + list.map(([label, code, hot, reason = unavailable]) =>
    b(label + (hot ? '<small>' + hot + '</small>' : ''), 'closeMenus();' + code, '', !!reason, reason)).join('') + '</div></details>'
}

function closeMenus() {
  document.querySelectorAll('details[open]').forEach(e => e.open = false)
}

function options(arr, value, code, lab, selected = false) {
  return '<select ' + (selected ? 'id="current" ' : '') + 'aria-label="' + lab + '" onchange="' + code + '">' + arr.map(([n, x]) => '<option value="' + n + '" ' + (
    value == n ? 'selected' : '') + '>' + x + '</option>').join('') + '</select>'
}

function table(head, rows, cl = '') {
  return '<table class="' + cl + '"><thead><tr>' + head.map(x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    rows.map(row => '<tr>' + row.map(x => '<td>' + x + '</td>').join('') + '</tr>').join('') + '</tbody></table>'
}

function choose(x) {
  sample = x;
  draw()
}

function selectCell(i, j, focus = false) {
  r = i;
  c = j;
  draw();
  let e = $('current');
  if (focus && e) e.focus({
    preventScroll: true
  });
  e?.scrollIntoView({
    block: 'nearest',
    inline: 'nearest'
  })
}

function optimize() {
  side = 'Optimize';
  mobile = true;
  draw()
}

function keep() {
  if (!review || failedTrial()) return;
  let sol = draft.solution;
  const next = {}
  for (const [id, pair] of Object.entries(bounds)) {
    const defaults = automaticRange(db[sol].p, id)
    next[id] = pair.map((value, j) => manualBounds[id]?.[j] ? value : defaults[j])
  }
  side = 'Optimize'
  clearTrial()
  change(sol, {bounds:next}, 'accepted optimization')
}

function clearTrial() {
  draft.verifying?.controller.abort()
  draft.refining?.abort()
  delete draft.refining
  delete draft.refineError
  delete draft.solveRequest
  delete draft.verifying
  delete draft.solution
  delete draft.baseline
  delete draft.run
}

function discard() {
  delete db[draft.solution]
  clearTrial()
  trial = review = false;
  side = 'Analysis';
  mobile = false;
  draw()
}

function show(x) {
  side = x;
  mobile = true;
  draw()
}

function floatPlot() {
  $('float').hidden = !$('float').hidden;
  draw()
}

function setZoom(n) {
  zoom = Math.min(4, Math.max(1, n));
  draw()
}

function plots() {
  return '<div class="strip">Spot diagrams <small>RMS radius (µm)</small>' + b($('float').hidden ? 'Float ↗' : 'Dock',
      'floatPlot()', 'push solid') + '</div>' + ($('float').hidden ? spots() :
      '<div class="info">Spot diagrams in floating window</div>') +
    '<div class="line">Centroid origin <span class="push">' + span() + ' µm across</span>' + options([
      [0, 'Auto'],
      [1, '1 µm'],
      [5, '5 µm'],
      [10, '10 µm'],
      [50, '50 µm'],
      [200, '200 µm'],
      [600, '600 µm']
    ], scale, 'scale=+this.value;draw()', 'Spot width') + '</div>'
}
const cols = ['Surf.', 'Interface', 'Type', 'Radius', 'Thickness', 'Medium after', 'Diameter', 'Conic', 'Vertex X'],
  letters = 'RTMDK';
let labels = {},
  limits = {},
  glasses = []

function getRows(p) {
  return Array.from({
    length: p.N
  }, (_, i) => Object.fromEntries([...letters, 'A'].map(a => [a, p[a + (i + 1)]])))
}

function pack(rows, base) {
  let p = {
    unassigned: base.unassigned,
    adaptive: base.adaptive,
    spec: base.spec,
    name: base.name,
    pupil: base.pupil,
    stop: base.stop,
    rays: counts[0],
    N: rows.length
  };
  rows.forEach((f, i) => {
    for (let a of letters) p[a + (i + 1)] = f[a]
    if (f.A) p['A' + (i + 1)] = f.A
  });
  return p
}

function track(p = cur.p) {
  return getRows(p).reduce((x, f) => x + f.T, 0)
}

function parameterValue(p, id) {
  if (!id.startsWith('A')) return p[id]
  const [term, surface] = id.split('_')
  return p['A' + surface]?.[Number(term.slice(1)) / 2 - 1] ?? 0
}

function parameterText(id, v) {
  return id.startsWith('A') ? v.toExponential(5) : fixed(v)
}

function automaticRange(p, id) {
  const v = parameterValue(p, id), a = id[0]
  if (a === 'A') {
    const [term, i] = id.split('_')
    // A 10 µm sag change at the clear edge gives even zero terms a useful range.
    const h = Math.max(.3 * Math.abs(v), .01 / (p['D' + i] / 2) ** Number(term.slice(1)))
    return [v - h, v + h].map(x => +x.toPrecision(7))
  }
  const h = a === 'K' ? 2 : Math.max(.1, Math.abs(v) * .3)
  const lo = a === 'T' ? Math.max(0, v - h) : a === 'R' && v > 0 ? Math.max(v / 2, v - h) : v - h
  const hi = a === 'R' && v < 0 ? Math.min(v / 2, v + h) : v + h
  return [Math.min(v, +lo.toPrecision(9)), Math.max(v, +hi.toPrecision(9))]
}

function refresh() {
  let p = cur.p;
  r = Math.min(r, p.N + 1);
  labels = {};
  limits = {}
  for (let i = 1; i <= p.N; i++)
    for (let a of ['R', 'T', 'K']) {
      if (a !== 'T' && p['R' + i] === null) continue
      let id = a + i
      labels[id] = 'S' + i + ' ' + (a === 'R' ? 'radius' : a === 'K' ? 'conic' : i === p.N ? 'image gap' : 'thickness')
      limits[id] = automaticRange(p, id)
    }
  for (let i = 1; i <= p.N; i++) {
    if (!p['A' + i]) continue
    for (let order = 2; order <= 16; order += 2) {
      const id = 'A' + order + '_' + i
      labels[id] = 'S' + i + ' A' + order + ' (mm<sup>−' + (order - 1) + '</sup>)'
      limits[id] = automaticRange(p, id)
    }
  }
  for (let id in bounds)
    if (!labels[id]) delete bounds[id]
  for (const id in manualBounds)
    if (!bounds[id]) delete manualBounds[id]
  if (!cur.rows.length) $('float').hidden = true
}

function variable() {
  let id = ({
    3: 'R',
    4: 'T',
    7: 'K'
  } [c] || '_') + r;
  return labels[id] ? id : null
}

function defaultPlan() {
  return {
    bounds: {},
    manualBounds: {},
    goals: [{
      measure: 'rms_radius_mm',
      target: 0,
      weight: 1
    }],
    custom: false,
    formula: 'worst + 0.2 * mean',
    strategy: 'active-set',
    solveMode: 'full',
    pupilPlan: {
      allowClip: false,
      minHits: 90,
      minPower: 80,
      penalty: .02
    }
  }
}

function optimizer() {
  return {bounds, manualBounds, formula, goals, custom, strategy, solveMode, pupilPlan, tol, environment}
}

function snapshot() {
  return structuredClone({key, ...optimizer(), counts, r, c})
}

function restore(state) {
  if (key !== state.key || JSON.stringify(tol) !== JSON.stringify(state.tol)) resetReport();
  ({
    key,
    bounds,
    manualBounds,
    formula,
    goals,
    custom,
    strategy,
    solveMode,
    pupilPlan,
    tol,
    environment,
    counts,
    r,
    c
  } = state)
}

// One history item per edit session, even when an input emits many events.
let editingHistoryInput = null
function rememberEdit(action, input = null) {
  if (input && input === editingHistoryInput) return
  editingHistoryInput = input
  if (input) input.addEventListener('blur', () => {
    if (editingHistoryInput === input) editingHistoryInput = null
  }, {once:true})
  const old = snapshot()
  historyList.push({...old, action})
  future = []
  historyLabels()
  return old
}

function historyLabels() {
  for (const [code, title, stack] of [['undo()', 'Undo', historyList], ['undo(true)', 'Redo', future]]) {
    for (const button of document.querySelectorAll('button[onclick$="' + code + '"]')) {
      button.title = title + (stack.length ? ' ' + stack.at(-1).action : '')
      button.disabled = review || !stack.length
    }
  }
}

function change(next, updates = {}, action = 'prescription change') {
  if (next !== key) {
    const old = rememberEdit(action)
    restore(structuredClone({
      ...old,
      ...updates,
      key: next
    }))
  }
  trial = review = false;
  draw();
  reveal()
}

function undo(redo = false) {
  if (review) return;
  let a = redo ? future : historyList,
    z = redo ? historyList : future;
  if (a.length) work(async () => {
    const {key:id, counts:nextCounts} = a.at(-1)
    const old = db[id]
    if (old.p.rays !== nextCounts[0] || old.checked && old.rays !== nextCounts[2]) db[id] = await api('trace', {
      environment: a.at(-1).environment,
      p: {
        ...old.p,
        rays: nextCounts[0]
      }
    });
    editingHistoryInput = null
    const previous = a.pop()
    z.push({...snapshot(), action:previous.action})
    if (old.checked && (custom !== previous.custom ||
        JSON.stringify(pupilPlan) !== JSON.stringify(previous.pupilPlan))) {
      old.stale = true
      delete old.pupil
    }
    restore(previous)
    draw();
    reveal()
  })
}

function reveal() {
  let el = $('current');
  if (el) el.scrollIntoView({
    block: 'nearest',
    inline: 'nearest'
  })
}

function showTable() {
  mode = 'Prescription';
  mobile = false
}

function pick(i, j = 3) {
  showTable();
  selectCell(i, j, true)
}

function newDoc() {
  parent.workspaceAction('lens')
}

function loadFile() {
  parent.workspaceAction('o')
}

function download() {
  if (review) return;
  work(async () => {
    let out = await api('export', documentData()),
      a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([out.text], {
      type: 'application/yaml'
    }));
    a.download = file || cur.p.name.replace(/[^a-z0-9_-]/gi, '_') + '.yaml';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000)
  })
}
const defaults = {
  waves: [486.1, 587.6, 656.3],
  fields: [
    [0, 0],
    [2, 0]
  ],
  ww: [1, 1, 1],
  fw: [1, 1],
  primary: 2
}
let waves, angles, colors, spec, prevSpec, spotWidth
const bundles = () => angles.length * waves.length,
  fieldLabel = i => angles[i].map(v => v + '°').slice(0, angles[i][1] ? 2 : 1).join(', '),
  fieldOptions = () => angles.map((_, i) => [i, fieldLabel(i)])
const fieldColor = i => ['var(--field0,#ffca70)', 'var(--field1,#78d5ff)', 'var(--field2,#98e1ad)', 'var(--field3,#fc9a97)', 'var(--field4,#d8b3ff)', 'var(--field5,#42ede5)', 'var(--field6,#ff83c8)', 'var(--field7,#c4e856)'][i] ||
  'hsl(' + ((i * 137.508) % 360) + ' 86% var(--field-lightness,74%))'

function meridian(i) {
  let [a, b] = angles[i].map(v => Math.tan(v * Math.PI / 180))
  return Math.sign(a || b) * Math.atan(Math.hypot(a, b))
}

function syncSpec() {
  spec = cur.p.spec || defaults;
  waves = spec.waves;
  angles = spec.fields
  colors = waves.map(w => w < 460 ? 'var(--field4,#baa8ff)' : w < 505 ? 'var(--field1,#77c5ff)' : w < 565 ? 'var(--field2,#8fe3ad)' : w < 610 ? 'var(--field0,#ffd177)' : 'var(--field3,#ff9289)')
  if (JSON.stringify(spec) !== prevSpec) {
    sample = spec.primary - 1;
    channel = -1;
    prevSpec = JSON.stringify(spec)
  }
  spotWidth = 0
}

function spots() {
  return '<div class="spots" style="grid-template-columns:max-content repeat(' + waves.length +
    ',minmax(74px,1fr));grid-template-rows:auto repeat(' + angles.length +
    ',minmax(max-content,1fr))"><small>X, Y</small>' + waves.map((w, i) => '<span class="waveHead" style="color:' + colors[
      i] + '">' + w + ' nm</span>').join('') + angles.map((_, i) => '<span class="fieldHead">' + fieldLabel(i) + '</span>' +
      waves.map((w, j) => spot(i * waves.length + j)).join('')).join('') + '</div>'
}

function span() {
  if (scale || spotWidth) return scale || spotWidth
  let width = .01
  for (let design of review && conditionNumber() < 0 ? [draft.baseline ?? draft, db[draft.solution]] : [displayedTrace()])
    for (let row of design.rows) {
      for (let [x, y] of row.pts) width = Math.max(width, 2.25 * Math.abs(x), 2.25 * Math.abs(y))
      if (!row.pts.length) width = Math.max(width, 3 * row.r)
    }
  let base = 10 ** Math.floor(Math.log10(width))
  return spotWidth = +(base * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v * base >= width)).toPrecision(5)
}

function settings() {
  if (review) return
  pop('<form id="settings" onsubmit="event.preventDefault();saveSettings()"><h2>System settings</h2>' +
    '<div class="line">Prescription title <input id="name" aria-label="Prescription title" value="' +
    escapeHTML(cur.p.name) +
    '"></div><div class="line">File <span class="num filename">' + escapeHTML(file || 'Untitled') +
    '</span><small>Rename in Home</small></div><div class="line">Entrance pupil (mm) <input aria-label="Entrance pupil (mm)" type="number" required id="pupil" min="0.001" step="any" value="' +
    cur.p.pupil + '"></div><div class="strip">Field angles' + b('+ Field', 'addSpec(0)', 'solid push') + '</div>' + table(
      ['X (°)', 'Y (°)', 'Weight', ''], [], 'fdata') + '<div class="strip">Wavelengths' + b('+ Wavelength', 'addSpec(1)',
      'solid push') + '</div>' + table(['λ (nm)', 'Weight', 'Primary', ''], [], 'wdata') +
    '<p id="specError" class="gold" role="alert"></p><div class="line">' + b('Cancel', 'closeDialog()', 'solid push') +
    '<button class="action" type="submit">Apply</button></div></form>')
  document.querySelectorAll('#settings button[onclick]').forEach(el => el.type = 'button')
  angles.forEach((f, i) => addSpec(0, [...f, spec.fw[i]], false, i))
  waves.forEach((w, i) => addSpec(1, [w, spec.ww[i]], i === spec.primary - 1, i))
  $('settings').onchange = e => {
    if (e.target.name === 'primary') $('specError').textContent = ''
  }
}

function addSpec(w, data = w ? ['', 1] : ['', 0, 1], primary = false, origin = -1) {
  let body = document.querySelector(w ? '.wdata tbody' : '.fdata tbody'),
    row = body.insertRow()
  row.dataset.origin = origin
  data.forEach((v, i) => row.insertCell().innerHTML = '<input required type="number" step="any" aria-label="' + (w ? [
    'Wavelength nm', 'Spectral weight'
  ] : ['Field X', 'Field Y', 'Field weight'])[i] + '" value="' + v + '" ' + (i === data.length - 1 ? 'min="0"' : w ?
    'min="0.001"' : 'min="-89.999" max="89.999"') + '>')
  if (w) row.insertCell().innerHTML = '<input aria-label="Primary wavelength" type="radio" name="primary" ' + (primary ?
    'checked' : '') + '>'
  row.insertCell().innerHTML = '<button type="button" onclick="removeSpec(this)">×</button>'
  labelSpecRows(body)
  if (origin < 0) row.querySelector('input').focus()
}

function labelSpecRows(body) {
  const name = body.closest('.wdata') ? 'wavelength' : 'field'
  Array.from(body.rows).forEach((row, i) => {
    for (const input of row.querySelectorAll('input')) {
      input.dataset.label ||= input.getAttribute('aria-label')
      input.setAttribute('aria-label', input.dataset.label + ' row ' + (i + 1))
    }
    const remove = row.querySelector('button')
    remove.disabled = body.rows.length === 1
    remove.title = remove.disabled ? 'Keep at least one ' + name : 'Remove ' + name + ' ' + (i + 1)
    remove.setAttribute('aria-label', remove.title)
  })
}

function removeSpec(el) {
  let row = el.closest('tr'),
    body = row.parentNode
  if (body.rows.length <= 1) return
  const wasPrimary = !!row.querySelector(':checked')
  const next = row.nextElementSibling || row.previousElementSibling
  row.remove()
  labelSpecRows(body)
  if (wasPrimary) {
    $('specError').textContent = 'Primary wavelength removed. Choose a new primary wavelength before applying.'
    next.querySelector('[name=primary]').focus()
  } else next.querySelector('input').focus()
}

function saveSettings() {
  let read = cl => Array.from(document.querySelectorAll(cl + ' tbody tr'), tr => Array.from(tr.querySelectorAll(
    'input[type=number]'), e => +e.value))
  let f = read('.fdata'),
    w = read('.wdata'),
    primary = 1 + Array.from(document.getElementsByName('primary')).findIndex(e => e.checked)
  if (!primary) {
    $('specError').textContent = 'Choose a primary wavelength before applying.'
    document.querySelector('#settings [name=primary]').focus()
    return
  }
  let data = {
    fields: f.map(a => a.slice(0, 2)),
    fw: f.map(a => a[2]),
    waves: w.map(a => a[0]),
    ww: w.map(a => a[1]),
    primary
  }
  if (new Set(data.waves).size !== w.length || new Set(data.fields.map(String)).size !== f.length || !data.fw.some(
    Boolean) || !data.ww.some(Boolean)) return $('specError').textContent =
    'Use unique fields and wavelengths with positive total weights.'
  let p = {
    ...cur.p,
    spec: data,
    name: $('name').value.trim() || 'Untitled',
    pupil: +$('pupil').value
  }
  // A row keeps its identity through edits. Deleted references must never become wildcards.
  let origins = cl => Array.from(document.querySelectorAll(cl + ' tbody tr'), tr => +tr.dataset.origin)
  let fields = origins('.fdata'),
    channels = origins('.wdata'),
    nextGoals = structuredClone(goals)
  for (let g of nextGoals) {
    if (g.field_index >= 0) g.field_index = fields.indexOf(g.field_index)
    if (g.wavelength_nm != null) {
      let index = waves.indexOf(g.wavelength_nm)
      g.wavelength_nm = index < 0 ? -1 : data.waves[channels.indexOf(index)] ?? -1
    }
  }
  let expr = formula.replace(/\b(?:S[1-9]\d*|[A-Z])\b/g, token => {
    let index = token.length === 1 ? token.charCodeAt(0) - 65 : Number(token.slice(1)) - 1
    let i = fields.indexOf(Math.floor(index / waves.length)),
      j = channels.indexOf(index % waves.length)
    if (i < 0 || j < 0) return 'removed_' + token
    let id = i * channels.length + j
    return token.length === 1 && id < 26 ? String.fromCharCode(65 + id) : 'S' + (id + 1)
  })
  closeDialog();
  commit(p, {
    goals: nextGoals,
    formula: expr
  })
}

function slider(id) {
  let [lo, hi] = bounds[id] || limits[id], val = cur.p[id]
  return '<input type="range" aria-label="Adjust ' + labels[id] + '" min="' + Math.min(lo, val) + '" max="' + Math.max(hi,
      val) + '" step="any" value="' + val +
    '" oninput="document.getElementById(\'value\').value=+Number(this.value).toPrecision(7)" onchange="applyCell()">'
}

function trialValue(id, v) {
  const span = bounds[id][1] - bounds[id][0]
  const i = bounds[id].findIndex(x => Math.abs(x - v) <= (id.startsWith('A') ? span * 1e-7 : Math.min(1e-7, span / 4)))
  const text = parameterText(id, v)
  return i < 0 ? text : '<strong class="gold">' + text + (i ? ' (upper limit)' : ' (lower limit)') + '</strong>'
}
