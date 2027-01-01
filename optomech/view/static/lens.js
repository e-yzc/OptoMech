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

function menu(name, list) {
  return '<details><summary>' + name + '</summary><div class="menu">' + list.map(([label, code, hot]) => b(label + (hot ?
    '<small>' + hot + '</small>' : ''), 'closeMenus();' + code)).join('') + '</div></details>'
}

function closeMenus() {
  document.querySelectorAll('details[open]').forEach(e => e.open = false)
}

function options(arr, value, code, lab) {
  return '<select aria-label="' + lab + '" onchange="' + code + '">' + arr.map(([n, x]) => '<option value="' + n + '" ' + (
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
  if (failedTrial()) return;
  let sol = draft.solution;
  side = 'Analysis';
  mobile = false;
  change(sol)
}

function discard() {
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
  }, (_, i) => Object.fromEntries([...letters].map(a => [a, p[a + (i + 1)]])))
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
  });
  return p
}

function track() {
  return getRows(cur.p).reduce((x, f) => x + f.T, 0)
}

function refresh() {
  let p = cur.p;
  r = Math.min(r, p.N + 1);
  labels = {};
  limits = {}
  for (let i = 1; i <= p.N; i++)
    for (let a of ['R', 'T', 'K']) {
      if (a !== 'T' && p['R' + i] === null) continue
      let id = a + i,
        v = p[id],
        h = a === 'K' ? 2 : Math.max(.1, Math.abs(v) * .3)
      labels[id] = 'S' + i + ' ' + (a === 'R' ? 'radius' : a === 'K' ? 'conic' : i === p.N ? 'image gap' : 'thickness')
      limits[id] = [a === 'T' ? Math.max(0, v - h) : a === 'R' && v > 0 ? Math.max(v / 2, v - h) : v - h, a === 'R' && v <
        0 ? Math.min(v / 2, v + h) : v + h
      ].map(x => +x.toPrecision(9))
    }
  for (let id in bounds)
    if (!labels[id]) delete bounds[id]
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
    goals: [{
      measure: 'rms_radius_mm',
      target: 0,
      weight: 1
    }],
    custom: false,
    formula: 'worst + 0.2 * mean',
    strategy: 'active-set',
    pupilPlan: {
      allowClip: false,
      minHits: 90,
      minPower: 80,
      penalty: .02
    }
  }
}

function snapshot() {
  return structuredClone({
    key,
    bounds,
    formula,
    goals,
    custom,
    strategy,
    pupilPlan,
    r,
    c
  })
}

function restore(state) {
  ({
    key,
    bounds,
    formula,
    goals,
    custom,
    strategy,
    pupilPlan,
    r,
    c
  } = state)
}

function change(next, updates = {}) {
  if (next !== key) {
    let old = snapshot()
    historyList.push(old);
    future = []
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
    let id = a.at(-1).key,
      old = db[id];
    if (old.p.rays !== counts[0] || old.checked && old.rays !== counts[2]) db[id] = await api('trace', {
      p: {
        ...old.p,
        rays: counts[0]
      }
    });
    z.push(snapshot());
    restore(a.pop());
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
    let out = await api('export', {
        p: cur.p
      }),
      a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([out.text], {
      type: 'application/yaml'
    }));
    a.download = cur.p.name.replace(/[^a-z0-9_-]/gi, '_') + '.yaml';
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
const fieldColor = i => ['#ffca70', '#78d5ff', '#98e1ad', '#fc9a97', '#d8b3ff', '#42ede5', '#ff83c8', '#c4e856'][i] ||
  'hsl(' + ((i * 137.508) % 360) + ' 86% 74%)'

function meridian(i) {
  let [a, b] = angles[i].map(v => Math.tan(v * Math.PI / 180))
  return Math.sign(a || b) * Math.atan(Math.hypot(a, b))
}

function syncSpec() {
  spec = cur.p.spec || defaults;
  waves = spec.waves;
  angles = spec.fields
  colors = waves.map(w => w < 460 ? '#baa8ff' : w < 505 ? '#77c5ff' : w < 565 ? '#8fe3ad' : w < 610 ? '#ffd177' : '#ff9289')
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
  for (let design of review ? [draft.baseline, db[draft.solution]] : [cur])
    for (let row of design.rows) {
      for (let [x, y] of row.pts) width = Math.max(width, 2.25 * Math.abs(x), 2.25 * Math.abs(y))
      if (!row.pts.length) width = Math.max(width, 3 * row.r)
    }
  let base = 10 ** Math.floor(Math.log10(width))
  return spotWidth = +(base * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(v => v * base >= width)).toPrecision(5)
}

function settings() {
  if (review) return
  pop('<form id="settings" onsubmit="event.preventDefault();saveSettings()"><h2>System</h2><div class="line">Name <input id="name" aria-label="Name" value="' +
    escapeHTML(cur.p.name) +
    '"></div><div class="line">Entrance pupil (mm) <input type="number" required id="pupil" min="0.001" step="any" value="' +
    cur.p.pupil + '"></div><div class="strip">Field angles' + b('+ Field', 'addSpec(0)', 'solid push') + '</div>' + table(
      ['X (°)', 'Y (°)', 'Weight', ''], [], 'fdata') + '<div class="strip">Wavelengths' + b('+ Wavelength', 'addSpec(1)',
      'solid push') + '</div>' + table(['λ (nm)', 'Weight', 'Primary', ''], [], 'wdata') +
    '<p id="specError" class="gold"></p><div class="line">' + b('Cancel', 'closeDialog()', 'solid push') +
    '<button class="action" type="submit">Apply</button></div></form>')
  document.querySelectorAll('#settings button[onclick]').forEach(el => el.type = 'button')
  angles.forEach((f, i) => addSpec(0, [...f, spec.fw[i]], false, i))
  waves.forEach((w, i) => addSpec(1, [w, spec.ww[i]], i === spec.primary - 1, i))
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
  row.insertCell().innerHTML = '<button type="button" title="Remove row" onclick="removeSpec(this)">×</button>'
}

function removeSpec(el) {
  let row = el.closest('tr'),
    body = row.parentNode
  if (body.rows.length > 1) row.remove()
  if (!body.querySelector(':checked')) body.querySelector('[type=radio]')?.click()
}

function saveSettings() {
  let read = cl => Array.from(document.querySelectorAll(cl + ' tbody tr'), tr => Array.from(tr.querySelectorAll(
    'input[type=number]'), e => +e.value))
  let f = read('.fdata'),
    w = read('.wdata'),
    primary = 1 + Array.from(document.getElementsByName('primary')).findIndex(e => e.checked)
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
  let i = bounds[id].findIndex(x => Math.abs(x - v) <= Math.min(1e-7, (bounds[id][1] - bounds[id][0]) / 4))
  return i < 0 ? fixed(v) : '<strong class="gold">' + fixed(v) + (i ? ' (upper limit)' : ' (lower limit)') + '</strong>'
}
let tol = {
    mode: 'Sensitivity',
    samples: 100,
    seed: 73,
    maximum: 10,
    minimum: 80,
    refocus: false,
    travel: .2,
    resolution: .01,
    budget: 24,
    stage: 0,
    errors: {}
  },
  report = null,
  tolKey

function resetReport() {
  report = null;
  let e = $('tolResult');
  if (e) e.innerHTML = ''
}

function tolInput(key, label, n, min, step) {
  return '<input aria-label="' + label + '" type="number" required min="' + min + '" step="' + step + '" value="' + n +
    '" oninput="' + key + '=this.valueAsNumber;resetReport()">'
}

function errorChoices() {
  let choices = {}
  getRows(cur.p).forEach((f, j) => {
    let i = j + 1

    function put(k, label, width) {
      choices[k + i] = ['S' + i + ' ' + label, width]
    }
    if (f.R != null) {
      put('R', 'radius', .05);
      put('K', 'conic', .001)
    }
    if (f.T) put('T', i === cur.p.N ? 'image gap' : 'thickness', .05)
    put('D', 'semi-diameter', .05)
    if (f.M !== 'Air') put('I', 'index', .0003)
    if (i > cur.p.stop) {
      put('X', 'decenter X', .01);
      put('Y', 'decenter Y', .01);
      put('A', 'tilt X', .02);
      put('B', 'tilt Y', .02)
    }
  })
  return choices
}

function addError() {
  let id = document.querySelector('#tol select').value
  tol.errors[id] = errorChoices()[id][1];
  resetReport();
  draw()
}

function tolerance() {
  if (review) return '<p>Keep or discard the trial before tolerancing.</p>'
  let choices = errorChoices()
  if (key !== tolKey) {
    let old = db[tolKey]?.p
    if (!old || old.N !== cur.p.N || old.name !== cur.p.name) tol.errors = cur.p['T' + cur.p.N] ? {
      ['T' + cur.p.N]: .05
    } : {}
    for (let id in tol.errors)
      if (!choices[id]) delete tol.errors[id]
    tolKey = key;
    report = null
  }
  let rows = Object.entries(tol.errors).map(([id, w]) => [choices[id][0], tolInput("tol.errors['" + id + "']", id +
    ' tolerance', w, 1e-10, 'any'), ({
    K: '—',
    I: 'Δn',
    A: '°',
    B: '°'
  })[id[0]] || 'mm', b('×', "delete tol.errors['" + id + "'];resetReport();draw()", '', false, 'Remove tolerance')])
  let add = Object.entries(choices).filter(([id]) => !(id in tol.errors)).map(([id, v]) => [id, v[0]])
  const number = (k, label, min = 1e-10, step = 'any') => tolInput('tol.' + k, label, tol[k], min, step)
  return '<div id="tol"><div class="strip">Manufacturing errors</div><div class="line">' + options(add, '', '',
      'Add tolerance') + b('Add', 'addError()', 'solid', !add.length) + '</div>' + table(['Parameter', '± half-width',
      'Unit', ''
    ], rows, 'metrics') +
    '<div class="info">Decenter and tilt apply to surfaces after the stop.</div><div class="strip">Requirements per field and wavelength</div><div class="line">Max RMS (µm) ' +
    number('maximum', 'Maximum RMS') + '</div><div class="line">Min transmission (%) ' + number('minimum',
      'Minimum transmission', 0) + '</div><div class="line"><label><input type="checkbox" ' + (tol.refocus ? 'checked' :
    '') + ' onchange="tol.refocus=this.checked;resetReport();draw()">Allow image refocus</label></div>' + (tol.refocus ?
      '<div class="line">± travel (mm) ' + number('travel', 'Travel') + '</div><div class="line">Step (mm) ' + number(
        'resolution', 'Resolution') + '</div><div class="line">Max evaluations ' + number('budget', 'Evaluation budget', 1,
        1) + '</div>' : '') + '<div class="strip">Study</div><div class="line">Rays / bundle ' + options([0, 2].map(i => [i,
      stages[i] + ' / ' + fmtCount(counts[i])
    ]), tol.stage, 'tol.stage=+this.value;resetReport();draw()', 'Tolerance rays') + '</div><div class="line">' + options([
      'Sensitivity', 'Monte Carlo'
    ].map(m => [m, m]), tol.mode, 'tol.mode=this.value;resetReport();draw()', 'Study method') + b('Run study', 'runStudy()',
      'action push', !rows.length || counts[tol.stage] < 2) + '</div>' + (tol.mode === 'Sensitivity' ?
      '<div class="info">One error at a time, both limits.</div>' : '<div class="line">Trials ' + number('samples',
        'Trials', 1, 1) + ' Seed ' + number('seed', 'Seed', 0, 1) +
      '</div><div class="info">Independent uniform errors within each interval.</div>') + (counts[tol.stage] < 2 ?
      '<div class="info gold">Tolerancing needs at least 2 rays per bundle. Select Verification or increase Preview sampling.</div>' :
      '') + '<div id="tolResult">' + (report && report.n === counts[tol.stage] ? studyResult(report) : '') + '</div></div>'
}

function runStudy() {
  if (counts[tol.stage] < 2) return err(Error(
    'Tolerancing requires at least 2 rays per bundle. Choose Verification or increase Preview sampling.'))
  for (let el of document.querySelectorAll('#tol input'))
    if (!el.reportValidity()) return
  resetReport();
  let n = counts[tol.stage],
    id = JSON.stringify([key, tol])
  work(async () => {
    let out = await api('tolerance', {
      p: {
        ...cur.p,
        rays: n
      },
      ...tol
    })
    if (id === JSON.stringify([key, tol])) {
      report = {
        ...out,
        n
      };
      draw();
      $('tolResult')?.scrollIntoView({
        block: 'nearest'
      })
    }
  }, 'Running tolerance study')
}

function studyResult(a) {
  function stat(r, measure) {
    let rms = measure === 'rms_radius_mm'
    let v = a.requirements.map((q, i) => q.measure === measure ? r?.measurements?.[i]?.value : undefined).filter(x => x !==
      undefined)
    return v.length && v.every(x => x != null) ? fixed((rms ? 1000 : 100) * (rms ? Math.max : Math.min)(...v), rms ? 3 :
      2) : '—'
  }

  function summary(v, label) {
    return '<div class="strip">' + label + '<small class="push">' + v.passed + ' / ' + a.samples + ' passed</small></div>' +
      (v.yield != null ? '<div class="info">Yield ' + fixed(100 * v.yield, 2) + '%<br>95% Wilson interval ' + v.wilson_95
        .map(x => fixed(100 * x, 2) + '%').join(' – ') + '</div>' : '')
  }
  let h = summary(a, 'As built') + '<div class="info">Nominal worst RMS ' + stat(a.nominal, 'rms_radius_mm') +
    ' µm<br>Minimum transmission ' + stat(a.nominal, 'throughput') + '%<br>Invalid geometries ' + a.invalid_geometry +
    '</div>'
  if (a.aligned) {
    let m = a.aligned.compensators[0]
    h += summary(a.aligned, 'After refocus') + '<div class="info">Recovered ' + a.aligned.recovered + ' &emsp; At limit ' +
      m.at_limit + '<br>Max travel ' + fixed(m.max_abs_travel) + ' mm</div>'
  }
  if (a.yield == null) {
    let ids = Object.keys(tol.errors),
      choices = errorChoices()
    h += '<div class="strip">As-built extremes</div>' + table(['Error', 'µm', 'T %', 'Pass'], a.trials.map(t => {
      let i = t.offsets.findIndex(x => x !== 0),
        id = ids[i]
      return [choices[id][0] + (t.offsets[i] > 0 ? ' +' : ' −'), stat(t.result, 'rms_radius_mm'), stat(t.result,
        'throughput'), t.result?.passed ? 'Yes' : '<span class="gold">No</span>']
    }), 'metrics')
  }
  let failed = a.requirements.filter(q => q.failures).sort((x, y) => y.failures - x.failures)
  if (failed.length) h += '<div class="strip">Failures by requirement</div>' + table(['Field', 'nm', 'Test', 'Built', ...(a
    .aligned ? ['Adj.'] : [])], failed.map(q => [q.field_deg.join(', '), q.wavelength_nm, q.measure === 'throughput' ?
    'T' : 'RMS', q.failures, ...(a.aligned ? [q.aligned_failures] : [])
  ]), 'metrics')
  return h
}

function firstOrder() {
  if (!cur.first) return '<div class="info">Trace a valid prescription to see paraxial data.</div>'
  return '<div class="sheet">' + table(['λ (nm)', 'EFL', 'BFL', 'f/#', 'Pupil Z', 'BFL − gap', 'Rear H′'], cur.first.map(({
      efl,
      bfl
    }, i) => [
      b(waves[i] + (i + 1 === spec.primary ? ' *' : ''), 'choose(sample-sample%waves.length+' + i + ')', sample % waves
        .length === i ? 'on' : 'solid'),
      efl == null ? 'Afocal' : fixed(efl), fixed(bfl), efl == null ? '—' : fixed(Math.abs(efl) / cur.p.pupil, 3), fixed(
        cur.pupil_z[i]), bfl == null ? '—' : fixed(bfl - cur.p['T' + cur.p.N]), efl == null || cur.p['M' + cur.p.N] !==
      'Air' ? '—' : fixed(bfl - efl)
    ]), 'metrics') +
    '<div class="info">Paraxial values in mm &emsp; * Primary wavelength<br>Entrance pupil Z from S1. Back focal length and rear principal plane H′ from the last surface. Positive focus shift moves the image farther away.</div></div>'
}
let scan = {
    width: .2,
    steps: 13,
    frequency: 20,
    metric: 'RMS'
  },
  scanData = null

function scanKey() {
  return JSON.stringify([trial ? draft.solution : key, nRays(), scan, samples])
}

function scanInput(k, title) {
  return '<input type="number" aria-label="' + title + '" required min="0.0000001" step="any" value="' + scan[k] +
    '" oninput="scan[\'' + k + '\']=this.valueAsNumber;document.getElementById(\'scanResult\').innerHTML=\'\'">'
}

function focusUI() {
  let rms = scan.metric === 'RMS'
  return '<div id="scan"><div class="strip">Through focus</div><div class="line">' + options([
      ['RMS', 'RMS radius'],
      ['Strehl', 'Strehl'],
      ['MTF T', 'MTF tangential'],
      ['MTF S', 'MTF sagittal']
    ], scan.metric, 'scan.metric=this.value;draw()', 'Focus metric') + (scan.metric.startsWith('MTF') ? scanInput(
      'frequency', 'Spatial frequency') + ' lp/mm' : '') + '</div><div class="line">± ' + scanInput('width', 'Half range') +
    ' mm ' + options([5, 9, 13, 17, 21, 25].map(x => [x, x + ' planes']), scan.steps, 'scan.steps=+this.value;draw()',
      'Focus planes') + '</div><div class="line">' + (rms ? fmtCount(nRays()) + ' rays / bundle' : 'Pupil ' + options([128,
      256, 512
    ].map(x => [x, x]), samples, 'samples=+this.value;draw()', 'Pupil samples')) + b('Run sweep', 'runScan()',
      'action push', rms && nRays() < 2) + '</div>' + (rms && nRays() < 2 ?
      '<div class="info gold">An RMS sweep needs at least 2 rays per bundle. Increase Preview sampling or verify the prescription.</div>' :
      '') + '<div id="scanResult">' + (scanData?.id === scanKey() ? scanPlot(scanData) :
      '<div class="info">Sweep the image gap around its current value of ' + fixed(cur.p['T' + cur.p.N]) +
      ' mm using system wavelengths and weights.</div>') + '</div></div>'
}

function runScan() {
  if (scan.metric === 'RMS' && nRays() < 2) return err(Error('RMS sweeps require at least 2 rays per bundle.'))
  for (let el of document.querySelectorAll('#scan input'))
    if (!el.reportValidity()) return
  let id = scanKey()
  work(async () => {
    let a = await api('focus', {
      p: {
        ...cur.p,
        rays: nRays()
      },
      samples,
      ...scan
    })
    if (id === scanKey()) {
      scanData = {
        ...a,
        id
      };
      draw()
    }
  }, 'Computing through-focus curves')
}

function applyFocus() {
  if (review || scanData?.id !== scanKey()) return
  let id = 'T' + cur.p.N
  liveEdit(id, Math.max(0, cur.p[id] + scanData.shift))
}

function scanPlot(a) {
  let rms = scan.metric === 'RMS',
    all = a.curves.flat(),
    hi = Math.max(...all),
    lo = Math.min(...all),
    pad = Math.max((hi - lo) * .1, 1e-6)
  lo = Math.max(0, lo - pad);
  hi += pad
  let X = x => 54 + 132 * (1 + x / scan.width),
    Y = y => 178 - (y - lo) * 146 / (hi - lo)
  let g = '<svg viewBox="0 0 340 218" style="width:100%;background:#14171b;font:10px Menlo,monospace;fill:#bfcbd6">'
  for (let j = 0; j < 5; j++) {
    let value = lo + (hi - lo) * j / 4,
      x = a.xs[j * (a.xs.length - 1) / 4]
    g += '<path stroke="#37414b" d="M54 ' + Y(value) + 'H318M' + X(x) + ' 32V178"/><text text-anchor="end" x="49" y="' + (Y(
      value) + 3) + '">' + (+value.toPrecision(4)) + '</text><text text-anchor="middle" x="' + X(x) + '" y="194">' + (+x
      .toPrecision(4)) + '</text>'
  }
  g += '<text x="54" y="18">' + (rms ? 'RMS radius (µm)' : scan.metric) +
    '</text><text x="186" y="211" text-anchor="middle">Image shift (mm)</text><path stroke="#eee" stroke-dasharray="4 4" d="M' +
    X(a.shift) + ' 32V178"/>'
  a.curves.forEach((ys, i) => g += '<polyline fill="none" stroke="' + fieldColor(i) + '" stroke-width="1.6" points="' + ys
    .map((v, j) => X(a.xs[j]) + ',' + Y(v)).join(' ') + '"/>')
  return g + '</svg><div class="strip">' + (rms ? 'Best weighted RMS' : 'Best weighted sample') + '<span class="push">' +
    fixed(a.score, 4) + (rms ? ' µm' : '') + '</span></div><div class="line"><span class="' + (a.limit ? 'gold' : '') +
    '">' + fixed(a.shift, 6) + ' mm' + (a.limit ? ' at limit' : '') + '</span>' + b('Apply shift', 'applyFocus()',
      'solid push', review || Math.abs(a.shift) < 1e-12) + '</div>' + table(['Field', 'Current', 'Best sample', 'Shift mm'],
      a.curves.map((ys, i) => {
        let best = (rms ? Math.min : Math.max)(...ys);
        return ['<span style="color:' + fieldColor(i) + '">' + fieldLabel(i) + '</span>', fixed(ys[(ys.length - 1) / 2]),
          fixed(best), fixed(a.xs[ys.indexOf(best)])
        ]
      }), 'metrics') + '<div class="info">' + (rms ? 'The dashed line marks the native continuous RMS optimum.' :
      'The dashed line marks the best sampled plane. Increase pupil sampling to check convergence.') +
    ' The table shows each field independently. Positive shift increases the final gap.</div>'
}
let faceIndex = 1,
  incidence = 45

function fresnel() {
  let w = sample % waves.length,
    j = Math.min(faceIndex, cur.p.N),
    indices = cur.n[w],
    n = indices[j - 2] ?? 1,
    m = indices[j - 1]

  function reflect(d) {
    if (n === m) return [0, 0]
    let a = d * Math.PI / 180,
      c = Math.cos(a),
      v = 1 - (n * Math.sin(a) / m) ** 2
    if (v <= 0) return [1, 1]
    let t = Math.sqrt(v)
    return [((n * c - m * t) / (n * c + m * t)) ** 2, ((m * c - n * t) / (m * c + n * t)) ** 2]
  }
  let xs = Array.from({
      length: 361
    }, (_, i) => i / 4),
    vals = xs.map(reflect),
    [s, p] = reflect(incidence)
  return '<div class="strip">Fresnel reflectance</div><div class="line">' + options(indices.map((v, i) => [i + 1, 'S' + (i +
      1)]), j, 'faceIndex=+this.value;draw()', 'Interface') + options(waves.map((v, i) => [i, v + ' nm']), w,
      'choose(sample-sample%waves.length+Number(this.value))', 'Fresnel wavelength') +
    '<span class="blue">s</span><span class="gold">p</span></div>' + graph(xs, vals.map(v => v[0]), vals.map(v => v[1]),
      'Incidence angle (°)') + '<div class="line">Incidence <input type="range" min="0" max="90" step=".1" value="' +
    incidence + '" oninput="this.nextElementSibling.value=this.value" onchange="incidence=+this.value;draw()"><output>' +
    incidence + '</output>°</div>' + table(['Interface', 'Value'], [
      ['Index', fixed(n) + ' → ' + fixed(m)],
      ['s reflectance', fixed(100 * s, 3) + '%'],
      ['p reflectance', fixed(100 * p, 3) + '%'],
      ['Unpolarized', fixed(50 * (s + p), 3) + '%'],
      ['Brewster angle', n === m ? '—' : fixed(Math.atan(m / n) * 180 / Math.PI, 2) + '°'],
      ['Critical angle', n > m ? fixed(Math.asin(m / n) * 180 / Math.PI, 2) + '°' : '—']
    ], 'metrics') +
    '<div class="info">Single uncoated interface at the selected incidence. The system trace assumes unpolarized light.</div>'
}

function commit(p, updates = {}) {
  if (review) return;
  work(async () => {
    let x = await api('trace', {
      p
    });
    change(saveDesign(x), updates)
  })
}

function face(R = null, T = 5, M = 'Air', D = 12, K = 0) {
  return {
    R,
    T,
    M,
    D,
    K
  }
}
// A new lens inherits the prescription's margin and any explicit independent sizing choice.
// An air-only row stays manual until it becomes part of a lens.
function newLensDefaults(p) {
  let pending = new Set(p.unassigned || []),
    cfg = p.adaptive,
    active = new Set(cfg?.surfaces || [])
  if (!pending.size) return
  let linked = cfg ? !!cfg.link_groups : true
  for (let group of diameterGroups(p)) {
    if (group.length < 2 || !group.some(i => pending.has(i))) continue
    let fixed = group.some(i => !pending.has(i) && !active.has(i))
    for (let i of group)
      if (pending.delete(i) && (!linked || !fixed)) active.add(i)
  }
  p.unassigned = [...pending]
  p.adaptive = active.size ? {
    surfaces: [...active].sort((a, b) => a - b),
    margin_mm: cfg?.margin_mm ?? .05,
    link_groups: linked
  } : null
}

function alter(start, remove, added, what) {
  if (review) return
  let p = cur.p,
    list = getRows(p),
    shift = i => i <= start ? i : i <= start + remove ? 0 : i + added.length - remove;
  list.splice(start, remove, ...added)
  let plan = {}
  for (let [id, bnd] of Object.entries(bounds)) {
    let j = shift(+id.slice(1));
    if (j) plan[id[0] + j] = bnd
  }
  let expr = formula.replace(/\b([RTK])(\d+)\b/g, (_, a, i) => shift(+i) ? a + shift(+i) : 'removed_' + a + i)
  let stop = p.N ? shift(p.stop) || Math.min(start + 1, list.length) || 1 : 1
  let next = pack(list, {
    ...p,
    stop
  })
  let surfaces = (p.adaptive?.surfaces || []).map(shift).filter(Boolean)
  next.unassigned = (p.unassigned || []).map(shift).filter(Boolean)
  if (what === 'duplicate') {
    if (follows(r)) surfaces.push(start + 1)
  } else added.forEach((_, j) => next.unassigned.push(start + j + 1))
  next.adaptive = surfaces.length ? {
    ...p.adaptive,
    surfaces: surfaces.sort((a, b) => a - b)
  } : null
  newLensDefaults(next)

  showTable();
  commit(next, {
    bounds: plan,
    formula: expr,
    r: Math.min(start + 1, list.length || 1),
    c: 3
  })
}

function insertAt(pos, what) {
  let start = pos === 'end' ? cur.p.N : Math.max(0, Math.min(cur.p.N, r - (pos === 'before' ? 1 : 0)))
  let rows = what === 'doublet' ? [face(50, 4, 'N-BK7'), face(-25, 2, 'N-SF5'), face(-80, 78.08814766555379)] : what ===
    'singlet' ? [face(50, 3, 'N-BK7'), face(null, 45)] : what === 'duplicate' ? [getRows(cur.p)[r - 1]] : [face()]
  closeDialog();
  alter(start, 0, rows, what)
}

function insertMenu() {
  if (review) return
  let n = cur.p.N
  pop('<h2>Insert into prescription</h2><div class="line">Position ' + options(r > 0 && r <= n ? [
      ['after', 'After S' + r],
      ['before', 'Before S' + r],
      ['end', 'Before image']
    ] : r === 0 ? [
      ['before', 'After object']
    ] : [
      ['end', 'Before image']
    ], 'after', '', 'Insertion position') +
    '</div><p>Each new row adds its own axial thickness. Existing thicknesses stay unchanged.</p><div class="choices">' +
    [
      ['one', 'Single surface', 'Plane, 5 mm of air'],
      ['singlet', 'Singlet', 'Two surfaces, N-BK7 then air'],
      ['doublet', 'Cemented doublet', 'Three surfaces, N-BK7 then N-SF5 then air']
    ].map(([id, a, d]) => b(a + '<small>' + d + '</small>', "insertAt($('dlg').querySelector('select').value,'" + id +
      "')", 'solid')).join('') +
    '</div><p>New lenses use adaptive diameters. Adjust linking and radial margin in Apertures.</p>' + b('Cancel',
      'closeDialog()'))
}

function removeRow() {
  if (!review && r > 0 && r <= cur.p.N) alter(r - 1, 1, [])
}

function dialogSurface(i = r) {
  if (review || !i || i > cur.p.N) return
  let p = cur.p,
    f = getRows(p)[i - 1]
  let inputs = [
    ['R', 'Radius (mm)', f.R ?? ''],
    ['T', 'Thickness (mm)', f.T],
    ['M', 'Medium after', f.M],
    ['D', 'Diameter (mm)', f.D],
    ['K', 'Conic', f.K]
  ]
  pop('<h2>Surface ' + i + '</h2><form id="surfaceform" onsubmit="event.preventDefault();applyRow(' + i + ')">' + inputs
    .map(([a, title, v]) => '<label class="line">' + title + '<input class="push" aria-label="' + title + '" id="row' +
      a + '" ' + (a === 'M' ? 'list="glasslist" required' : a === 'R' ? 'type="number" step="any" placeholder="Plane"' :
        'type="number" step="any" required') + ' value="' + escapeHTML(v) + '"></label>').join('') +
    '<datalist id="glasslist">' + ['Air', ...glasses].map(v => '<option value="' + escapeHTML(v) + '">').join('') +
    '</datalist><label class="line"><input id="stop" type="checkbox" ' + (i === p.stop ? 'checked disabled' : '') +
    '>Aperture stop</label><p>Leave radius blank for a plane. Enter Air, catalog glass or a numeric index. A glass on both sides gives one shared cemented interface.</p><p id="problem" class="gold"></p><button class="action" type="submit">Apply surface</button><button type="button" onclick="closeDialog()">Cancel</button></form>'
    )
  if (follows(i)) {
    $('rowD').readOnly = true;
    $('rowD').title = 'Adaptive diameter. Change mode in Apertures.'
  }
  let a = ({
    3: 'R',
    4: 'T',
    5: 'M',
    6: 'D',
    7: 'K'
  })[c] || 'R';
  $('row' + a).focus();
  $('row' + a).select()
}

function applyRow(i) {
  let m = $('rowM').value.trim(),
    f = face($('rowR').value === '' ? null : +$('rowR').value, +$('rowT').value, m.toLowerCase() === 'air' ? 'Air' : Number(
        m) > 0 ? Number(m) : glasses.find(x => x.toLowerCase() === m.toLowerCase()) || m, +$('rowD').value, +$('rowK')
      .value)
  if (!m || f.R === 0 || f.D <= 0 || f.T < 0 || !Object.values(f).every(v => typeof v !== 'number' || Number.isFinite(v))) {
    $('problem').textContent = 'Use a nonzero radius, positive diameter, nonnegative thickness and a medium.';
    return
  }
  let a = getRows(cur.p);
  a[i - 1] = f;
  let p = pack(a, cur.p);
  if ($('stop').checked) p.stop = i
  if (f.D !== cur.p['D' + i]) p.unassigned = p.unassigned?.filter(j => j !== i)
  newLensDefaults(p)
  closeDialog();
  commit(p)
}

function applyCell() {
  let id = letters[c - 3] + r,
    v = $('value');
  if (v.value === '' && c !== 3) return;
  let x = v.value === '' ? null : +v.value;
  if (c === 3 && x === 0 || c === 4 && x < 0 || c === 6 && x <= 0) return err(Error(
    'Use a nonzero radius, nonnegative thickness and positive diameter.'));
  liveEdit(id, x)
}

function step(d) {
  let id = variable();
  if (id) {
    let x = cur.p[id] + (id[0] === 'R' ? 1 : id[0] === 'K' ? .1 : .5) * d;
    if (id[0] === 'T' && x < 0 || id[0] === 'R' && x === 0) return;
    liveEdit(id, x)
  }
}

function editor() {
  if (review) return '<div class="line edit">Trial locked ' + b('Review changes', 'compare()', 'action') + '</div>'
  if (!r || r > cur.p.N) return '<div class="line edit">' + (r ? 'Image position follows the last surface thickness.' :
    'Collimated object at infinity.') + b('System settings', 'settings()', 'solid push') + '</div>'
  let id = variable(),
    field = letters[c - 3] + r,
    text = '<b>S' + r + ' &nbsp; ' + cols[c] + '</b>'
  if (c === 6 && cur.p.adaptive?.link_groups) text += '<span class="blue">' + groupName(diameterGroups(cur.p).find(g => g
    .includes(r))) + '</span>'
  if (c === 6) text += options([
    [0, 'Fixed'],
    [1, 'Adaptive']
  ], +follows(r), 'setDiameterMode(r,+this.value)', 'Diameter mode')
  if (c === 6 && follows(r)) text += b('Ø ' + fixed(cur.p[field], 5), 'apertures()', 'solid')
  else if ([3, 4, 6, 7].includes(c)) text +=
    '<input type="number" step="any" id="value" aria-label="Selected value" placeholder="Plane" value="' + (cur.p[field] ??
      '') + '" onkeydown="if(event.key===\'Enter\')applyCell()">' + (id ? slider(id) : '') + b('Apply', 'applyCell()',
      'solid')
  if (id) text += '<label><input type="checkbox" ' + (bounds[id] ? 'checked' : '') +
    ' onchange="setVar(variable(),this.checked)">Variable</label>'
  return '<div class="line edit">' + text + b('Surface', 'dialogSurface()', 'solid push') + b('Set stop',
    "liveEdit('stop',r)", 'solid', cur.p.stop === r) + '</div>'
}

function follows(i) {
  return cur.p.adaptive?.surfaces.includes(i) ?? false
}

function diameterGroups(p, linked = true) {
  let groups = []
  for (let i = 1; i <= p.N; i++) {
    if (!linked || i === 1 || p['M' + (i - 1)] === 'Air') groups.push([])
    groups.at(-1).push(i)
  }
  return groups
}

function groupName(group) {
  return 'S' + group[0] + (group.length > 1 ? '–S' + group.at(-1) : '')
}

function setDiameterMode(i, on) {
  if (review) return
  let cfg = cur.p.adaptive
  let group = diameterGroups(cur.p, !!cfg?.link_groups).find(ids => ids.includes(i))
  let surfaces = getRows(cur.p).map((_, j) => j + 1).filter(j => group.includes(j) ? on : follows(j))
  let adaptive = surfaces.length ? {
    ...cfg,
    surfaces,
    margin_mm: cfg?.margin_mm ?? .05
  } : null
  commit({
    ...cur.p,
    adaptive,
    unassigned: cur.p.unassigned?.filter(j => !group.includes(j))
  })
}
let diameterModes = []

function apertureRows() {
  let linked = $('linkGroups').checked,
    groups = diameterGroups(cur.p, linked)
  let rows = groups.map((ids, j) => {
    let name = groupName(ids),
      mixed = ids.some(i => diameterModes[i] !== diameterModes[ids[0]])
    let sizes = [...new Set(ids.map(i => fixed(cur.p['D' + i], 5)))]
    let modes = [
      [0, 'Fixed'],
      [1, 'Adaptive']
    ]
    if (ids.some(i => diameterModes[i] === 2)) modes.push([2, 'Pending'])
    if (mixed) modes.unshift([-1, 'Choose mode'])
    return [name + (ids.includes(cur.p.stop) ? ' *' : ''), sizes.join(' / '), options(modes, mixed ? -1 : diameterModes[
      ids[0]], 'setGroupMode(' + j + ',+this.value)', name + ' diameter mode')]
  })
  $('diamodes').innerHTML = table([linked ? 'Group' : 'Surface', 'Current Ø (mm)', 'Diameter mode'], rows, 'metrics')
  $('rimError').textContent = rows.some(row => row[2].includes('Choose mode')) ?
    'Mixed fixed and adaptive surfaces. Choose a mode for each linked group.' : ''
}

function setGroupMode(j, v) {
  let group = diameterGroups(cur.p, $('linkGroups').checked)[j]
  if (v >= 0)
    for (let i of group) diameterModes[i] = v
  apertureRows()
}

function setModes(v) {
  diameterModes.fill(v);
  apertureRows()
}

function apertures() {
  if (review || !cur.p.N) return
  let cfg = cur.p.adaptive
  diameterModes = Array.from({
    length: cur.p.N + 1
  }, (_, i) => cur.p.unassigned?.includes(i) ? 2 : +follows(i))
  pop('<h2>Clear apertures</h2><div class="line">Entrance pupil Ø ' + fixed(cur.p.pupil, 3) + ' mm &emsp; Stop S' + cur.p
    .stop + ' *' + b('All adaptive', 'setModes(1)', 'solid push') + b('All fixed', 'setModes(0)', 'solid') +
    '</div><div class="line"><label><input type="checkbox" id="linkGroups" ' + (cfg?.link_groups ? 'checked' : '') +
    ' onchange="apertureRows()">Link adaptive diameters by lens or cemented group</label></div><div id="diamodes"></div><label class="line">Radial margin (mm) <input type="number" id="rimMargin" min="0" step="any" required value="' +
    (cfg?.margin_mm ?? .05) +
    '"></label><p>Linked surfaces share the largest required diameter in each group. Air separates groups. Fixed diameters stay unchanged. Pending surfaces adopt the lens mode when glass is assigned.</p><p>Fit uses all fields and wavelengths, ' +
    fmtCount(counts[2]) +
    ' rays per bundle and 256 rim probes. Apply keeps sizing active during edits and optimization. Fit once freezes the result.</p><p class="gold" id="rimError"></p><div class="line">' +
    b('Cancel', 'closeDialog()', 'solid') + b('Fit once', 'applyModes(true)', 'solid push') + b('Apply',
      'applyModes(false)', 'action') + '</div>')
  apertureRows()
}

function applyModes(once) {
  if (busy || review) return
  if (document.querySelector('#diamodes select option[value="-1"]')) return apertureRows()
  let surfaces = diameterModes.flatMap((on, i) => on === 1 && i ? [i] : [])
  let unassigned = diameterModes.flatMap((on, i) => on === 2 && i ? [i] : [])
  let unchanged = diameterModes.every((v, i) => !i || v === (cur.p.unassigned?.includes(i) ? 2 : +follows(i)))
  if (!surfaces.length) {
    if (once) return $('rimError').textContent = 'Select at least one adaptive surface to fit.'
    closeDialog();
    if (!unchanged) commit({
      ...cur.p,
      adaptive: null,
      unassigned
    });
    return
  }
  if (!$('rimMargin').reportValidity()) return
  let settings = {
      surfaces,
      margin_mm: +$('rimMargin').value,
      link_groups: $('linkGroups').checked
    },
    p = cur.p
  if (!once && unchanged && settings.margin_mm === p.adaptive?.margin_mm && settings.link_groups === !!p.adaptive
    ?.link_groups) return closeDialog()
  work(async () => {
    let form = $('dlg');
    form.inert = true
    $('rimError').textContent = 'Tracing apertures…'
    try {
      let x = await api('apertures', {
        p,
        settings,
        once,
        rays: counts[2]
      })
      if (!form.open) return
      x.p.unassigned = unassigned;
      closeDialog();
      change(saveDesign(x), {
        pupilPlan: {
          ...pupilPlan,
          allowClip: false
        }
      })
    } catch (e) {
      $('rimError').textContent = e.message
    } finally {
      form.inert = false
    }
  }, 'Sizing clear apertures')
}

function diameterReview(z) {
  let cfg = z.p.adaptive
  if (!cfg) return ''
  let groups = diameterGroups(z.p, !!cfg.link_groups).filter(ids => cfg.surfaces.includes(ids[0]))
  return table([cfg.link_groups ? 'Linked Ø (mm)' : 'Adaptive Ø (mm)', 'Start', 'Trial'], groups.map(ids => [groupName(ids),
    fixed(draft.p['D' + ids[0]], 5), fixed(z.p['D' + ids[0]], 5)
  ]), 'solve')
}

function grid() {
  let p = cur.p,
    x = 0,
    rows = [
      ['OBJ', 'Object', 'Plane', '∞', '∞', 'Air', '—', '—', '—']
    ],
    last = 'Air'
  for (let [j, f] of getRows(p).entries()) {
    let i = j + 1,
      desc = last === 'Air' ? f.M === 'Air' ? 'Aperture' : 'Entrance' : f.M === 'Air' ? 'Exit' : 'Cemented'
    rows.push([i + (p.stop === i ? ' *' : ''), desc, f.R === null ? 'Plane' : f.K ? 'Conic' : 'Sphere', f.R === null ? '∞' :
      fixed(f.R), fixed(f.T), escapeHTML(f.M) + ' ▾', (follows(i) ? '<span class="tag" title="Adaptive diameter">' + (p
        .adaptive?.link_groups ? 'A' + diameterGroups(p).find(g => g.includes(i))[0] : 'A') + '</span>' : '') + fixed(f
        .D, 3), fixed(f.K), fixed(x)
    ])
    x += f.T;
    last = f.M
  }
  rows.push(['IMG', 'Image', 'Plane', '∞', '—', '—', '—', '—', fixed(x)])
  let html = '<table class="grid"><thead><tr>' + cols.map(x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    rows.map((row, i) => '<tr class="' + (i === r ? 'selected ' : '') + (i === 0 || i === p.N + 1 ? 'fixed' : '') + '">' +
      row.map((v, j) => '<td class="' + (r === i && c === j ? 'focus' : '') + '"><button ' + (r === i && c === j ?
          'id="current"' : 'tabindex="-1"') + ' onclick="selectCell(' + i + ',' + j + ',true);' + (j === 5 ?
          'dialogSurface()' : '') + '">' + (bounds[(letters[j - 3] || '_') + i] ? '<span class="tag">V</span>' : '') + v +
        '</button></td>').join('') + '</tr>').join('') + '</tbody></table>'
  return '<div class="line actions">' + b('+ Surface', "insertAt('after','one')", 'action', review,
      'Insert after selection') + b('Insert…', 'insertMenu()', 'solid', review) + b('Apertures…', 'apertures()', 'solid',
      review || !p.N) + b('Duplicate', "insertAt('after','duplicate')", 'solid', review || !r || r > p.N) + b('Delete',
      'removeRow()', 'solid', review || !r || r > p.N, 'Remove the selected surface and its thickness') +
    '<small class="push">* Stop &emsp; V Variable &emsp; ' + (p.adaptive?.link_groups ? 'A# Linked' : 'A Adaptive') +
    '</small></div><div class="sheet">' + html + '</div>' + editor()
}

function blank() {
  return '<div class="empty"><strong>Blank prescription</strong><p>Start with a single interface or insert a complete lens.</p>' +
    b('+ Surface', "insertAt('end','one')", 'action') + b('Singlet', "insertAt('end','singlet')", 'solid') + b(
      'Cemented doublet', "insertAt('end','doublet')", 'solid') + '</div>'
}
let {
  bounds,
  goals,
  custom,
  formula,
  strategy,
  pupilPlan
} = defaultPlan()
let kind = 'Spots',
  channel = -1,
  samples = 256,
  images = {},
  loading = {},
  counter = 0;
const measures = {
  rms_radius_mm: 'RMS radius',
  polychromatic_rms_mm: 'Polychromatic RMS',
  opd_rms_mm: 'RMS OPD',
  centroid_x_mm: 'Centroid X',
  centroid_y_mm: 'Centroid Y',
  effective_focal_length_mm: 'Effective focal length',
  focal_position_mm: 'Back focal length'
};
const escapeHTML = v => String(v).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"',
  '&quot;')

function pop(v) {
  let d = $('dlg');
  d.innerHTML = v;
  if (!d.open) d.showModal()
}

function closeDialog() {
  $('dlg').close()
}
async function api(route, data) {
  let res = await parent.fetch('/api/lens/' + route, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(data)
  });
  let x = await res.json();
  if (x.error) throw Object.assign(Error(x.error), {
    pupil: x.pupil,
    reason: x.reason
  });
  return x
}

function err(e) {
  if (e.pupil) return pupilDialog(e.pupil, e.reason);
  pop('<h2>Calculation stopped</h2><p>' + escapeHTML(e.message) + '</p>' + (cur?.p.adaptive && !review ? b('Apertures…',
    'apertures()', 'solid') : '') + b('Close', 'closeDialog()', 'solid'))
}
async function work(fn, label = 'Calculating') {
  if (busy || saving) return
  busy = true
  let msg = document.createElement('div')
  msg.style.cssText = 'position:fixed;bottom:0;left:0;right:0;z-index:99;background:#203c52;color:white;padding:6px 12px'
  msg.textContent = label + '…';
  msg.role = 'status';
  document.body.append(msg)
  $('app').inert = true;
  document.body.style.cursor = 'wait';
  try {
    await fn()
  } catch (e) {
    err(e)
  } finally {
    msg.remove();
    busy = false;
    $('app').inert = false;
    document.body.style.cursor = ''
  }
}

function saveDesign(x) {
  let id = 'd' + counter++;
  db[id] = x;
  return id
}

function setVar(id, on) {
  if (review || !id) return;
  if (on) {
    let [lo, hi] = limits[id];
    bounds[id] = [Math.min(lo, cur.p[id]), Math.max(hi, cur.p[id])]
  } else delete bounds[id];
  draw()
}

function liveEdit(id, value) {
  if (review || !id) return;
  work(async () => {
    let p = {
      ...cur.p,
      [id]: value
    };
    if (id[0] === 'D') p.unassigned = p.unassigned?.filter(j => j !== +id.slice(1));
    let x = await api('trace', {
      p
    });
    change(saveDesign(x))
  })
}

function rms(row, digits) {
  return row?.hits < 2 ? '—' : fixed(row?.r, digits)
}

function spot(i) {
  let row = cur.rows[i],
    h = span() / 2,
    path = row.pts.map(([x, y]) => 'M' + x + ' ' + (-y) + 'h.001').join('');
  return '<button title="' + waves[i % waves.length] + ' nm, ' + fieldLabel(Math.floor(i / waves.length)) + ', ' + (row
      .hits < 2 ? 'RMS unavailable, fewer than 2 hits' : rms(row, 3) + ' µm RMS') + '" onclick="choose(' + i +
    ')" class="spot ' + (sample === i ? 'on' : '') + '"><svg viewBox="-' + h + ' -' + h + ' ' + 2 * h + ' ' + 2 * h +
    '"><path stroke="#48525c" vector-effect="non-scaling-stroke" d="M-' + h + ' 0H' + h + 'M0 -' + h + 'V' + h +
    '"/><circle r="' + h * .65 + '" fill="none" stroke="#38404a" vector-effect="non-scaling-stroke"/><path d="' + path +
    '" stroke="' + colors[i % waves.length] +
    '" stroke-linecap="round" stroke-width="1.8" vector-effect="non-scaling-stroke"/></svg>' + rms(row, 2) + '</button>'
}

function metrics() {
  let z = cur.rows[sample];
  return '<div class="strip">Detector <small class="push">' + fieldLabel(Math.floor(sample / waves.length)) + ' &nbsp; ' +
    waves[sample % waves.length] + ' nm</small></div>' + table(['Measure', 'Unit', 'Value'], [
      ['RMS radius', 'µm', rms(z, 3)],
      ['Centroid X', 'mm', fixed(z.x, 5)],
      ['Centroid Y', 'mm', fixed(z.y, 5)],
      ['Transmitted power', '%', z.trans == null ? '—' : fixed(z.trans * 100, 3)],
      ['Hits / launched', '', z.hits + ' / ' + nRays()],
      ['Plotted hits', '', z.pts.length], ...(z.a ? [
        ['Back focal length', 'mm', fixed(z.a.back_focal_length_mm)],
        ['Distortion', '%', fixed(z.a.distortion_percent)],
        ['Tangential curvature', 'mm', fixed(z.a.tangential_curvature_mm)],
        ['Sagittal curvature', 'mm', fixed(z.a.sagittal_curvature_mm)],
        ['Lateral colour', 'mm', fixed(z.a.lateral_color_mm)],
        ['Longitudinal colour', 'mm', fixed(z.a.longitudinal_color_mm)]
      ] : [])
    ], 'metrics')
}
let displayRays = 7
const methods = {
  'active-set': 'Active-set',
  projected: 'Projected',
  poll: 'Native poll'
}
const fmtCount = n => n.toLocaleString('en-US'),
  stages = ['Preview', 'Optimization', 'Verification']
let counts = [200, 2000, 20000],
  busy = false

function nRays() {
  return cur.rays ?? counts[0]
}

function stageLabel() {
  return cur.stale ? 'Recheck pupil' : review || cur.checked ? 'Verification' : 'Preview'
}

function sampling() {
  let rows = stages.map((s, i) => [s, '<input id="ray' + i + '" type="number" style="width:118px" min="' + (i === 0 ? 1 :
    2) + '" step="1" value="' + counts[i] + '" oninput="updateTotal()" aria-label="' + s + ' rays" ' + (review ?
      'disabled' : '') + '>', '<output id="total' + i + '"></output>'
  ])
  pop('<h2>Ray sampling</h2><p>Each trace covers ' + angles.length + ' fields and ' + waves.length + ' wavelengths.</p>' +
    table(['Stage', 'Rays per field and λ', 'Total per trace'], rows, 'metrics') +
    '<div id="rayTotal" class="info" aria-live="polite"></div><div class="line">Section rays per visible field ' +
    options([3, 5, 7, 11, 15, 21, 31].map(v => [v, v]), displayRays, '', 'Section rays') +
    '</div><p>The section is a separate drawing. Spot diagrams show up to 2,000 sampled rays per bundle. All statistics use the full trace. Diffraction has its own pupil grid.</p>' +
    (review ? '<p>Keep or discard the trial before changing calculation counts.</p>' : '') + b(review ? 'Apply display' :
      'Apply', 'applySampling()', 'action') + b('Cancel', 'closeDialog()'))
  updateTotal()
}

function updateTotal() {
  let ns = stages.map((s, i) => +$('ray' + i).value)
  ns.forEach((n, i) => $('total' + i).textContent = Number.isSafeInteger(n) && n > 0 ? fmtCount(bundles() * n) : '—')
  let err = ns.some((n, i) => !Number.isInteger(n) || n < (i === 0 ? 1 : 2) || n > 100000000) ?
    'Use whole numbers up to 100,000,000. Optimization and verification require at least 2 rays. Preview allows 1.' : ''
  let note = !custom && bundles() * ns[1] > 5000000 ?
    'The weighted solver supports 5,000,000 total rays per evaluation. Reduce optimization sampling before running it.' :
    ns[2] <= ns[1] ? 'Verification is set at or below optimization sampling.' : ''
  $('rayTotal').innerHTML = err ? '<span class="gold">' + err + '</span>' :
    'Edits use Preview. Solver evaluations use Optimization. Review retraces draft and trial at Verification sampling (' +
    fmtCount(2 * bundles() * ns[2]) + ' rays combined).' + (note ? '<br><span class="gold">' + note + '</span>' : '')
  return err ? null : ns
}

function applySampling() {
  let next = updateTotal();
  if (!next) return
  displayRays = +$('dlg').querySelector('select').value
  closeDialog()
  if (review) return draw()
  if (next[0] === counts[0] && (!cur.checked || counts[2] === next[2])) {
    counts = next;
    draw();
    return
  }
  work(async () => {
    let p = {
      ...cur.p,
      rays: next[0]
    }
    let x = await api('trace', {
      p
    })
    counts = next;
    db[key] = x;
    draw()
  }, 'Tracing preview')
}

function changePolicy() {
  if (cur.checked && !review) {
    invalidateLimits();
    return verify(true)
  }
  draw()
}
// Leave number inputs mounted while the operator edits a pupil limit.
function invalidateLimits() {
  if (!cur.checked || review || cur.stale) return
  cur.stale = true
  delete cur.pupil
  document.querySelector('.pupilReport')?.remove()
  let status = document.querySelector('footer span')
  status.className = 'gold';
  status.textContent = stageLabel()
  document.querySelector('footer .failedCheck')?.remove()
  document.querySelector('.tools button[onclick="verify()"]').textContent = 'Verify'
}

function verify(returnToPreview = false) {
  if (review || !cur.p.N) return
  let checking = !returnToPreview && (!cur.checked || cur.stale === true),
    n = checking ? counts[2] : counts[0]
  work(async () => {
    let x = await api('trace', {
      p: {
        ...cur.p,
        rays: n
      },
      freeze: true,
      verify: checking,
      custom,
      ...pupilPlan
    })
    if (x.issue) throw Error(x.issue)
    x.p.rays = counts[0];
    x.checked = checking;
    db[key] = x;
    draw()
    if (x.pupil && !x.pupil.ok) pop('<h2>Verification failed</h2>' + verifyPupil(x) + b('Close', 'closeDialog()',
      'solid'))
  }, checking ? 'Verifying prescription' : 'Tracing preview')
}

function pupilControls() {
  let x = pupilPlan
  return '<div class="strip">Pupil ' + b('Apertures…', 'apertures()', 'solid push') + b('Check rays', 'checkPupil()',
    'solid') + '</div>' + (cur.p.adaptive ? '<div class="info">' + (cur.p.adaptive.link_groups ? 'Linked' : 'Adaptive') +
    ' diameters &emsp; ' + diameterGroups(cur.p, !!cur.p.adaptive.link_groups).filter(g => follows(g[0])).map(groupName)
    .join(', ') + '<br>Radial margin ' + cur.p.adaptive.margin_mm + ' mm. Clear pupil required.</div>' :
    '<div class="line"><label><input type="checkbox" ' + (x.allowClip ? 'checked' : '') +
    ' onchange="pupilPlan.allowClip=this.checked;changePolicy()">Allow aperture clipping</label></div>' + (x.allowClip ?
      '<div class="line">Min hits (%) ' + num(x.minHits, 'pupilPlan.minHits', 'Minimum hits') +
      '</div><div class="line">Min power (%) ' + num(x.minPower, 'pupilPlan.minPower', 'Minimum power') + '</div>' + (
        custom ?
        '<div class="info">Use coverage and power in your expression to penalize losses. Both are minimum fractions across all bundles.</div>' :
        '<div class="line">Clipping penalty (mm) ' + num(x.penalty, 'pupilPlan.penalty', 'Clipping penalty') + '</div>') +
      '<div class="info">Limits apply per bundle. Misses and total internal reflection remain invalid.</div>' : ''))
}

function checkPupil() {
  work(async () => pupilDialog(await api('pupil', {
    p: draft.p,
    optimization: counts[1],
    custom
  })), 'Checking optimization rays')
}

function pupilDialog(a, reason = '') {
  let clip = a.rows.some(z => z.clip),
    bad = a.rows.some(z => z.miss || z.tir || z.zero || !z.trans || z.hits < 2)
  let tips = bad ?
    'Check field angles, signed radii, media and spacing. Clipping permission cannot resolve misses, total internal reflection or zero power.' :
    clip ?
    'Check the clear diameters at the listed surfaces, stop and entrance pupil. If this clipping is intentional, set minimum hit and power fractions.' :
    ''
  let fail = z => z.miss || z.tir || z.zero || !z.trans || z.hits < 2 || z.hits / a.n < (pupilPlan.allowClip ? pupilPlan
    .minHits / 100 : 1) || z.trans + 1e-14 < (pupilPlan.allowClip ? pupilPlan.minPower / 100 : 0)
  let rows = a.rows.map(z => [z.field.join(', '), z.wave, z.surfaces.map(k => 'S' + k).join(', ') || '—', z.clip, z.miss, z
    .tir, z.zero ?? '—', '<span class="' + (fail(z) ? 'gold' : '') + '">' + fixed(100 * z.hits / a.n, 2) + '</span>',
    fixed(100 * z.trans, 2)
  ])
  pop('<h2>Optimization pupil</h2><p>Starting prescription / ' + fmtCount(a.n) + ' rays per field and wavelength</p>' +
    table(['X, Y (°)', 'nm', 'Surface', 'Clip', 'Miss', 'TIR', 'Zero', 'Hit %', 'Power %'], rows, 'metrics') +
    '<p>Zero counts hits without power. TIR means total internal reflection.</p>' + (a.n > 250000 ?
      '<p>Per-ray surface and zero-power details omitted for this sample size. Totals use every ray.</p>' : '') + (
      reason ? '<p class="gold">' + escapeHTML(reason) + '</p>' : '') + '<p>' + tips + '</p><div class="line">' + b(
      'Apertures…', 'apertures()', 'solid') + b('Fields & λ', 'closeDialog();settings()', 'solid') + (!bad && clip && !cur
      .p.adaptive ? b('Enable clipping…',
        'closeDialog();pupilPlan.allowClip=true;changePolicy();document.querySelector(\'[aria-label=&quot;Minimum hits&quot;]\')?.focus()',
        'solid') : '') + b('Close', 'closeDialog()', 'push action') + '</div>')
}

function verifyPupil(q) {
  let p = q.pupil
  if (!p) return ''
  return '<div class="info pupilReport ' + (p.ok ? '' : 'gold') + '">' + (p.ok ? 'Pupil limits met' :
      'Pupil verification failed') +
    (p.reason ? '<br>' + escapeHTML(p.reason) : '') +
    '<br>Minimum hit rate ' + fixed(100 * p.hit, 4) + '% &emsp; Power ' + fixed(100 * p.power, 4) + '%' +
    '<br>Independent hit rate ' + fixed(100 * p.independent_hit, 4) + '% &emsp; Power ' + fixed(100 * p.independent_power,
      4) + '%' +
    '<br>Fewest surviving rays ' + p.min_hits + (p.allow ? '' : ' &emsp; Lost rim probes ' + p.rim_lost) + '</div>'
}

function failedTrial() {
  return review && draft.run.pupil?.ok === false
}

function customNote() {
  let expr = review ? '<code>' + escapeHTML(formula) + '</code><br>' : ''
  return '<div class="info">' + expr +
    'Custom expressions use unit-power spots. Aggregates include every field and wavelength, even zero-weight channels.</div>'
}

function spotReference(i) {
  let token = 'S' + (i + 1),
    alias = i < 26 ? String.fromCharCode(65 + i) : null
  let names = formula.match(/\b(?:S[1-9]\d*|[A-Z]|worst|mean)\b/g) || []
  let label = alias && names.includes(alias) ? token + ' (' + alias + ')' : token
  return names.some(n => n === token || n === alias || n === 'worst' || n === 'mean') ? '<b class="blue">' + label +
    '</b>' : label
}

function referenceIssue() {
  if (custom) return /\bremoved_/.test(formula) ? 'Replace removed references in the custom expression.' : ''
  let i = goals.findIndex(g => g.field_index === -1 || g.wavelength_nm === -1)
  return i < 0 ? '' : 'Reassign the deleted field or wavelength in operand ' + (i + 1) + '.'
}

function canSolve() {
  if (referenceIssue()) return referenceIssue()
  let x = pupilPlan
  if (x.allowClip && !(x.minHits > 0 && x.minHits < 100 && x.minPower > 0 && x.minPower <= 100 && (custom || x.penalty >
    0)))
  return 'Enter minimum hits above 0 and below 100%, minimum power above 0 and up to 100%, and a positive clipping penalty.'
  let total = counts[1] * bundles()
  if (!custom && total > 5000000)
  return 'Weighted optimization supports up to 5,000,000 rays across all bundles. Reduce optimization sampling to ' +
    fmtCount(Math.floor(5000000 / bundles())) + ' or fewer per bundle.'
  if (!custom && total * goals.length * Math.max(1, Object.keys(bounds).length) > 32000000)
  return 'The weighted solver exceeds its Jacobian budget. Reduce optimization rays, variables or operands.'
  return ''
}

function solverChoice() {
  let note = strategy === 'poll' ? 'Derivative-free search. Suitable for worst-case scores and absolute values.' : custom ?
    'Finite differences with the native damped search. For sharp corners, try Native poll.' :
    'Uses the sequential surface solver with weighted residuals.'
  return '<div class="strip">Solver</div><div class="line">' + options(Object.entries(methods), strategy,
      'strategy=this.value;draw()', 'Solver') + b('Rays ' + fmtCount(counts[1]), 'sampling()', 'solid push') +
    '</div><div class="info">' + note + '<br>Verify draft and trial at ' + fmtCount(counts[2]) + ' rays per bundle.</div>'
}

function merit() {
  let html = '<div class="strip">Merit function</div><div class="line">' + options([
    [0, 'Weighted operands'],
    [1, 'Custom expression']
  ], +custom, 'custom=!!+this.value;changePolicy()', 'Merit function') + '</div>';
  if (custom) return html + customNote() +
    '<div class="info">Expression to minimize<textarea rows="3" aria-label="Custom expression" oninput="formula=this.value;updateReferenceWarning()">' +
    escapeHTML(formula) + '</textarea>Spot radii in µm &nbsp; S1 through S' + bundles() +
    ' in ray report order, wavelength varying fastest. A through Z alias the first 26 spots. Use worst, mean, power (minimum transmitted fraction), track, Rn, Tn (mm), Kn (conic) for surface n.<br>Operators &nbsp; + − * / &nbsp; min(), max(), abs()</div>';
  return html + goals.map((g, i) => {
    let key = 'goals[' + i + ']',
      poly = g.measure === 'polychromatic_rms_mm';
    return '<div class="operand"><div class="line">' + options(Object.entries(measures), g.measure, key +
        ".measure=this.value;if(this.value==='polychromatic_rms_mm')delete " + key + ".wavelength_nm;draw()",
        'Measure ' + (i + 1)) + b('Remove', 'goals.splice(' + i + ',1);draw()', 'push', goals.length === 1) +
      '</div><div class="line">' + options([...(g.field_index === -1 ? [
          [-1, 'Select field…']
        ] : []), ['', 'All fields'], ...fieldOptions()], g.field_index ?? 'all', "if(this.value==='')delete " + key +
        ".field_index;else " + key + ".field_index=+this.value;draw()", 'Field ' + (i + 1)) + (poly ? 'All colours' :
        options([...(g.wavelength_nm === -1 ? [
            [-1, 'Select λ…']
          ] : []), ['', 'All λ'], ...waves.map(w => [w, w + ' nm'])], g.wavelength_nm ?? '',
          "if(this.value==='')delete " + key + ".wavelength_nm;else " + key + ".wavelength_nm=+this.value;draw()",
          'Wavelength ' + (i + 1))) + '</div><div class="line">Target (mm) ' + num(g.target, key + '.target',
        'Target ' + (i + 1)) + ' Weight ' + num(g.weight, key + '.weight', 'Weight ' + (i + 1)) + '</div></div>'
  }).join('') + b('+ Add operand', "goals.push({measure:'effective_focal_length_mm',target:50,weight:1});draw()", 'solid',
    goals.length >= 12)
}

function num(v, d, label) {
  return '<input type="number" aria-label="' + label + '" step="any" value="' + v + '" oninput="' + d +
    '=this.valueAsNumber' + (d.startsWith('pupilPlan.') ? ';invalidateLimits()' : '') + '">'
}

function updateReferenceWarning() {
  let warning = $('referenceIssue')
  if (warning) {
    warning.textContent = referenceIssue();
    warning.hidden = !warning.textContent
  }
}

function solver() {
  if (review) return summary() + b('Review changes', 'compare()', 'action')
  return solverChoice() + pupilControls() + '<div class="strip">Variables <small class="push">Lengths in mm</small></div>' +
    table(['Vary', 'Parameter', 'Lower', 'Upper'], Object.keys(labels).map(id => [
      '<input type="checkbox" aria-label="Vary ' + id + '" onchange="setVar(\'' + id + '\',this.checked)" ' + (bounds[
        id] ? 'checked' : '') + '>', labels[id], ...[0, 1].map(j => bounds[id] ? num(bounds[id][j], "bounds['" + id +
        "'][" + j + "]", id + (j ? ' upper' : ' lower')) : '—')
    ]), 'solve') + merit()
}
async function solve() {
  if (canSolve()) return err(Error(canSolve()));
  await work(async () => {
    let res = await api('solve', {
      p: draft.p,
      bounds,
      custom,
      formula,
      goals,
      strategy,
      ...pupilPlan,
      penalty: custom ? .02 : pupilPlan.penalty,
      optimization: counts[1],
      verification: counts[2]
    });
    res.design.checked = true;
    draft.solution = saveDesign(res.design);
    draft.baseline = res.baseline;
    draft.run = res.run;
    trial = review = true;
    draw();
    compare()
  }, 'Optimizing and verifying both designs')
}

function summary() {
  let z = db[draft.solution],
    q = draft.run;
  return '<div class="strip">' + methods[q.strategy] + '<small class="push">' + escapeHTML(q.stop) + ' &nbsp; ' + q
    .iterations + ' iterations</small></div><div class="line">' + (q.custom ? 'Custom expression' : 'Weighted operands') +
    ' &emsp; ' + q.evaluations + ' evaluations &emsp; ' + fmtCount(q.rays) + ' rays / bundle</div>' + table(['Parameter',
      'Start', 'Trial'
    ], Object.keys(bounds).map(id => [labels[id], fixed(draft.p[id]), trialValue(id, z.p[id])]), 'solve') +
    '<div class="info">Solver merit &nbsp; ' + q.initial_merit.toPrecision(5) + ' → ' + q.merit.toPrecision(5) + '<br>' + (q
      .converged ? 'Converged' : 'Convergence unconfirmed') + (q.feasible === undefined ? '' : q.feasible ?
      ' &emsp; Feasible' : ' &emsp; Infeasible') + '</div><div class="strip">Geometric verification <small class="push">' +
    fmtCount(q.verification) + ' rays / bundle</small></div><div class="info ' + (q.lost || q.baseline_lost ? 'gold' : '') +
    '">Lost rays out of ' + fmtCount(q.verification * bundles()) + ' &emsp; Draft ' + fmtCount(q.baseline_lost) +
    ' &emsp; Trial ' + fmtCount(q.lost) + '</div>' + verifyPupil(q) + (q.custom ? customNote() : '') + diameterReview(z)
}

function compare() {
  let z = db[draft.solution];
  pop('<h2>Review changes</h2>' + summary() + '<div class="wideTable">' + table([...(draft.run.custom ? ['Spot'] : []),
      'Field', 'λ (nm)', 'Draft (µm)', 'Trial (µm)', 'Δ RMS (µm)'
    ], draft.baseline.rows.map((x, i) => [...(draft.run.custom ? [spotReference(i)] : []), fieldLabel(Math.floor(i /
        waves.length)), waves[i % waves.length], fixed(x.r, 2), fixed(z.rows[i].r, 2), x.r == null || z.rows[i].r ==
      null ? '—' : fixed(z.rows[i].r - x.r, 2)
    ]), 'metrics') + '</div><div class="line review">' + b('Inspect plots', "closeDialog();show('Analysis')", 'solid') +
    b('Discard', 'closeDialog();discard()', 'push') + b('Keep changes', 'closeDialog();keep()', 'action', failedTrial(),
      'Keep only a verified trial') + '</div>')
}
let gridPitch = ''

function section() {
  if (!cur.p.N) return blank()
  let p = cur.p,
    list = getRows(p),
    pos = [0],
    sag = (f, y) => f.R === null ? 0 : (y * y / f.R) / (1 + Math.sqrt(Math.max(0, 1 - (1 + f.K) * (y / f.R) ** 2)))
  for (let f of list) pos.push(pos.at(-1) + f.T)
  // Fit the visible detector footprint as well as the glass.
  let footprint = 0
  if (rays) cur.rows.forEach((row, i) => {
    if (i % waves.length !== sample % waves.length || fields !== 'Both' && i !== sample) return
    let h = Math.hypot(row.x, row.y)
    footprint = Math.max(footprint, h)
    for (let [x, y] of row.pts) footprint = Math.max(footprint, h + Math.hypot(x, y) / 1000)
  })
  let radius = Math.max(...list.map(f => f.D / 2), p.pupil / 2, footprint),
    sc = Math.min(730 / Math.max(track(), 1), 102 / radius),
    X = x => 90 + x * sc,
    Y = y => 151 - y * sc
  let pitch = 10 ** Math.floor(Math.log10(36 / sc))
  pitch *= [1, 2, 5, 10].find(x => x * pitch * sc >= 22)
  let step = pitch * sc
  gridPitch = Number(pitch.toPrecision(4)) + ' mm grid'
  let html = mesh ? '<defs><pattern id="lines" x="90" y="151" width="' + step + '" height="' + step +
    '" patternUnits="userSpaceOnUse"><path d="M0 ' + step + 'V0H' + step +
    '" fill="none" stroke="#384552" stroke-width="1.7"/></pattern></defs><rect y="-100" width="900" height="520" fill="url(#lines)"/>' :
    ''
  html += '<path stroke="#60626e" stroke-dasharray="7 6" d="M0 151H900"/>'
  let font = Math.max(13, Math.min(32, Math.ceil(10800 / (innerWidth <= 900 ? innerWidth : Math.max(550, innerWidth *
    .71)))))
  let pad = Math.max((innerWidth <= 540 ? 3 : 2) * font - 21, (font - 13) * 3 + 5)
  const text = (x, y, v, col = '#b7c9d8') => '<text style="font-size:' + font + 'px" pointer-events="none" x="' + x +
    '" y="' + y + '" fill="' + col + '" text-anchor="middle">' + escapeHTML(v) + '</text>'
  const points = (i, dir) => {
    let f = list[i] || face(null, 0, 'Air', radius * 2);
    return Array.from({
      length: 49
    }, (_, j) => {
      let y = f.D * dir * (.5 - j / 48);
      return [X(pos[i] + sag(f, y)), Y(y)]
    }).join(' ')
  }
  for (let [i, f] of list.entries())
    if (f.M !== 'Air') {
      let col = ['#87c9ff47', '#80dfbd50', '#d4a2ff50'][i % 3]
      html += '<polygon class="pick" onclick="pick(' + (i + 1) + ',4)" fill="' + col +
        '" stroke="#8fa6b5" stroke-width=".6" points="' + points(i, 1) + ' ' + points(i + 1, -1) + '"/>'
    }
  // Place selected labels first. Alternate lanes for close vertices and skip labels that cannot fit.
  let labels = [],
    ids = innerWidth <= 540 ? [
      [],
      [],
      []
    ] : [
      [],
      []
    ],
    dimensions = [
      [],
      []
    ]

  function label(lanes, x, y, dir, value, color, selected) {
    let half = String(value).length * .32 * font + (lanes === dimensions ? .62 * font : 4)
    labels.push({
      selected,
      draw() {
        let row = lanes.findIndex(line => line.every(([a, b]) => x + half < a || x - half > b))
        if (row < 0) return
        lanes[row].push([x - half, x + half])
        html += text(x, y + row * dir * (font + 4), value, color)
      }
    })
  }

  for (let [i, f] of list.entries()) {
    let j = i + 1,
      on = j === r,
      offset = X(pos[i]),
      right = X(pos[j]),
      clr = on ? '#75d6ff' : '#b4c9db'
    html += '<polyline points="' + points(i, 1) + '" stroke="' + clr + '" fill="none" stroke-width="' + (on ? 2.7 : 1.25) +
      '"/><polyline class="pick" onclick="pick(' + j + ')" points="' + points(i, 1) +
      '" stroke="transparent" fill="none" stroke-width="10"/>'
    if (j === p.stop) html += '<path stroke="#e5c386" stroke-width="3" d="M' + offset + ' ' + Y(f.D / 2) + 'v-9 M' +
      offset + ' ' + Y(-f.D / 2) + 'v9"/>'
    label(ids, offset, 31, -1, 'S' + j + (j === p.stop ? ' *' : ''), clr, on)
    if (dims) {
      let color = on && c === 4 ? '#75d6ff' : '#89a3b7'
      html += '<path d="M' + offset + ' 269v10m0 -5H' + right + 'm0 -5v10" stroke="' + color + '" stroke-width="' + (on &&
          c === 4 ? 3 : 1) + '"/><path class="pick" onclick="pick(' + j + ',4)" d="M' + offset + ' 274H' + right +
        '" stroke="transparent" stroke-width="15"/>'
      let mid = (offset + right) / 2,
        dist = +f.T.toFixed(3)
      label(dimensions, mid, 280 + font, 1, dist, color, on)
      if (right - offset > String(f.M).length * .65 * font + 12) html += text(mid, 262, f.M)
    }
  }
  label(ids, X(track()), 31, -1, 'Image', '#f1f4f6', true)
  html += '<path stroke="white" d="M' + X(track()) + ' 44V258"/>'
  html +=
    '<defs><clipPath id="sectionRays"><rect y="39" width="900" height="222"/></clipPath></defs><g clip-path="url(#sectionRays)">'
  if (rays && cur.n)
    for (let field of angles.keys())
      if (fields === 'Both' || field === Math.floor(sample / waves.length))
        for (let m = 0; m < displayRays; m++) {
          let angle = meridian(field),
            x = 0,
            y = (m / (displayRays - 1) - .5) * p.pupil - (cur.pupil_z?.[sample % waves.length] || 0) * Math.tan(angle),
            idx = cur.n[sample % waves.length],
            n = 1,
            pass = true,
            pts = [
              [0, Y(y - 90 / sc * Math.tan(angle))]
            ]
          for (let [i, f] of list.entries()) {
            let sl = Math.tan(angle),
              u = y + (pos[i] - x) * sl,
              h = u,
              z = 0,
              d = 0
            for (let j = 0; j < 12; j++) {
              let den = f.R === null ? 1 : 1 - (1 + f.K) * (h / f.R) ** 2
              if (den <= 0) {
                pass = false;
                break
              }
              d = f.R === null ? 0 : h / (f.R * Math.sqrt(den));
              z = sag(f, h)
              let delta = (h - u - sl * z) / (1 - sl * d)
              if (Math.abs(delta) < 1e-9) break
              h -= delta;
              if (j === 11) pass = false
            }
            if (!pass) break
            x = pos[i] + z;
            y = h;
            pts.push([X(x), Y(y)])
            let normal = -Math.atan(d),
              a = n / idx[i] * Math.sin(angle - normal)
            if (Math.abs(a) > 1 || Math.abs(y) > f.D / 2 + 1e-7) {
              pass = false;
              break
            }
            angle = normal + Math.asin(a);
            n = idx[i]
          }
          if (pass) pts.push([X(track()), Y(y + (track() - x) * Math.tan(angle))])
          html += '<polyline fill="none" stroke="' + fieldColor(field) + '" pointer-events="none" points="' + pts.join(
            ' ') + '"/>'
        }
  html += '</g>'
  labels.sort((a, b) => Number(b.selected) - Number(a.selected)).forEach(item => item.draw())
  let w = 900 / zoom,
    center = X(pos[Math.max(0, r - 1)])
  return '<svg viewBox="' + Math.max(0, Math.min(900 - w, center - w / 2)) + ' ' + (160 - (160 + pad) / zoom) + ' ' + w +
    ' ' + (320 + 2 * pad) / zoom + '">' + html + '</svg>'
}

function losses() {
  let sum = k => cur.rows.reduce((n, z) => n + z[k], 0)
  if (cur.issue) return '<span class="gold">' + (cur.p.N ? 'Trace unavailable' : 'No surfaces') + '</span>'
  let undersampled = cur.rows.filter(z => z.hits < 2).length
  return (cur.pupil?.ok === false || failedTrial() ? '<span class="gold failedCheck">Verification failed</span>' : '') +
    (undersampled ? '<span class="gold">RMS unavailable for ' + undersampled + ' bundle' + (undersampled === 1 ? '' : 's') +
      ' with fewer than 2 hits</span>' : '') +
    '<span class="' + (sum('hits') < bundles() * nRays() ? 'gold' : '') + '">' + sum('hits').toLocaleString('en-US') +
    ' / ' + (bundles() * nRays()).toLocaleString('en-US') + ' hits</span><span class="desktop">' + sum('clip') +
    ' clipped &emsp; ' + sum('miss') + ' missed &emsp; ' + sum('tir') + ' TIR</span>'
}

function graph(xs, ys, ys2, unit) {
  let max = xs.at(-1),
    x = i => 39 + 280 * xs[i] / max,
    y = v => 175 - v * 150;
  let g = '<svg viewBox="0 0 335 224" width="100%" style="background:#14171b">';
  for (let i = 0; i < 5; i++) {
    let u = 39 + 70 * i,
      v = 175 - i * 37.5;
    g += '<path d="M39 ' + v + 'H319 M' + u +
      ' 25V175" stroke="#323b43"/><g fill="#c7d3de" font-size="11"><text x="5" y="' + (v + 4) + '">' + fixed(i / 4, 2) +
      '</text><text text-anchor="middle" x="' + u + '" y="192">' + fixed(max * i / 4, 0) + '</text></g>'
  }
  for (let [a, col] of [
      [ys, '#8ad6ff'],
      [ys2, '#ffbf69']
    ])
    if (a) g += '<polyline fill="none" stroke="' + col + '" stroke-width="1.6" points="' + a.map((v, i) => x(i) + ',' + y(
      v)).join(' ') + '"/>'
  return g + '<text x="175" y="215" fill="#bbcbd5" text-anchor="middle">' + unit + '</text></svg>'
}
let surfaceMode = {
    PSF: true,
    MTF: false
  },
  pitch = .59,
  yaw = .68,
  logZ = false,
  extent = 0,
  activeSurface
const palette = ['#1b2851', '#294eaa', '#208cdc', '#30cdc4', '#8fd67a', '#ede453', '#ff9939', '#ec4a28', '#fff4ce']

function gradient(u) {
  const v = Math.max(0, Math.min(.999999, u)) * (palette.length - 1),
    i = Math.floor(v)
  return 'rgb(' + [1, 3, 5].map(j => Math.round(parseInt(palette[i].slice(j, j + 2), 16) * (1 - v + i) + parseInt(palette[
    i + 1].slice(j, j + 2), 16) * (v - i))).join(',') + ')'
}
const lut = Array.from({
  length: 256
}, (_, i) => gradient(i / 255))

function plotSurface(a, large = false) {
  activeSurface = a
  const id = large ? 'expandedSurface' : 'surface',
    isPSF = kind === 'PSF',
    n = isPSF ? a.psfN : samples,
    unit = isPSF ? 'µm' : 'lp/mm',
    dx = isPSF ? a.dx * samples / n : a.f[1]
  if (!a.values) a.values = {}
  if (!a.values[kind]) a.values[kind] = new Float32Array(Uint8Array.from(atob(a[kind]), v => v.charCodeAt(0)).buffer)
  let data = a.values[kind],
    half = n / 2,
    lim = half - 1
  if (!extent) {
    let outer = 1
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++)
        if (data[j * n + i] > (isPSF ? .01 : .065)) outer = Math.max(outer, Math.abs(i - half), Math.abs(j - half))
    lim = Math.min(lim, Math.max(8, Math.ceil(outer * 1.25)))
  } else lim = Math.min(lim, Math.ceil(half / extent))
  let range = fixed(dx * lim, 1)
  let h = '<div class="strip">' + (isPSF ? 'PSF / Interpolated intensity' : 'MTF / Modulation') +
    '<span class="push"></span>' + (large ? b('Close', 'closeDialog();draw()', 'solid') : b('Expand', 'expandSurface()',
      'solid')) + '</div>'
  h += '<canvas tabindex="0" aria-label="Rotate ' + kind + ' surface with arrow keys" id="' + id +
    '" style="display:block;touch-action:none;cursor:grab;background:#11161c;width:100%;height:' + (large ?
      'min(62vh,610px)' : 'clamp(240px,32vh,375px)') +
    '"></canvas><div class="line">0 <span style="height:9px;flex:1;background:linear-gradient(to right,' + palette.join(
    ',') + ')"></span> 1 &emsp; ' + (logZ ? 'Log scale' : 'Linear') + '</div><div class="line">T, S &nbsp; ±' + range +
    ' ' + unit + '<span class="push"></span>Drag to rotate</div><div class="line">' + options([
      [0, 'Auto range'],
      [1, 'Full grid'],
      [2, '½ range'],
      [4, '¼ range'],
      [8, '⅛ range']
    ], extent, 'extent=+this.value;refreshSurface()', 'Axis range') + '<label><input type="checkbox" ' + (logZ ? 'checked' :
      '') + ' onchange="logZ=this.checked;refreshSurface()">Log height</label>' + b('Reset',
      'yaw=.68;pitch=.59;logZ=false;extent=0;refreshSurface()', 'solid push') + '</div>'
  requestAnimationFrame(() => {
    let canvas = $(id);
    if (!canvas) return
    const ctx = canvas.getContext('2d'),
      W = canvas.clientWidth,
      H = canvas.clientHeight,
      D = Math.max(2, devicePixelRatio)
    canvas.width = W * D;
    canvas.height = H * D;
    ctx.scale(D, D)

    function paint() {
      ctx.clearRect(0, 0, W, H)
      const co = Math.cos(yaw),
        si = Math.sin(yaw),
        sp = Math.sin(pitch),
        cp = Math.cos(pitch),
        width = Math.min(W * .294, H / (2.85 * sp + 1.38 * cp + 1)),
        height = width * 1.38 * cp
      const project = (x, y, z) => [W / 2 + width * (co * x - si * y), H / 2 + height / 2 - width * sp * (si * x + co *
        y) - height * z]
      const line = (p, q, col) => {
        ctx.beginPath();
        ctx.moveTo(...p);
        ctx.lineTo(...q);
        ctx.strokeStyle = col;
        ctx.stroke()
      }
      const sx = si > 0 ? 1 : -1,
        sy = co > 0 ? 1 : -1;
      ctx.lineWidth = .7;
      ctx.font = (large ? 12 : 10) + 'px Menlo,monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle'
      for (let i = 0; i <= 4; i++) {
        let u = i / 4,
          v = 2 * u - 1
        for (let [x, y] of [
            [sx, sy],
            [-sx, sy],
            [sx, -sy]
          ]) line(project(x, y, 0), project(x, y, 1), '#445061')
        line(project(-sx, sy, u), project(sx, sy, u), '#34404d');
        line(project(sx, -sy, u), project(sx, sy, u), '#34404d')
        line(project(v, sy, 0), project(v, sy, 1), '#34404d');
        line(project(sx, v, 0), project(sx, v, 1), '#34404d')
      }
      const steps = large ? 144 : 96,
        rows = []

      function heightAt(x, y) {
        let i = Math.floor(x),
          j = Math.floor(y),
          k = j * n + i,
          u = x - i,
          v = y - j
        return (1 - v) * ((1 - u) * data[k] + u * data[k + 1]) + v * ((1 - u) * data[k + n] + u * data[k + n + 1])
      }
      for (let j = 0; j <= steps; j++) {
        let row = [],
          y = sy * (1 - 2 * j / steps)
        for (let i = 0; i <= steps; i++) {
          let x = sx * (1 - 2 * i / steps),
            z = heightAt(half + x * lim, half + y * lim)
          if (logZ) z = Math.log1p(999 * z) / Math.log(1000)
          row.push([...project(x, y, z), z])
        }
        rows.push(row)
      }
      for (let j = 1; j <= steps; j++)
        for (let i = 1; i <= steps; i++) {
          let p = rows[j - 1][i - 1],
            q = rows[j - 1][i],
            r = rows[j][i],
            s = rows[j][i - 1]
          let v = (p[2] + q[2] + r[2] + s[2]) / 4
          ctx.beginPath();
          ctx.moveTo(p[0], p[1]);
          ctx.lineTo(q[0], q[1]);
          ctx.lineTo(r[0], r[1]);
          ctx.lineTo(s[0], s[1]);
          ctx.closePath();
          ctx.fillStyle = ctx.strokeStyle = lut[Math.round(v * 255)];
          ctx.fill();
          ctx.lineWidth = .55;
          ctx.stroke()
          ctx.lineWidth = .55
          if (j % Math.max(1, Math.floor(steps / 16)) === 0) line(s, r, '#d7efff50')
          if (i % Math.max(1, Math.floor(steps / 16)) === 0) line(q, r, '#d7efff50')
        }
      ctx.fillStyle = '#c0d4e5'
      let [originX, originY] = project(-sx, -sy, 0)
      for (let axis of [0, 1]) {
        let [a, b] = axis ? project(-sx, sy, 0) : project(sx, -sy, 0), dir = Math.sign(a - originX) || 1;
        for (let f of (large ? [0, .25, .5, .75, 1] : [0, .5, 1])) {
          let v = (axis ? sy : sx) * (2 * f - 1) * dx * lim
          ctx.fillText(f === .5 ? (axis ? 'S' : 'T') + ' (' + unit + ')' : fixed(v, large ? 1 : 0), originX + (a -
            originX) * f + dir * (large ? 29 : 18), originY + (b - originY) * f + (large ? 16 : 12))
        }
      }
      let left = project(-sx, sy, 0)[0] < project(sx, -sy, 0)[0]
      for (let f of [0, .5, 1]) {
        let [x, y] = project(left ? -sx : sx, left ? sy : -sy, f)
        ctx.fillText(logZ && f === .5 ? '0.031' : String(f), x - 12, y - 6)
      }
    }
    let last
    canvas.onpointerdown = e => {
      canvas.setPointerCapture(e.pointerId);
      last = [e.clientX, e.clientY]
    }
    canvas.onpointermove = e => {
      if (!last) return;
      yaw += (e.clientX - last[0]) * .012;
      pitch = Math.min(1.42, Math.max(.12, pitch + (e.clientY - last[1]) * .01));
      last = [e.clientX, e.clientY];
      paint()
    }
    canvas.onlostpointercapture = () => last = null
    canvas.onkeydown = e => {
      if (e.key.startsWith('Arrow')) {
        e.stopPropagation();
        e.preventDefault();
        yaw += e.key === 'ArrowLeft' ? -.1 : e.key === 'ArrowRight' ? .1 : 0;
        pitch = Math.min(1.42, Math.max(.12, pitch + (e.key === 'ArrowUp' ? .08 : e.key === 'ArrowDown' ? -.08 : 0)));
        paint()
      }
    }
    paint()
  })
  return h
}

function expandSurface() {
  pop('<div class="largeplot">' + plotSurface(activeSurface, true) +
    '<div class="info">T = tangential &emsp; S = sagittal &emsp; ' + fieldLabel(Math.floor(sample / waves.length)) +
    ' &emsp; ' + (channel === -1 ? 'Polychromatic' : waves[channel] + ' nm') + ' &emsp; ' + samples +
    ' pupil samples</div></div>')
}

function refreshSurface() {
  if ($('expandedSurface')) expandSurface();
  else draw()
}

function analysis() {
  let html = '<div class="tabs">' + ['Spots', 'MTF', 'PSF', 'Energy', 'OPD', 'Focus', 'Fresnel'].map(v => b(v, "kind='" +
    v + "';draw()", kind === v ? 'on' : '')).join('') + '</div>';
  if (kind === 'Focus') return html + focusUI()
  if (kind === 'Fresnel') return html + fresnel()
  if (kind === 'Spots') return html + plots() + metrics()
  let field = Math.floor(sample / waves.length),
    id = [trial ? draft.solution : key, field, channel, samples].join('/'),
    a = images[id];
  html += '<div class="line">Field ' + options(fieldOptions(), field,
    'choose(waves.length*Number(this.value)+sample%waves.length)', 'Imaging field') + options([
    [-1, 'Polychromatic'], ...waves.map((w, i) => [i, w + ' nm'])
  ], channel, 'channel=+this.value;draw()', 'Imaging wavelength') + '</div><div class="line">Pupil samples ' + options([
    128, 256, 512
  ].map(n => [n, n]), samples, 'samples=+this.value;draw()', 'Pupil samples') + '</div>'
  if (!a) {
    if (!loading[id]) {
      for (let old of Object.keys(images).slice(0, -5)) {
        delete images[old];
        delete loading[old]
      }
      loading[id] = true;
      api('image', {
        p: cur.p,
        samples,
        field,
        channel
      }).then(x => images[id] = x).catch(e => images[id] = {
        error: e.message
      }).finally(draw)
    }
    return html + '<div class="info">Computing diffraction…</div>'
  }
  if (a.error) return html + '<div class="info gold">' + escapeHTML(a.error) + '</div>'
  if (kind === 'OPD') html += '<div class="strip">Wavefront error in waves</div>' + table(['nm', 'RMS', 'P–V',
    'Max / step'], a.opd.map((o, i) => [o.wavelength_nm, fixed(o.opd_rms_waves), fixed(o.opd_pv_waves), fixed(o
      .max_waves_per_sample)]), 'metrics')
  if (kind === 'MTF' || kind === 'PSF') {
    html += '<div class="tabs">' + b(kind === 'PSF' ? 'Intensity map' : 'T / S curves', 'surfaceMode[kind]=false;draw()',
        surfaceMode[kind] ? '' : 'on') + b('3D surface', 'surfaceMode[kind]=true;draw()', surfaceMode[kind] ? 'on' : '') +
      '</div>'
    if (surfaceMode[kind]) html += plotSurface(a)
  }
  if (kind === 'MTF' && !surfaceMode.MTF) html +=
    '<div class="strip">Modulation transfer</div><div class="line"><span class="blue">Tangential</span><span class="gold">Sagittal</span></div>' +
    graph(a.f, a.mtf, a.sag, 'Spatial frequency (lp/mm)') + table(['lp/mm', 'Tangential', 'Sagittal'], [10, 20, 40, 80]
      .filter(v => v < a.f.at(-1)).map(v => {
        let i = a.f.findIndex(f => f >= v);
        return [v, ...[a.mtf, a.sag].map(y => fixed(y[i - 1] + (v - a.f[i - 1]) / (a.f[i] - a.f[i - 1]) * (y[i] - y[i -
          1]), 4))]
      }), 'metrics')
  if (kind === 'Energy') html += '<div class="strip">Encircled energy</div>' + graph(a.ee.map((_, i) => i * a.dx), a.ee,
    null, 'Radius (µm)') + table(['Fraction', 'Radius (µm)'], [50, 80, 90].map(v => [v + '%', fixed(a.ee.findIndex(z =>
    z >= v / 100) * a.dx, 2)]), 'metrics')
  if (kind === 'PSF' && !surfaceMode.PSF) {
    html += '<div class="strip">Point spread function</div><canvas id="heat" style="width:100%" width="' + samples +
      '" height="' + samples + '"></canvas><div class="line">Log intensity &emsp; ' + fixed(samples * a.dx, 1) +
      ' µm across</div>';
    let n = samples;
    requestAnimationFrame(() => {
      if (!$('heat')) return;
      let ctx = $('heat').getContext('2d'),
        img = ctx.createImageData(n, n);
      a.psf.forEach((v, i) => img.data.set([v * 1.6, Math.max(0, v * 1.75 - 150), Math.min(255, v * .8 + 18), 255], 4 *
        ((n - 1 - Math.floor(i / n)) * n + i % n)));
      ctx.putImageData(img, 0, 0)
    })
  }
  return html + '<div class="info">Strehl &nbsp; ' + fixed(a.strehl, 5) + '<br>Pixel pitch &nbsp; ' + fixed(a.dx, 3) +
    ' µm<br>Check convergence by increasing pupil samples.</div>'
}

function analyze(x) {
  kind = x;
  show('Analysis')
}

function lower() {
  if (mode === "Ray report" && !cur.rows.length) mode = "Prescription";
  return '<div class="tabs">' + ['Prescription', 'System', 'First order', 'Ray report'].map(a => b(a, "mode='" + a +
    "';draw()", mode === a ? 'on' : '')).join('') + '<small class="push desktop">Surface data in mm</small></div>' + (
    mode === 'Prescription' ? grid() : mode === 'First order' ? firstOrder() : mode === 'System' ? table(['Setting',
      'Value', 'Units'
    ], [
      ['Entrance pupil', b(fixed(cur.p.pupil, 3), 'settings()', 'solid'), 'mm'],
      ['Fields (X, Y)', b(angles.map(f => '(' + f.join(', ') + ')').join(' / '), 'settings()', 'solid', review), 'deg'],
      ['Wavelengths', b(waves.join(', '), 'settings()', 'solid', review), 'nm'],
      ['Object', 'Infinity', ''], ...stages.map((v, i) => [v, b(fmtCount(counts[i]), 'sampling()', 'solid'),
        'rays / bundle'
      ]), ['Transmission', 'Fresnel', ''],
      ['Total track', fixed(track()), 'mm']
    ], 'metrics') : '<div class="sheet">' + table(['Field', 'λ (nm)', 'Hits', 'Clip', 'Miss', 'TIR', 'X (mm)', 'Y (mm)',
      'RMS (µm)'
    ], cur.rows.map((x, i) => [b(fieldLabel(Math.floor(i / waves.length)), 'choose(' + i + ')', sample === i ? 'on' :
      ''), waves[i % waves.length], x.hits, x.clip, x.miss, x.tir, fixed(x.x, 5), fixed(x.y, 5), rms(x, 3)])) + '</div>')
}

function compactTools() {
  let extra = [
    ['Open design…', 'loadFile()'],
    ['Download YAML', 'download()'],
    ['Undo', 'undo()'],
    ['Redo', 'undo(true)'],
    ['Fit section', 'setZoom(1)'],
    ['Zoom in', 'setZoom(zoom*1.3)'],
    ['Zoom out', 'setZoom(zoom/1.3)'],
    [rays ? 'Hide rays' : 'Show rays', 'rays=!rays;draw()'],
    ['Ray sampling', 'sampling()'],
    ...(cur.p.N ? [
      [mesh ? 'Hide grid' : 'Show grid', 'mesh=!mesh;draw()']
    ] : []),
    [dims ? 'Hide dimensions' : 'Show dimensions', 'dims=!dims;draw()']
  ]
  let actions = review ?
    b('Draft', 'trial=false;draw()', trial ? '' : 'on') + b('Trial', 'trial=true;draw()', trial ? 'on' : '') + b('Review',
      'compare()', 'action') :
    b('Save', 'saveLens()', 'solid', !dirty()) + b('Fields & λ', 'settings()', 'solid') + b(cur.checked && !cur.stale ?
      'Preview' : 'Verify', 'verify()', 'solid', !cur.p.N || !!cur.issue) +
    (innerWidth >= 630 ? b('↶ Undo', 'undo()', '', !historyList.length) + b('↷ Redo', 'undo(true)', '', !future.length) + b(
      'Ray sampling', 'sampling()', 'solid') : '') +
    b('Optimize', 'optimize()', 'action')
  return '<div class="tools">' + actions + '<span class="push"></span>' + menu('More ▾', review ? extra.slice(4) : extra) +
    '</div>'
}

function draw() {
  if (!db[key]) return;
  let prev = document.querySelector('.spots'),
    left = prev?.scrollLeft || 0,
    top = prev?.scrollTop || 0
  let aside = document.querySelector('aside'),
    scroll = aside?.dataset.side === side ? aside.scrollTop : 0
  draft = db[key];
  cur = trial ? db[draft.solution] : review ? draft.baseline : draft;
  syncSpec();
  if (cur.p.adaptive) pupilPlan.allowClip = false;
  t = trial;
  k = sample;
  refresh();
  let head = '<header>' +
    menu('Design', [
      ['New lens…', 'newDoc()'],
      ['Open design…', 'loadFile()'],
      ['Import YAML…', "parent.workspaceAction('l')"],
      ['Save', 'saveLens()'],
      ['Download YAML', 'download()'],
      ['System settings', 'settings()'],
      ['Clear apertures…', 'apertures()'],
      ['Prescription', "mode=\'Prescription\';mobile=false;draw()"],
      ['Ray sampling', 'sampling()'],
      ['System data', "mode=\'System\';mobile=false;draw()"]
    ]) + menu('View', [
      ['Fit section', 'setZoom(1)', 'F'], ...(cur.p.N ? [
        [mesh ? 'Hide grid' : 'Show grid', 'mesh=!mesh;draw()']
      ] : []), ['Toggle dimensions', 'dims=!dims;draw()'],
      ['Float / dock spots', 'floatPlot()']
    ]) + menu('Analyze', [
      ['Spot diagrams', "analyze(\'Spots\')"],
      ['MTF', "analyze(\'MTF\')"],
      ['PSF', "analyze(\'PSF\')"],
      ['Encircled energy', "analyze(\'Energy\')"],
      ['Ray report', "mode=\'Ray report\';mobile=false;draw()"],
      ['Through focus', "analyze('Focus')"],
      ['First-order data', "mode='First order';mobile=false;draw()"],
      ['Wavefront', "analyze('OPD')"],
      ['Fresnel reflectance', "analyze('Fresnel')"],
      ['Optimization', 'optimize()'],
      ['Tolerancing', "show('Tolerance')"]
    ]) + '<b class="push docname">' + escapeHTML(cur.p.name) + '' + (dirty() ? ' *' : '') +
    '</b><span class="muted desktop">/ &nbsp; Lens Design</span></header>';
  let tools = '<div class="tools">' + b('New', 'newDoc()', 'solid', review) + b('Open', 'loadFile()', 'desktop solid',
      review) + b('Save', 'saveLens()', 'solid', review || !dirty()) + b('↶ Undo', 'undo()', '', review || !historyList
      .length) + b('↷ Redo', 'undo(true)', 'mini', review || !future.length) + '<i class="sep"></i>' + b('Fit',
      'setZoom(1)') + b('−', 'setZoom(zoom/1.3)', 'solid', zoom === 1) + b('+', 'setZoom(zoom*1.3)', 'solid', zoom === 4) +
    '<i class="sep"></i><label><input type="checkbox" ' + (rays ? 'checked' : '') +
    ' onchange="rays=this.checked;draw()">Show rays</label>' + b('Fields & λ', 'settings()', 'solid', review) + b(
      'Ray sampling', 'sampling()', 'solid') + (cur.p.N ? '<label><input type="checkbox" ' + (mesh ? 'checked' : '') +
      ' onchange="mesh=this.checked;draw()">Grid</label>' : '') + (review ? '' : b(cur.checked && !cur.stale ?
      'Return to preview' : 'Verify', 'verify()', 'solid', !cur.p.N || !!cur.issue)) +
    '<label class="desktop"><input type="checkbox" ' + (dims ? 'checked' : '') +
    ' onchange="dims=this.checked;draw()">Dimensions</label><span class="push"></span>' + (review ? b('Draft',
      'trial=false;draw()', trial ? '' : 'on') + b('Trial', 'trial=true;draw()', trial ? 'on' : '') + b('Review',
      'compare()', 'action') : b('Optimize', 'optimize()', 'action')) + '</div>'
  let view =
    '<div class="strip"><span class="desktop">Optical section</span><small class="optional desktop">Meridional / 1:1</small><span class="push"></span><small>Field</small>' +
    options(fieldOptions(), Math.floor(sample / waves.length),
      'choose(waves.length*Number(this.value)+sample%waves.length)', 'Active field') + options(waves.map((x, i) => [i, x +
      ' nm'
    ]), sample % waves.length, 'choose(sample-sample%waves.length+Number(this.value))', 'Wavelength') + options([
      ['Both', 'All fields'],
      ['Single', 'Active only']
    ], fields, 'fields=this.value;draw()', 'Visible fields') + '</div>';
  let drawing = section()
  let legend = rays && cur.n ? angles.map((_, i) => fields === 'Both' || i === Math.floor(sample / waves.length) ?
    '<span><i style="color:' + fieldColor(i) + '"></i>' + fieldLabel(i) + '</span>' : '').join('') : ''
  if (mesh && cur.p.N) legend += '<span class="pitch">' + gridPitch + '</span>'
  let stage = (legend ? '<div class="key">' + legend + '</div>' : '') + '<div class="stage">' + drawing +
    '</div><div class="line"><span class="desktop">Pupil Ø ' + fixed(cur.p.pupil, 2) + ' mm &emsp; Track ' + fixed(
  track()) + ' mm</span><span class="push num">' + fieldLabel(Math.floor(sample / waves.length)) + ' &nbsp; ' + waves[
      sample % waves.length] + ' nm &nbsp; RMS ' + rms(cur.rows[sample], 2) + ' µm</span></div>';
  let tabs = '<div class="tabs mobile">' + b('Table', 'mobile=false;draw()', !mobile ? 'on' : '') + ['Analysis', 'Optimize',
    'Tolerance'
  ].map(a => b(a, "show('" + a + "')", mobile && side === a ? 'on' : '')).join('') + '</div>';
  let panel = '<aside data-side="' + side + '"><div class="tabs desktop">' + ['Analysis', 'Optimize', 'Tolerance'].map(a =>
    b(a, "show('" + a + "')", side === a ? 'on' : '')).join('') + '</div><div class="ana">' + (cur.pupil && !review ?
    verifyPupil(cur) : '') + (cur.issue ? '<div class="strip">' + (cur.p.N ? 'Check prescription' : 'Surface data') +
    '</div><div class="info">' + escapeHTML(cur.issue) +
    '<p>Thickness runs from this vertex to the next. The final thickness ends at the image.</p><p>For a cemented group, choose glass after consecutive rows and air after the last face.</p></div>' :
    side === 'Analysis' ? analysis() : side === 'Tolerance' ? tolerance() : solver()) + '</div>' + (review ?
    '<div class="line review">' + b('Draft', 'trial=false;draw()', trial ? '' : 'on') + b('Trial', 'trial=true;draw()',
      trial ? 'on' : '') + b('Discard', 'discard()', 'push solid') + b('Keep changes', 'keep()', 'action', failedTrial(),
      'Keep only a verified trial') + '</div>' : side === 'Optimize' && !cur.issue ? '<div class="line review">' +
    '<span id="referenceIssue" class="gold" role="alert" ' + (referenceIssue() ? '' : 'hidden') + '>' + referenceIssue() +
    '</span>' + b('Run optimization', 'solve()', 'action push') + '</div>' : '') + '</aside>';
  $('app').innerHTML = head + (innerWidth <= 1100 ? compactTools() : tools) + '<main class="' + (mobile ? 'showAnalysis' :
      '') + '"><article>' + view + stage + tabs +
    '<div class="grip" onpointerdown="resizeDock(event)"></div><div id="dock" class="dock" ' + (height ? 'style="height:' +
      height + 'px"' : '') + '>' + lower() + '</div></article>' + panel + '</main><footer><span class="' + (cur.stale || cur
      .pupil?.ok === false || failedTrial() ? 'gold' : 'ok') + '">' + (review ? trial ? 'Trial' : 'Draft' : stageLabel()) +
    '</span>' + losses() + '<span class="push">Fresnel</span><span class="desktop">' + nRays() + (nRays() === 1 ? ' ray' :
      ' rays') + ' per field and wavelength</span>' + '</footer>';
  if (!$('float').hidden) $('float').innerHTML = '<div class="strip" onpointerdown="movePlot(event)">Spot diagrams (µm)' +
    b('Dock', 'floatPlot()', 'push solid') + '</div>' + spots() + '<div class="line">' + span() +
    ' µm across &emsp; Centroid origin</div>';
  document.querySelector('aside').scrollTop = scroll
  document.querySelector('.spots')?.scrollTo(left, top)
}

function drag(fn) {
  document.onpointermove = fn;
  document.onpointerup = () => document.onpointermove = null
}

function resizeDock(e) {
  let el = $('dock'),
    bottom = el.getBoundingClientRect().bottom;
  drag(ev => {
    height = Math.max(160, Math.min(innerHeight - 355, bottom - ev.clientY));
    el.style.height = height + 'px'
  })
}

function movePlot(e) {
  if (e.target.tagName === 'BUTTON') return;
  let el = $('float'),
    x = e.clientX - el.offsetLeft,
    y = e.clientY - el.offsetTop;
  drag(ev => {
    el.style.left = Math.max(0, Math.min(innerWidth - el.offsetWidth, ev.clientX - x)) + 'px';
    el.style.top = Math.max(0, Math.min(innerHeight - 40, ev.clientY - y)) + 'px'
  })
}
document.addEventListener('click', e => {
  document.querySelectorAll('details[open]').forEach(el => {
    if (!el.contains(e.target)) el.open = false
  })
})
window.onresize = () => {
  height = 0;
  draw()
}
document.onkeydown = e => {
  if ((e.ctrlKey || e.metaKey) && !$('dlg').open) {
    const code = e.key.toLowerCase()
    if (['s', 'n', 'o', 'l'].includes(code)) {
      e.preventDefault()
      if (code === 's') saveLens()
      else parent.workspaceAction(code === 'o' && e.shiftKey ? 'l' : code)
      return
    }
  }
  if (busy || saving || $('dlg').open || e.target.matches('input,select,textarea')) return;
  if (e.key === 'Escape') {
    closeMenus();
    $('float').hidden = true;
    draw();
    return
  }
  if (e.key === 'f' || e.key === 'F') {
    setZoom(1);
    return
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    undo(e.shiftKey);
    return
  }
  if (e.key.toLowerCase() === 'v' && variable() && mode === 'Prescription') {
    setVar(variable(), !bounds[variable()]);
    return
  }
  if (mode !== 'Prescription' || mobile && innerWidth <= 900) return;
  let i = r,
    j = c;
  if (e.key === 'Insert') {
    e.preventDefault();
    insertMenu();
    return
  }
  if (e.key === 'Delete' && e.target.id === 'current') {
    e.preventDefault();
    removeRow();
    return
  }
  if (e.key === 'ArrowUp') i--;
  else if (e.key === 'ArrowDown') i++;
  else if (e.key === 'ArrowLeft') j--;
  else if (e.key === 'ArrowRight') j++;
  else if (e.key === 'Enter' && e.target.id === 'current') {
    e.preventDefault();
    dialogSurface();
    return
  } else if (['+', '=', '-'].includes(e.key) && $('value')) {
    e.preventDefault();
    step(e.key === '-' ? -1 : 1);
    $('current')?.focus();
    return
  } else return
  e.preventDefault();
  selectCell(Math.max(0, Math.min(cur.p.N + 1, i)), Math.max(0, Math.min(8, j)), true)
}


// Home owns tabs and file operations. This frame owns the live prescription and its history.
const file = window.frameElement?.dataset.file
let saved, version, saving = false

function prescription() {
  const {
    rays,
    ...data
  } = db[key].p
  return JSON.stringify(data)
}

function dirty() {
  return !!db[key] && (review || saved !== prescription())
}
async function saveForClose() {
  if (review) throw Error('Keep or discard the trial before saving.')
  if (busy || saving) throw Error('Wait for the current operation to finish.')
  if (!dirty()) return
  saving = true
  $('app').inert = true
  try {
    const data = prescription()
    const result = await api('save', {
      file,
      version,
      p: db[key].p
    })
    version = result.version
    saved = data
    draw()
  } finally {
    saving = false
    $('app').inert = false
  }
}

function saveLens() {
  if (!busy && !saving && !$('dlg').open) saveForClose().catch(err)
}
window.__viewer = {
  dirty,
  sceneDirty: dirty,
  saving: () => busy || saving,
  saveForClose,
  discardRecovery() {},
  editAction(action) {
    if (action === 's') saveLens()
    if (action === 'z' || action === 'y') undo(action === 'y')
  },
  canReload: () => false
}
window.addEventListener('beforeunload', event => {
  if (dirty() || saving) {
    event.preventDefault();
    event.returnValue = true
  }
})
async function openLens() {
  $('app').textContent = 'Opening prescription…'
  const result = await api('open', {
    file,
    preview: counts[0]
  })
  version = result.version
  db[key] = result.design
  saved = prescription()
  draw()
  glasses = await api('glasses', {})
}
openLens().catch(error => {
  if (!db[key]) $('app').textContent = error.message
  else err(error)
})
