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
  report = null

function defaultToleranceErrors(p) {
  return p.N && p['T' + p.N] ? {['T' + p.N]: .05} : {}
}

function shiftTolerances(previous, next, shift) {
  const errors = previous.N ? {} : defaultToleranceErrors(next)
  for (const [id, width] of Object.entries(tol.errors)) {
    const index = shift(+id.slice(1))
    if (index) errors[id[0] + index] = width
  }
  return {...tol, errors}
}

function resetReport() {
  report = null;
  let e = $('tolResult');
  if (e) e.innerHTML = ''
}

function updateTolerance(key, value, input = null) {
  const target = /^[A-Z]/.test(key) ? tol.errors : tol
  if (Object.is(target[key], value)) return
  rememberEdit('Edit tolerance settings', input)
  if (value === undefined) delete target[key]
  else target[key] = value
  resetReport()
  if (!input) draw()
}

function tolInput(key, label, n, min, step) {
  const max = key === 'minimum' ? 100 : step === 1 ? Number.MAX_SAFE_INTEGER : null
  return '<input aria-label="' + label + '" type="number" required min="' + min + '" step="' + step +
    (max !== null ? '" max="' + max : '') + '" value="' + (Number.isFinite(n) ? n : '') +
    '" oninput="updateTolerance(\'' + key + '\',this.valueAsNumber,this)">'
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
  updateTolerance(id, errorChoices()[id][1])
}

function tolerance() {
  if (review) return '<p>Keep or discard the trial before tolerancing.</p>'
  let choices = errorChoices()
  const unavailable = Object.keys(tol.errors).some(id => !choices[id])
  let rows = Object.entries(tol.errors).map(([id, w]) => [choices[id]?.[0] ||
    '<span class="gold">' + id + ' unavailable</span>', tolInput(id, id +
    ' tolerance', w, 1e-10, 'any'), ({
    K: '—',
    I: 'Δn',
    A: '°',
    B: '°'
  })[id[0]] || 'mm', b('×', "updateTolerance('" + id + "')", '', false, 'Remove tolerance ' + id)])
  let add = Object.entries(choices).filter(([id]) => !(id in tol.errors)).map(([id, v]) => [id, v[0]])
  const number = (k, label, min = 1e-10, step = 'any') => tolInput(k, label, tol[k], min, step)
  return '<div id="tol"><div class="strip">Manufacturing errors</div><div class="line">' + options(add, '', '',
      'Add tolerance') + b('Add', 'addError()', 'solid', !add.length) + '</div>' + table(['Parameter', '± half-width',
      'Unit', ''
    ], rows, 'metrics') +
    (unavailable ? '<div class="info gold" role="alert">Remove unavailable errors or restore the surface settings before running this study.</div>' : '') +
    '<div class="info">Decenter and tilt apply to surfaces after the stop.</div><div class="strip">Requirements per field and wavelength</div><div class="line">Max RMS (µm) ' +
    number('maximum', 'Maximum RMS') + '</div><div class="line">Min transmission (%) ' + number('minimum',
      'Minimum transmission', 0) + '</div><div class="line"><label><input type="checkbox" ' + (tol.refocus ? 'checked' :
    '') + ' onchange="updateTolerance(\'refocus\',this.checked)">Allow image refocus</label></div>' + (tol.refocus ?
      '<div class="line">± travel (mm) ' + number('travel', 'Travel') + '</div><div class="line">Step (mm) ' + number(
        'resolution', 'Resolution') + '</div><div class="line">Max evaluations ' + number('budget', 'Evaluation budget', 1,
        1) + '</div>' : '') + '<div class="strip">Study</div><div class="line">Rays / bundle ' + options([0, 2].map(i => [i,
      stages[i] + ' / ' + fmtCount(counts[i])
    ]), tol.stage, "updateTolerance('stage',+this.value)", 'Tolerance rays') + '</div><div class="line">' + options([
      'Sensitivity', 'Monte Carlo'
    ].map(m => [m, m]), tol.mode, "updateTolerance('mode',this.value)", 'Study method') + b('Run study', 'runStudy()',
      'action push', !rows.length || unavailable || counts[tol.stage] < 2) + '</div>' + (tol.mode === 'Sensitivity' ?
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
