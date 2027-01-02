// Always edit the assembly at reference temperature. Cases are derived views.
async function applyEnvironment(next) {
  if (busy || review) return
  const form = $('envProblem').closest('form')
  const submit = form.querySelector('[type=submit]')
  submit.disabled = true
  try {
    const result = await api('trace', {p:cur.p, environment:next})
    if (!form.isConnected || !$('dlg').open) return
    closeDialog()
    change(saveDesign(result), {environment:next}, 'operating conditions')
  } catch (error) {
    form.querySelector('#envProblem').textContent = error.message
  } finally {
    submit.disabled = false
  }
}

let thermalResult
function thermalKey() {
  return JSON.stringify([cur.p, environment, counts[2]])
}

function runThermal() {
  work(async () => {
    const id = thermalKey()
    const result = await api('thermal', {p:{...cur.p, rays:counts[2]}, environment})
    thermalResult = {id, ...result}
    draw()
  }, 'Tracing verification conditions')
}

function thermalPanel() {
  const selected = environment.cases.filter(c => c.verify)
  let html = '<div class="strip" title="Compare verification conditions with the detector fixed. Each bundle uses ' +
    fmtCount(counts[2]) + ' rays.">Reference ' + environment.reference + ' °C' +
    b('Trace conditions', 'runThermal()', 'push action', false, 'Trace ' + selected.length +
      ' conditions at verification sampling') + '</div>'
  if (thermalResult?.id !== thermalKey()) return html +
    '<div class="info">' + selected.map(c => escapeHTML(c.name) + ' &nbsp; ' + c.temperature + ' °C').join('<br>') + '</div>'
  const cases = thermalResult.conditions
  const j = sample % waves.length
  const label = c => escapeHTML(c.name) + ' (' + c.temperature + ' °C)'
  const valid = cases.filter(c => c.rows)
  html += cases.filter(c => c.error).map(c => '<p class="info gold">' + label(c) + ' / ' + escapeHTML(c.error) + '</p>').join('')
  if (!valid.length) return html
  html += (valid.length === cases.length ? thermalChart(valid, j) : '') + '<div class="strip">Geometric RMS (µm)</div>' +
    table(['Condition', 'Active', 'Worst', 'Lost rays'], valid.map(c => {
      const missing = c.rows.reduce((sum, z) => sum + counts[2] - z.hits, 0)
      return [label(c), rms(c.rows[sample], 3), c.rows.some(z => z.r == null) ? '—' : fixed(Math.max(...c.rows.map(z => z.r)), 3),
        missing ? '<b class="gold">' + fmtCount(missing) + '</b>' : '0']
    }), 'metrics') +
    '<div class="info">Active field ' + fieldLabel(Math.floor(sample / waves.length)) + ' / ' + waves[j] +
    ' nm. Worst and lost rays cover all bundles.</div>' +
    '<div class="strip" title="Positive Δz places paraxial focus beyond the detector.">Paraxial focus at ' + waves[j] + ' nm</div>' +
    table(['Condition', 'EFL (mm)', 'BFL (mm)', 'Δz (µm)'], valid.map(c => {
      const {efl,bfl} = c.first[j]
      return [label(c), fixed(efl,3), fixed(bfl,3), bfl == null ? '—' : fixed((bfl - c.gap) * 1000, 2)]
    }), 'metrics')
  return html
}

// The editor and its history always use cur. Only plots and reports use this derived trace.
let conditionView, selectedCondition = ''
function displayedTrace() {
  return conditionView?.source === cur && conditionView.trace || cur
}

function conditionNumber() {
  return displayedTrace() === cur ? -1 : conditionView.index
}

// Match by name across reorder, sampling, undo and Draft/Trial switches.
// Discard late responses if the document or the chosen case changed.
function refreshCondition() {
  const index = selectedCondition ? environment.cases.findIndex(c => c.name === selectedCondition) : -1
  if (index < 0 || environment.cases[index].temperature === environment.reference || !cur.p.N || cur.issue) {
    selectedCondition = ''
    conditionView = null
    return
  }
  if (conditionView?.source === cur && conditionView.index === index) return
  const view = conditionView = {source:cur, index}
  api('condition', {p:{...cur.p, rays:nRays()}, environment, index})
    .then(trace => { view.trace = trace })
    .catch(error => { view.error = error.message })
    .finally(() => { if (conditionView === view) draw() })
}

function conditionTools() {
  if (!cur.p.N || cur.issue) return ''
  const active = conditionNumber()
  const choices = [[-1, 'Reference ' + environment.reference + ' °C']]
  environment.cases.forEach((c,i) => {
    if (c.temperature !== environment.reference) choices.push([i, escapeHTML(c.name) + ' ' + c.temperature + ' °C'])
  })
  if (choices.length === 1) return ''
  return '<div class="line conditions"><span title="Temperature used for the optical section and analysis">Condition</span>' +
    options(choices, active, 'selectCondition(+this.value)', 'Operating condition') +
    (active < 0 ? '' : '<small>Edits at ' + environment.reference + ' °C</small>') + '</div>' +
    (conditionView && !conditionView.trace ? '<div role="status" class="info gold">' + escapeHTML(selectedCondition) +
      (conditionView.error ? ' unavailable. Showing reference. ' + escapeHTML(conditionView.error) : ' loading…') + '</div>' : '')
}

function selectCondition(index) {
  selectedCondition = environment.cases[index]?.name || ''
  conditionView = null
  draw()
}

let thermalMetric = 'motion'
function thermalChart(cases, j) {
  const data = [...cases].sort((a,b) => a.temperature - b.temperature)
  const xs = data.map(c => c.temperature)
  if (xs[0] === xs.at(-1)) return ''
  const ref = cur.first[j].bfl, gap = cur.p['T' + cur.p.N]
  const header = '<div class="line">Plot ' + options([
    ['motion','Focus drift (µm)'], ['rms','RMS radius (µm)'], ['trans','Transmission (%)']
  ], thermalMetric, 'thermalMetric=this.value;draw()', 'Thermal metric') + '</div>'
  let series
  if (thermalMetric === 'motion') {
    if (ref == null || data.some(c => c.first[j].bfl == null)) return header + '<div class="info">Afocal. No finite back focus.</div>'
    const bfl = data.map(c => 1000 * (c.first[j].bfl - ref))
    const sensor = data.map(c => 1000 * (c.gap - gap))
    series = [['BFL', bfl], ['Detector gap', sensor], ['Residual', bfl.map((v,i) => v - sensor[i])]]
  } else if (thermalMetric === 'rms') {
    series = [['Active', data.map(c => c.rows[sample].r)], ['Worst', data.map(c =>
      c.rows.some(z => z.r == null) ? null : Math.max(...c.rows.map(z => z.r)))]]
  } else {
    series = [['Active', data.map(c => c.rows[sample].trans == null ? null : 100 * c.rows[sample].trans)],
      ['Minimum', data.map(c => c.rows.some(z => z.trans == null) ? null : 100 * Math.min(...c.rows.map(z => z.trans)))]]
  }
  if (series.some(([,ys]) => ys.some(v => v == null))) return header + '<div class="info gold">Incomplete ray data. Check lost rays.</div>'
  return header + conditionPlot(xs, series, 'Temperature (°C)') + (thermalMetric === 'motion' ?
    '<div class="info">Changes from ' + environment.reference + ' °C at ' + waves[j] +
    ' nm. Residual is the change in BFL minus the change in detector gap.</div>' : '')
}

function conditionPlot(xs, series, axis) {
  const values = series.flatMap(([,ys]) => ys)
  const lo = Math.min(...values), hi = Math.max(...values)
  const pad = Math.max((hi-lo) * .08, Math.abs(hi) * 1e-5, 1e-8)
  const x = t => 65 + 256 * (t - xs[0]) / (xs.at(-1) - xs[0])
  const y = v => 155 - 137 * (v - lo + pad) / (hi - lo + 2 * pad)
  const num = n => +n.toPrecision(4)
  let svg = '<svg viewBox="0 0 340 198" width="100%" role="img" aria-label="' + axis +
    '" style="background:var(--paper,#14171b);font:10px var(--num)" fill="var(--quiet,#bbcbd5)">'
  for (let i = 0; i <= 4; i++) {
    const v = lo - pad + (hi - lo + 2 * pad) * i / 4
    const t = xs[0] + (xs.at(-1) - xs[0]) * i / 4
    svg += '<path stroke="var(--grid,#333b44)" d="M65 ' + y(v) + 'H321 M' + x(t) + ' 18V155"/>' +
      '<text x="60" y="' + (y(v)+3) + '" text-anchor="end">' + num(v) + '</text>' +
      '<text x="' + x(t) + '" y="172" text-anchor="middle">' + num(t) + '</text>'
  }
  let legend = ''
  series.forEach(([name, ys], i) => {
    const color = ['var(--field1,#8ad6ff)','var(--field0,#ffbd69)','var(--field2,#70ddac)'][i] || fieldColor(i)
    legend += '<span style="color:' + color + '">' + escapeHTML(name) + '</span> '
    svg += '<polyline fill="none" stroke="' + color + '" stroke-width="1.6" points="' +
      ys.map((v,k) => x(xs[k]) + ',' + y(v)).join(' ') + '"/>'
    ys.forEach((v,k) => {
      svg += '<circle cx="' + x(xs[k]) + '" cy="' + y(v) + '" r="3" fill="' + color + '"><title>' +
        escapeHTML(name) + ' / ' + xs[k] + ' °C / ' + num(v) + '</title></circle>'
    })
  })
  return '<div class="line">' + legend + '</div>' + svg + '<text text-anchor="middle" x="193" y="191">' + axis + '</text></svg>'
}
