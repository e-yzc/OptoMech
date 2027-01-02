function setVar(id, on) {
  if (review || !id) return;
  rememberEdit('Vary ' + id)
  assignVariable(id, on)
  draw()
}

function assignVariable(id, on) {
  delete manualBounds[id]
  if (on) {
    let [lo, hi] = limits[id];
    const value = parameterValue(cur.p, id)
    bounds[id] = [Math.min(lo, value), Math.max(hi, value)]
  } else delete bounds[id];
}

function chooseVariables() {
  const groups = new Map()
  for (const [id, label] of Object.entries(labels)) {
    const surface = id.startsWith('A') ? id.split('_')[1] : id.slice(1)
    if (!groups.has(surface)) groups.set(surface, [])
    const value = parameterValue(cur.p, id)
    groups.get(surface).push('<label><input type="checkbox" value="' + id + '" aria-label="Vary ' + id + '"' +
      (bounds[id] ? ' checked' : '') + '><span>' + label.slice(label.indexOf(' ') + 1) +
      '</span><small title="' + value + '">' + compactLimit(value) + '</small></label>')
  }
  pop('<div id="variablePicker"><h2>Optimization variables</h2><small>Lengths in mm. Conic constants are dimensionless.</small>' +
    Array.from(groups, ([surface, entries]) => '<fieldset><legend>S' + surface + '</legend>' + entries.join('') +
      '</fieldset>').join('') + '<div class="line">' + b('Cancel', 'closeDialog()', 'solid push') +
    b('Apply variables', 'applyVariables()', 'action') + '</div></div>')
}

function applyVariables() {
  const changed = Array.from(document.querySelectorAll('#variablePicker input')).filter(el =>
    el.checked !== !!bounds[el.value])
  closeDialog()
  if (changed.length) {
    rememberEdit('optimization variables')
    for (const el of changed) assignVariable(el.value, el.checked)
    draw()
    $('pickVariables')?.focus()
  }
}

function liveEdit(id, value, updates = {}) {
  if (review || !id) return;
  return work(async () => {
    let p = {
      ...cur.p,
      [id]: value
    };
    if (id[0] === 'R' && value === null) p['K' + id.slice(1)] = 0
    if (id[0] === 'D') p.unassigned = p.unassigned?.filter(j => j !== +id.slice(1));
    let x = await api('trace', {
      p
    });
    change(saveDesign(x), updates)
  })
}

function rms(row, digits) {
  return row?.hits < 2 ? '—' : fixed(row?.r, digits)
}

function spot(i) {
  const row = displayedTrace().rows[i], h = span() / 2;
  // A subpixel stroke can disappear in the native webview. Draw filled discs
  // in one path so large spot diagrams don't need thousands of SVG nodes.
  const r = h * .022, arc = 'a' + r + ' ' + r + ' 0 1 0 ';
  const disc = arc + (2 * r) + ' 0' + arc + (-2 * r) + ' 0z';
  const path = row.pts.map(([x, y]) => 'M' + (x - r) + ' ' + (-y) + disc).join('');
  return '<button title="' + waves[i % waves.length] + ' nm, ' + fieldLabel(Math.floor(i / waves.length)) + ', ' + (row
      .hits < 2 ? 'RMS unavailable, fewer than 2 hits' : rms(row, 3) + ' µm RMS') + '" onclick="choose(' + i +
    ')" class="spot ' + (sample === i ? 'on' : '') + '"><svg viewBox="-' + h + ' -' + h + ' ' + 2 * h + ' ' + 2 * h +
    '"><path stroke="var(--grid,#48525c)" vector-effect="non-scaling-stroke" d="M-' + h + ' 0H' + h + 'M0 -' + h + 'V' + h +
    '"/><circle r="' + h * .65 + '" fill="none" stroke="var(--grid,#38404a)" vector-effect="non-scaling-stroke"/><path d="' + path +
    '" fill="' + colors[i % waves.length] + '"/></svg>' + rms(row, 2) + '</button>'
}

function metrics() {
  let z = displayedTrace().rows[sample];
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
  stages = ['Preview', 'Quick', 'Full resolution']
let counts = [200, 2000, 20000],
  busy = false

function nRays() {
  return cur.rays ?? counts[0]
}

function stageLabel() {
  return cur.stale ? 'Recheck pupil' : cur.checked || (review && draft.baseline) ? 'Verification' : 'Preview'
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
  let note = !custom && bundles() * solveRays(ns) > 5000000 ?
    'The weighted solver supports 5,000,000 total rays per evaluation. Reduce optimization sampling before running it.' :
    ns[2] <= ns[1] ? 'Progressive needs more Full resolution rays than Quick rays.' : ''
  $('rayTotal').innerHTML = err ? '<span class="gold">' + err + '</span>' :
    'Progressive runs Quick then Full resolution. Verify uses Full resolution.' + (note ? '<br><span class="gold">' + note + '</span>' : '')
  return err ? null : ns
}

function applySampling() {
  let next = updateTotal();
  if (!next) return
  displayRays = +$('dlg').querySelector('select').value
  closeDialog()
  if (review) return draw()
  if (next[0] === counts[0] && (!cur.checked || counts[2] === next[2])) {
    if (next.some((n, i) => n !== counts[i])) rememberEdit('ray sampling')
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
    rememberEdit('ray sampling')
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
  if ($('verifyControl')) $('verifyControl').innerHTML = verificationControl()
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
  return (cur.p.adaptive ? '' :
    '<div class="line"><label><input type="checkbox" ' + (x.allowClip ? 'checked' : '') +
    ' onchange="pupilPlan.allowClip=this.checked;changePolicy()">Allow aperture clipping</label></div>' + (x.allowClip ?
      '<div class="line">Min hits (%) ' + num(x.minHits, 'pupilPlan.minHits', 'Minimum hits') +
      '</div><div class="line">Min power (%) ' + num(x.minPower, 'pupilPlan.minPower', 'Minimum power') + '</div>' + (
        custom ? '' :
        '<div class="line">Clipping penalty (mm) ' + num(x.penalty, 'pupilPlan.penalty', 'Clipping penalty') + '</div>') : ''))
}

function checkPupil() {
  work(async () => pupilDialog(await api('pupil', {
    p: draft.p,
    environment,
    optimization: solveRays(),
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
  const thermal = a.rows.some(z => z.condition)
  let rows = a.rows.map(z => [...(thermal ? [escapeHTML(z.condition) + ' ' + z.temperature + ' °C'] : []),
    z.field.join(', '), z.wave, z.surfaces.map(k => 'S' + k).join(', ') || '—', z.clip, z.miss, z
    .tir, z.zero ?? '—', '<span class="' + (fail(z) ? 'gold' : '') + '">' + fixed(100 * z.hits / a.n, 2) + '</span>',
    fixed(100 * z.trans, 2)
  ])
  pop('<h2>Optimization pupil</h2><p>Starting prescription / ' + fmtCount(a.n) + ' rays per field and wavelength</p>' +
    '<div class="wideTable">' + table([...(thermal ? ['Condition'] : []), 'X, Y (°)', 'nm', 'Surface', 'Clip', 'Miss',
      'TIR', 'Zero', 'Hit %', 'Power %'], rows, 'metrics') + '</div>' +
    '<p>Zero counts hits without power. TIR means total internal reflection.</p>' + (a.n > 250000 ?
      '<p>Per-ray surface and zero-power details omitted for this sample size. Totals use every ray.</p>' : '') + (
      reason ? '<p class="gold">' + escapeHTML(reason) + '</p>' : '') + '<p>' + tips + '</p><div class="line">' + b(
      'Apertures…', 'apertures()', 'solid') + b('Fields & λ', 'closeDialog();settings()', 'solid') + (!bad && clip && !cur
      .p.adaptive ? b('Enable clipping…',
        'closeDialog();rememberEdit(\'clipping policy\');pupilPlan.allowClip=true;changePolicy();document.querySelector(\'[aria-label=&quot;Minimum hits&quot;]\')?.focus()',
        'solid') : '') + b('Close', 'closeDialog()', 'push action') + '</div>')
}

function verifyPupil(q) {
  if (!q.pupil) return ''
  const p = q.referencePupil || q.pupil
  // Trial review already lists the conditions next to the merit changes.
  const checks = q.referencePupil && !q.conditions ? '<div class="strip">Verification conditions</div>' +
    table(['Condition', '°C', 'Lost rays', 'Pupil'], q.verificationConditions.map(c =>
      [escapeHTML(c.name), c.temperature, c.lost == null ? '—' : fmtCount(c.lost),
        c.ok ? 'Pass' : '<strong class="gold">Failed</strong>']), 'metrics envReview') +
    q.verificationConditions.filter(c => !c.ok).map(c => '<div class="info gold">' + escapeHTML(c.name) +
      ' / ' + escapeHTML(c.reason) + '</div>').join('') : ''
  return '<div class="pupilReport">' + checks + '<div class="info ' + (p.ok ? '' : 'gold') + '">' +
    (q.referencePupil ? 'Reference ' + environment.reference + ' °C / ' : '') + (p.ok ? 'Pupil limits met' :
      'Pupil verification failed') +
    (p.reason ? '<br>' + escapeHTML(p.reason) : '') +
    '<br>Minimum hit rate ' + fixed(100 * p.hit, 4) + '% &emsp; Power ' + fixed(100 * p.power, 4) + '%' +
    '<br>Independent hit rate ' + fixed(100 * p.independent_hit, 4) + '% &emsp; Power ' + fixed(100 * p.independent_power,
      4) + '%' +
    '<br>Fewest surviving rays ' + p.min_hits + (p.allow ? '' : ' &emsp; Lost rim probes ' + p.rim_lost) + '</div></div>'
}

function failedTrial() {
  return review && (!!draft.verifying || draft.run.pupil?.ok === false || draft.run.feasible === false ||
    !!draft.run.verificationConditions?.some(c => !c.ok))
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

function samplingIssue() {
  if (solveMode === 'progressive' && counts[1] >= counts[2])
    return 'Set Full resolution above Quick in Ray sampling.'
  let total = solveRays() * bundles()
  if (!custom && total > 5000000)
  return 'Weighted optimization supports up to 5,000,000 rays across all bundles. Reduce optimization sampling to ' +
    fmtCount(Math.floor(5000000 / bundles())) + ' or fewer per bundle.'
  if (!custom && total * goals.length * Math.max(1, Object.keys(bounds).length) > 32000000)
  return 'The weighted solver exceeds its Jacobian budget. Reduce optimization rays, variables or operands.'
  return ''
}

function solverChoice() {
  const objective = environment.aggregation === 'worst' && environment.cases.length > 1 ?
    'Uses finite differences of the worst score.' : custom ? 'Uses expression gradients where available.' : 'Uses weighted residuals.'
  const tips = {
    'active-set': 'Solves each damped step within the variable bounds. ' + objective,
    projected: 'Clips each proposed damped step to the variable bounds. ' + objective,
    poll: 'Tests nearby points without derivatives. Useful for worst-case scores and sharp corners.'
  }
  const conditions = environment.cases.filter(c => c.optimize)
  const mean = environment.aggregation === 'mean'
  const list = conditions.map(c => c.name + ' ' + c.temperature + ' °C' +
    (conditions.length > 1 && mean ? ' × ' + c.weight : '')).join(' / ')
  const label = conditions.length === 1 ? list : conditions.length + (mean ? ' weighted cases' : ' cases, worst')
  const pupil = cur.p.adaptive ? 'Adaptive apertures' : pupilPlan.allowClip ? 'Clipping allowed' : 'Fixed apertures'
  return '<div class="strip">Solver<select aria-label="Solver" title="' + tips[strategy] +
    '" onchange="strategy=this.value;draw()">' + Object.entries(methods).map(([id, name]) =>
      '<option title="' + tips[id] + '" value="' + id + '"' + (id === strategy ? ' selected' : '') + '>' + name + '</option>'
    ).join('') + '</select>' + b('Check rays', 'checkPupil()', 'solid push', false,
      'Check pupil coverage at optimization sampling before solving') + '</div>' +
    '<div class="line solverContext" title="Use Environment, Ray sampling or Apertures to change these settings.">' +
    '<span class="conditionCount" title="' + escapeHTML(list) + '">' + escapeHTML(label) + '</span>' +
    '<span>' + pupil + '</span></div>'
}

function merit() {
  let html = '<div class="strip">Merit function' + options([
    [0, 'Weighted operands'],
    [1, 'Custom expression']
  ], +custom, 'custom=!!+this.value;changePolicy()', 'Merit function') + '</div>';
  if (custom) return html +
    '<div class="info"><textarea rows="2" aria-label="Custom expression" oninput="formula=this.value">' +
    escapeHTML(formula) + '</textarea>' + b('Expression reference', 'expressionHelp()', 'solid') + '</div>'
  return html + goals.map((g, i) => {
    let key = 'goals[' + i + ']',
      poly = g.measure === 'polychromatic_rms_mm';
    return '<div class="operand"><div class="line">' + options(Object.entries(measures), g.measure, key +
        ".measure=this.value;if(this.value==='polychromatic_rms_mm')delete " + key + ".wavelength_nm;draw()",
        'Measure ' + (i + 1)) +
      options([...(g.field_index === -1 ? [
          [-1, 'Select field…']
        ] : []), ['', 'All fields'], ...fieldOptions()], g.field_index ?? 'all', "if(this.value==='')delete " + key +
        ".field_index;else " + key + ".field_index=+this.value;draw()", 'Field ' + (i + 1)) + (poly ? 'All colours' :
        options([...(g.wavelength_nm === -1 ? [
            [-1, 'Select λ…']
          ] : []), ['', 'All λ'], ...waves.map(w => [w, w + ' nm'])], g.wavelength_nm ?? '',
          "if(this.value==='')delete " + key + ".wavelength_nm;else " + key + ".wavelength_nm=+this.value;draw()",
          'Wavelength ' + (i + 1))) +
        '<button aria-label="Remove operand ' + (i + 1) + '" title="Remove operand" onclick="rememberEdit(\'remove operand\');goals.splice(' +
        i + ',1);draw()"' + (goals.length === 1 ? ' disabled' : '') + '>×</button>' +
      '</div><div class="line">Target (mm) ' + num(g.target, key + '.target',
        'Target ' + (i + 1)) + ' Weight ' + num(g.weight, key + '.weight', 'Weight ' + (i + 1)) + '</div></div>'
  }).join('') + b('+ Add operand', "rememberEdit('add operand');goals.push({measure:'effective_focal_length_mm',target:50,weight:1});draw()", 'solid',
    goals.length >= 12)
}

function expressionHelp() {
  pop('<h2>Expression reference</h2>' + customNote() + '<p>S1 through S' + bundles() +
    ' are spot radii (µm) in ray report order, wavelength varying fastest. A through Z alias the first 26 spots.</p>' +
    '<p>Use worst, mean, power (minimum transmitted fraction), coverage (minimum hit fraction), track, Rn, Tn (mm), ' +
    'Kn (conic) for surface n. A4_1 is A4 on S1.</p><p>Operators &nbsp; + − * / &nbsp; min(), max(), abs()</p>' +
    b('Close', 'closeDialog()', 'solid'))
}

function num(v, d, label) {
  return '<input type="number" aria-label="' + label + '" step="any" value="' + v + '" oninput="' + d +
    '=this.valueAsNumber' + (d.startsWith('pupilPlan.') ? ';invalidateLimits()' : '') + '">'
}

const solveModes = {quick:'Quick', progressive:'Progressive', full:'Full resolution'}

function solveRays(ns = counts) {
  return ns[solveMode === 'quick' ? 1 : 2]
}

function solveSampling() {
  return (solveMode === 'progressive' ? fmtCount(counts[1]) + ' → ' : '') + fmtCount(solveRays())
}

function chooseSolveMode(mode) {
  if (review || mode === solveMode) return
  rememberEdit('optimization mode')
  solveMode = mode
  draw()
  $('mode-' + mode)?.focus({preventScroll:true})
}

function solverActions() {
  const quick = fmtCount(counts[1]), full = fmtCount(counts[2])
  const tips = {
    quick:'Optimize at ' + quick + ' rays per bundle.',
    progressive:'Optimize at ' + quick + ' rays per bundle, then refine at ' + full + ' using the same bounds.',
    full:'Use ' + full + ' rays per bundle from the first iteration.'
  }
  return '<div class="line review solveActions"><div role="group" aria-label="Optimization mode">' +
    Object.entries(solveModes).map(([mode, label]) =>
      '<button id="mode-' + mode + '" aria-pressed="' + (mode === solveMode) + '" title="' + tips[mode] +
      '" onclick="chooseSolveMode(this.id.slice(5))">' + label + '</button>').join('') +
    '</div><button id="referenceIssue" class="gold solid" hidden aria-live="polite"></button>' +
    b(solveSampling() + ' rays', 'sampling()', 'solid', false, 'Edit optimizer rays per field and wavelength') +
    '<button id="runSolver" class="action push" onclick="solve()">Run optimization</button></div>'
}

// Save the state before inline handlers apply their edits.
document.addEventListener('input', ({target}) => {
  if (review || !target.closest('aside[data-side="Optimize"] .ana') || target.closest('.variables')) return
  rememberEdit(target.getAttribute('aria-label') || 'clipping policy',
    target.matches('input[type=number],textarea') ? target : null)
}, true)

document.addEventListener('input', ({target}) => {
  if (target.closest('aside[data-side="Optimize"] .ana')) updateReferenceWarning()
})

function expressionIssue() {
  if (!formula.trim()) return 'Enter an expression such as worst.'
  if (formula.length > 240) return 'Shorten the expression to 240 characters.'
  const tokens = formula.match(/[a-zA-Z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?|[^\s]/g)
  const stack = []
  let expectValue = true
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    if (t === ')' || t === ',') {
      if (!stack.length || t === ',' && !stack.at(-1).name) return 'Unexpected ' + t + ' in expression.'
      if (expectValue) return 'Enter a value before ' + t
      if (t === ',') {
        stack.at(-1).count++
        expectValue = true
      } else {
        const {name,count} = stack.pop()
        if (name === 'abs' && count !== 1) return 'abs() takes one value.'
        if ((name === 'min' || name === 'max') && count < 2) return name + '() needs at least two values.'
      }
    } else if (!expectValue) {
      if (!['+', '-', '*', '/'].includes(t)) return 'Enter an operator before ' + t
      expectValue = true
    } else if (t === '(' || ['min','max','abs'].includes(t)) {
      if (t !== '(' && tokens[++i] !== '(') return 'Use parentheses after ' + t
      stack.push({name:t === '(' ? '' : t, count:1})
    } else if (t !== '-') {
      if (!Number.isFinite(Number(t)) && !Object.hasOwn(labels,t) &&
          !['worst','mean','power','coverage','track'].includes(t) &&
          !(/^S[1-9]\d*$/.test(t) && +t.slice(1) <= bundles()) &&
          !(/^[A-Z]$/.test(t) && t.charCodeAt(0) - 65 < bundles()))
        return 'Unknown operand “' + t.slice(0, 25) + '”. Try S1 or worst.'
      expectValue = false
    }
  }
  if (expectValue) return 'Enter a value after ' + tokens.at(-1)
  return stack.length ? 'Close the open parenthesis.' : ''
}

function solverProblem() {
  for (const [id, [lo,hi]] of Object.entries(bounds)) {
    const val = parameterValue(cur.p,id)
    const problem = (upper, message) => [id + (upper ? ' upper' : ' lower'), labels[id].split(' (')[0] + ' ' + message]
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return problem(Number.isFinite(lo),'needs two finite limits.')
    if (lo >= hi) return problem(hi < val && lo <= val, 'needs a lower limit below the upper limit.')
    if (lo > val || hi < val) return problem(hi < val,'limits must include ' + val + '.')
    if (id[0] === 'R' && lo <= 0 && hi >= 0) return problem(val < 0,'limits cannot include zero.')
    if (id[0] === 'T' && lo < 0) return problem(false,'cannot be negative.')
  }
  if (custom) {
    const message = referenceIssue() || expressionIssue()
    if (message) return ['Custom expression', message]
  } else {
    for (const [i,g] of goals.entries()) {
      if (g.field_index === -1 || g.wavelength_nm === -1)
        return [(g.field_index === -1 ? 'Field ' : 'Wavelength ') + (i+1),referenceIssue()]
      if (!Number.isFinite(g.target)) return ['Target ' + (i+1),'Enter target ' + (i+1) + '.']
      if (g.target < 0 && ['rms_radius_mm','polychromatic_rms_mm','opd_rms_mm'].includes(g.measure))
        return ['Target ' + (i+1),'RMS target ' + (i+1) + ' cannot be negative.']
      if (!(g.weight > 0)) return ['Weight ' + (i+1),'Weight ' + (i+1) + ' must be positive.']
    }
  }
  if (!Object.keys(bounds).length) return ['+ Variables','Choose a variable.']
  const x = pupilPlan
  if (x.allowClip) {
    if (!(x.minHits > 0 && x.minHits < 100))
      return ['Minimum hits', 'Minimum hits must be above 0 and below 100%.']
    if (!(x.minPower > 0 && x.minPower <= 100))
      return ['Minimum power', 'Minimum power must be above 0 and at most 100%.']
    if (!custom && !(x.penalty > 0)) return ['Clipping penalty', 'Enter a positive clipping penalty.']
  }
  return ['', samplingIssue()]
}

function solveControl(label) {
  return document.querySelector('aside[data-side="Optimize"] .ana [aria-label="' + label + '"]')
}

function focusSolveIssue(label) {
  if (!label) return sampling()
  if (label === '+ Variables') return chooseVariables()
  const input = solveControl(label)
  input?.focus()
  input?.scrollIntoView({block:'nearest'})
}

function updateReferenceWarning(problem) {
  const warning = $('referenceIssue')
  if (!warning) return
  const [label,message] = problem || solverProblem()
  warning.onclick = () => focusSolveIssue(label)
  warning.textContent = message
  warning.hidden = !message
  warning.title = label ? 'Go to ' + label : 'Adjust ray sampling'
  $('runSolver').disabled = !!message
  $('runSolver').title = message
  document.querySelector('aside .ana [aria-invalid]')?.removeAttribute('aria-invalid')
  if (message) solveControl(label)?.setAttribute('aria-invalid','true')
}

function editBound(input, id, j) {
  rememberEdit(input.getAttribute('aria-label') + ' limit', input)
  bounds[id][j] = input.valueAsNumber
  manualBounds[id] ??= [false, false]
  manualBounds[id][j] = true
  const reset = input.nextElementSibling
  reset.disabled = false
  reset.textContent = 'Manual ↺'
  input.title = input.value
}

function resetBound(id, j) {
  rememberEdit('reset ' + id + (j ? ' upper' : ' lower') + ' limit')
  bounds[id][j] = limits[id][j]
  manualBounds[id][j] = false
  draw()
  solveControl(id + (j ? ' upper' : ' lower'))?.focus()
}

// The compact presentation never feeds back into the solver.
function compactLimit(value) {
  if (!Number.isFinite(value)) return ''
  // Reserve the sign on both sides so symmetric limits round identically.
  const magnitude = Math.abs(value)
  const sign = value < 0 ? '-' : ''
  if (String(magnitude).length <= 6) return value
  for (let digits = 6; digits > 0; digits--) {
    const rounded = +magnitude.toPrecision(digits)
    if (!Number.isFinite(rounded)) continue
    for (const short of [String(rounded), rounded.toExponential().replace('e+', 'e')]) {
      if (short.length <= 6) return sign + short
    }
  }
  return value.toExponential(0)
}

function boundInput(id, j) {
  if (!bounds[id]) return '—'
  const manual = manualBounds[id]?.[j]
  const label = id + (j ? ' upper' : ' lower')
  const key = "'" + id + "'"
  const args = key + ',' + j
  return '<div class="bound"><input type="number" step="any" title="' + bounds[id][j] + '" aria-label="' + label +
    '" value="' + compactLimit(bounds[id][j]) + '" onfocus="this.value=bounds[' + key + '][' + j +
    '];this.select()" onblur="this.value=compactLimit(bounds[' + key + '][' + j +
    '])" oninput="editBound(this,' + args + ')">' +
    b(manual ? 'Manual ↺' : 'Auto','resetBound(' + args + ')','limitMode',!manual,
      'Reset ' + label + ' limit to automatic. Automatic limits update when you keep a trial.') + '</div>'
}

function solver() {
  if (review) return summary() + b('Review changes', 'compare()', 'action')
  const selected = Object.keys(labels).filter(id => bounds[id])
  return '<div class="optimizer">' + merit() + '<div class="strip">Variables (' + selected.length + ')' +
    '<small title="Lengths in mm. Conic constants are dimensionless.">mm</small><button class="push solid" id="pickVariables" title="Select variables by surface or press V on a prescription cell" aria-label="+ Variables" onclick="chooseVariables()">+ Variables</button></div>' +
    (selected.length ? table(['', 'Parameter', 'Lower', 'Current', 'Upper'], selected.map(id => [
      '<button aria-label="Remove ' + id + '" title="Remove ' + id + '" onclick="setVar(\'' + id + '\',false)">×</button>',
      labels[id], boundInput(id, 0),
      '<span title="' + parameterValue(cur.p, id) + '">' + compactLimit(parameterValue(cur.p, id)) + '</span>',
      boundInput(id, 1)
    ]), 'solve variables') : '') +
    solverChoice() + pupilControls() + '</div>'
}
async function solve() {
  if (review) return
  const [label, message] = solverProblem()
  if (message) return focusSolveIssue(label)
  let expressionError
  await work(async () => {
    const request = structuredClone({
      p: draft.p,
      bounds,
      environment,
      custom,
      formula,
      goals,
      strategy,
      ...pupilPlan,
      penalty: custom ? .02 : pupilPlan.penalty,
      optimization: solveMode === 'progressive' ? counts[1] : solveRays(),
      verification: counts[2]
    })
    const res = await api('candidate', request).catch(error => {
      if (!custom || error.pupil || !/syntax|indent|formula|non-finite merit|division by zero/i.test(error.message))
        throw error
      expressionError = /syntax|indent/i.test(error.message) ?
        'Check the expression syntax, including spacing and line breaks.' : error.message
    });
    if (expressionError) return
    draft.solution = saveDesign(res.design);
    draft.run = res.run;
    trial = review = true;
    draft.solveRequest = request
    if (solveMode === 'progressive') refineTrial(request, res)
    draw()
    compare()
  }, 'Optimizing')
  if (expressionError) {
    updateReferenceWarning(['Custom expression', expressionError])
    focusSolveIssue('Custom expression')
  }
}

// Keep the quick result available while the full solve runs. A response can
// arrive after Keep or Discard, even when the transport supports cancellation.
async function refineTrial(request, quick) {
  const task = draft.refining = new AbortController()
  const current = () => review && draft.refining === task
  try {
    const refined = await api('candidate', {...request, p:quick.design.p, optimization:request.verification}, task.signal)
    if (!current()) return
    const old = draft.solution
    draft.solution = saveDesign(refined.design)
    delete db[old]
    draft.run = {...refined.run, coarse:quick.run}
  } catch (error) {
    if (!current()) return
    draft.refineError = error.message || 'No response.'
  }
  delete draft.refining
  draw()
  if ($('dlg').open && $('trialReview')) compare()
}

function keepHint() {
  if (failedTrial()) return 'Keep is unavailable until the requested checks pass.'
  if (draft.refining) return 'Keep the Quick result and stop waiting for refinement.'
  return draft.baseline ? 'Keep the verified trial.' : 'Keep the trial without independent verification.'
}

function trialVerificationControl() {
  if (draft.refining) return '<span role="status">Refining at ' + fmtCount(counts[2]) + ' rays…</span>'
  if (draft.verifying) return verificationProgress()
  if (draft.baseline) return b(draft.run.pupil.ok ? 'Passed' : 'Failed', 'compare()', 'solid')
  return b('Verify', 'checkTrial()', 'solid', false, 'Independently check the trial at ' +
    fmtCount(counts[2]) + ' rays per bundle')
}

function checkTrial() {
  if (!review || draft.verifying || draft.refining || draft.baseline) return
  verifyTrial({...draft.solveRequest, optimization:draft.run.rays, candidate:db[draft.solution].p, run:draft.run})
  if ($('dlg').open && $('trialReview')) compare()
}

async function verifyTrial(request) {
  const task = draft.verifying = {request, controller:new AbortController()}
  const current = () => review && draft.verifying === task
  draw()
  try {
    const res = await api('verify_solution', request, task.controller.signal)
    if (!current()) return
    if (!res.design?.rows || !res.baseline?.rows || typeof res.run?.pupil?.ok !== 'boolean')
      throw Error('Incomplete verification report.')
    res.design.checked = true
    db[draft.solution] = res.design
    draft.baseline = res.baseline
    draft.run = res.run
    delete draft.verifying
  } catch (error) {
    if (!current()) return
    task.error = error.message || 'No response.'
  }
  draw()
  if ($('dlg').open && $('trialReview')) compare()
}

function retryVerification() {
  if (!review || !draft.verifying?.error) return
  verifyTrial(draft.verifying.request)
  if ($('dlg').open && $('trialReview')) compare()
}

function verificationProgress() {
  if (draft.verifying.error) return '<div role="alert" class="info gold">Verification failed. ' +
    escapeHTML(draft.verifying.error) + '</div>' + b('Retry verification', 'retryVerification()', 'solid')
  return '<div class="info gold" role="status">Verifying draft and trial at ' +
    fmtCount(draft.verifying.request.verification) + ' rays per bundle…</div>'
}

function regressionSummary(z) {
  let worse = 0, improved = 0, largest = 0, at = 0
  draft.baseline.rows.forEach((row, i) => {
    const trialRow = z.rows[i]
    if (row.r == null || trialRow.r == null || row.hits < 2 || trialRow.hits < 2) return
    const delta = trialRow.r - row.r
    if (delta < 0) improved++
    if (delta > 0) worse++
    if (delta > largest) {
      largest = delta
      at = i
    }
  })
  return '<div class="info">RMS spot radius &emsp; ' + improved + ' improved &emsp; ' + worse + ' worse' +
    (worse ? '<br><strong class="gold">Largest increase +' + Number(largest.toPrecision(4)) + ' µm at ' +
      fieldLabel(Math.floor(at / waves.length)) + ', ' + waves[at % waves.length] + ' nm</strong>' : '') + '</div>'
}

function summary() {
  let z = db[draft.solution],
    q = draft.run;
  const coarse = q.coarse
  const total = key => (q[key] || 0) + (coarse?.[key] || 0)
  const elapsed = total('elapsed_ms')
  const duration = elapsed < 1000 ? Math.round(elapsed) + ' ms' : (elapsed / 1000).toFixed(2) + ' s'
  const evaluations = q.condition_evaluations == null ? total('evaluations') + ' evaluations' :
    '<span title="' + total('condition_evaluations') + ' individual condition evaluations, including ' +
    total('numerical_probes') + ' numerical derivative probes">' + total('evaluations') + ' joint evaluations</span>'
  const mode = draft.refining || draft.refineError ? 'Quick' : solveModes[solveMode]
  return '<div class="strip">' + mode + ' &emsp; ' + methods[q.strategy] + '<small class="push" title="Solver time excluding preview and verification">' +
    total('iterations') + ' iterations &emsp; ' + duration + '</small></div><div class="line">' + (q.custom ? 'Custom expression' : 'Weighted operands') +
    ' &emsp; ' + evaluations + ' &emsp; ' + fmtCount(q.rays) + ' rays / bundle</div>' + table(['Parameter',
      'Start', 'Trial'
    ], Object.keys(bounds).map(id => [labels[id], parameterText(id, parameterValue(draft.p, id)),
      trialValue(id, parameterValue(z.p, id))]), 'solve') +
    '<div class="info">' + (coarse ? 'Quick merit (' + fmtCount(coarse.rays) + ' rays) &nbsp; ' +
      coarse.initial_merit.toPrecision(5) + ' → ' + coarse.merit.toPrecision(5) + '<br>Refinement' : 'Solver merit') +
    ' &nbsp; ' + q.initial_merit.toPrecision(5) + ' → ' + q.merit.toPrecision(5) + '<br>' + (q
      .converged ? 'Converged' : 'Convergence unconfirmed') + ' (' + escapeHTML(q.stop) + ')' + (!draft.baseline || q.feasible === undefined ? '' : q.feasible ?
      (q.conditions ? ' &emsp; Trace checks passed' : ' &emsp; Feasible') : ' &emsp; Infeasible') + '</div>' +
    conditionReview(q) +
    (draft.refineError ? '<div role="alert" class="info gold">Refinement failed. Showing Quick result. ' +
      escapeHTML(draft.refineError) + '</div>' : '') +
    (!draft.baseline ? '<div class="line">' + trialVerificationControl() +
      (!draft.refining && !draft.verifying ? '<small>Trial unverified</small>' : '') + '</div>' : '<div class="strip">Reference verification <small class="push">' +
    fmtCount(q.verification) + ' rays / bundle</small></div><div class="info ' + (q.lost || q.baseline_lost ? 'gold' : '') +
    '">Lost rays out of ' + fmtCount(q.verification * bundles()) + ' &emsp; Draft ' + fmtCount(q.baseline_lost) +
    ' &emsp; Trial ' + fmtCount(q.lost) + '</div>' + regressionSummary(z) + verifyPupil(q)) + (q.custom ? customNote() : '') + diameterReview(z)
}

function compare() {
  let z = db[draft.solution];
  pop('<h2 id="trialReview">Review changes</h2>' + summary() + (!draft.baseline ? '' : '<div class="strip">Reference spots / ' + environment.reference +
    ' °C</div><div class="wideTable">' + table([...(draft.run.custom ? ['Spot'] : []),
      'Field', 'λ (nm)', 'Draft (µm)', 'Trial (µm)', 'Δ RMS (µm)'
    ], draft.baseline.rows.map((x, i) => [...(draft.run.custom ? [spotReference(i)] : []), fieldLabel(Math.floor(i /
        waves.length)), waves[i % waves.length], fixed(x.r, 2), fixed(z.rows[i].r, 2), x.r == null || z.rows[i].r ==
      null ? '—' : z.rows[i].r > x.r ? '<strong class="gold">+' + Number((z.rows[i].r - x.r).toPrecision(4)) + '</strong>' : fixed(z.rows[i].r - x.r, 2)
    ]), 'metrics') + '</div>') + '<div class="line review">' + b('Inspect plots', "closeDialog();show('Analysis')", 'solid') +
    b('Discard', 'closeDialog();discard()', 'push') + b('Keep changes', 'closeDialog();keep()', 'action', failedTrial(),
      keepHint()) + '</div>')
}
