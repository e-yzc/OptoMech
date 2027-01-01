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
