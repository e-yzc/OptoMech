// Temperatures are entered in °C. Coefficients are uniform for each class of part.
function operatingCase(name, temperature, optimize = true) {
  return {name, temperature, weight: 1, optimize, verify: true}
}

function defaultEnvironment() {
  return {reference: 20, cases: [operatingCase('Nominal', 20)], aggregation: 'mean',
    glassCTE: 7.1, dnDT: 0, spacerCTE: 23, detectorCTE: 23}
}

let environment = defaultEnvironment()

function editEnvironment() {
  if (review) return
  const numbers = {reference: 'Assembly reference (°C)', glassCTE: 'Glass CTE (ppm/K)',
    spacerCTE: 'Spacer CTE (ppm/K)', detectorCTE: 'Detector support CTE (ppm/K)', dnDT: 'Glass dn/dT (10⁻⁶/K)'}
  const field = key => '<label>' + numbers[key] + '<input required type="number" step="any" name="' + key +
    '" value="' + environment[key] + '"></label>'
  pop('<form id="envForm"><h2>Environment</h2><div class="envFields">' + field('reference') +
    '<label>Aggregation ' + options([['mean', 'Weighted mean'], ['worst', 'Worst case']], environment.aggregation,
      '', 'Aggregation') + '</label></div><div class="strip">Operating conditions' +
    '<button type="button" class="solid push" id="envPreset">Cold / Nominal / Hot</button>' +
    '<button type="button" class="solid" id="envAdd">+ Condition</button></div>' +
    '<div class="envScroll">' + table(['Condition', '°C', 'Optimize', 'Weight', 'Verify', ''], [], 'envCases') +
    '</div><p id="envNote"></p><div class="strip">Linear thermal model <small class="push">Fixed detector</small></div>' +
    '<div class="envFields">' + ['glassCTE', 'spacerCTE', 'detectorCTE', 'dnDT'].map(field).join('') +
    '</div><p>Illustrative coefficients apply to all glasses and spacers. Check material data before use. ' +
    'The detector support scales the final air gap. The system does not refocus.</p>' +
    '<p id="envProblem" role="alert" class="gold"></p><div class="line">' +
    '<button type="button" class="push solid" onclick="closeDialog()">Cancel</button>' +
    '<button type="submit" class="action">Apply</button></div></form>')
  const form = $('envForm'), body = form.querySelector('tbody'), aggregation = form.querySelector('select')
  const rows = () => Array.from(body.rows)
  function refreshCases() {
    const worst = aggregation.value === 'worst'
    $('envNote').textContent = (worst ? 'Worst case ignores weight magnitudes.' : 'Weights apply to the complete merit at each temperature.') +
      ' Check Verify to test a condition at verification sampling.'
    $('envProblem').textContent = ''
    $('envAdd').disabled = body.rows.length >= 128
    rows().forEach((row, i) => {
      for (const el of row.querySelectorAll('input, button')) el.setAttribute('aria-label', el.dataset.label + ' row ' + (i + 1))
      row.querySelector('button').disabled = body.rows.length === 1
      row.querySelector('[name=weight]').disabled = worst || !row.querySelector('[name=optimize]').checked
    })
  }
  function append(c) {
    const row = body.insertRow()
    for (const [key, label] of Object.entries({name:'Condition name', temperature:'Temperature °C',
      optimize:'Optimize', weight:'Weight', verify:'Verify'})) {
      const input = document.createElement('input')
      input.type = typeof c[key] === 'boolean' ? 'checkbox' : key === 'name' ? 'text' : 'number'
      input.name = key
      input.dataset.label = label
      if (input.type === 'checkbox') input.checked = c[key]
      else {
        input.required = true
        input.step = 'any'
        input.value = c[key]
      }
      row.insertCell().append(input)
    }
    const remove = document.createElement('button')
    remove.type = 'button'
    remove.dataset.label = 'Remove condition'
    remove.textContent = '×'
    remove.onclick = () => {
      const next = row.nextElementSibling || row.previousElementSibling
      row.remove()
      refreshCases()
      next.querySelector('input').focus()
    }
    row.insertCell().append(remove)
    return row
  }
  const reference = form.elements.reference
  environment.cases.forEach(append)
  refreshCases()
  form.onchange = refreshCases
  $('envAdd').onclick = () => {
    const row = append(operatingCase('', reference.value))
    refreshCases()
    row.querySelector('input').focus()
  }
  $('envPreset').onclick = () => {
    body.replaceChildren()
    append(operatingCase('Cold', -40))
    append(operatingCase('Nominal', reference.value, false))
    append(operatingCase('Hot', 85))
    refreshCases()
    body.querySelector('[name=temperature]').focus()
  }
  function fail(input, message) {
    $('envProblem').textContent = message
    input.focus()
  }
  form.onsubmit = async event => {
    event.preventDefault()
    const next = {...environment, aggregation: aggregation.value, cases: []}
    for (const key of Object.keys(numbers)) next[key] = form.elements[key].valueAsNumber
    if (next.reference <= -273.15) return fail(reference, 'Reference temperature must exceed absolute zero.')
    const names = new Set()
    for (const row of rows()) {
      const [name, temp, optimize, weight, verify] = row.querySelectorAll('input')
      const label = name.value.trim(), t = temp.valueAsNumber
      if (!label || names.has(label.toLowerCase())) return fail(name, 'Enter a unique name for each condition.')
      names.add(label.toLowerCase())
      if (t <= -273.15) return fail(temp, 'Temperature must exceed absolute zero.')
      for (const key of ['glassCTE', 'spacerCTE', 'detectorCTE']) {
        if (1 + next[key] * (t - next.reference) * 1e-6 <= 0)
          return fail(form.elements[key], label + ' would give a nonpositive expansion scale.')
      }
      const w = weight.disabled && !(weight.valueAsNumber > 0) ? 1 : weight.valueAsNumber
      if (!(w > 0)) return fail(weight, 'Enter a positive weight or uncheck Optimize.')
      next.cases.push({name:label, temperature:t, optimize:optimize.checked, weight:w, verify:verify.checked})
    }
    for (const key of ['optimize', 'verify']) {
      if (!next.cases.some(c => c[key])) return fail(body.querySelector('[name=' + key + ']'), 'Select at least one condition to ' + key + '.')
    }
    await applyEnvironment(next)
  }
}

function conditionReview(q) {
  const score = x => Number.isFinite(x) ? x.toPrecision(5) : '—'
  const merits = q.conditions?.length ? '<div class="strip">Merit by condition</div>' +
    table(['Condition', '°C', q.coarse ? 'Quick' : 'Draft', 'Trial'], q.conditions.map(c => [escapeHTML(c.name), c.temperature, score(c.before),
      c.after > c.before ? '<strong class="gold">' + score(c.after) + ' ↑</strong>' : score(c.after)]), 'metrics envReview') : ''
  const checks = q.verificationConditions
  if (!checks?.length) return merits
  const at = i => fieldLabel(Math.floor(i / waves.length)) + ', ' + waves[i % waves.length] + ' nm'
  const label = c => escapeHTML(c.name) + ' (' + c.temperature + ' °C)'
  const worst = checks.filter(c => Number.isFinite(c.worstRMS)).sort((a,b) => b.worstRMS - a.worstRMS)[0]
  const regressions = checks.filter(c => c.increase > 0).sort((a,b) => b.increase - a.increase)
  return merits + '<div class="strip">Verification conditions / Worst RMS (µm)</div>' +
    table(['Condition', 'Draft', 'Trial', 'Trace'], checks.map(c => [label(c), score(c.draftRMS),
      c.worstRMS > c.draftRMS && c.draftRMS != null ? '<strong class="gold">' + score(c.worstRMS) + ' ↑</strong>' :
        score(c.worstRMS), c.ok ? 'Pass' : '<strong class="gold">Failed</strong>']), 'metrics envReview') +
    '<div class="info">Trace checks pupil limits and RMS availability. Run Tolerance to check manufacturing requirements.</div>' +
    checks.filter(c => !c.ok).map(c => '<div class="info gold">' + label(c) + ' / ' +
      escapeHTML(c.reason || 'Verification failed') + '</div>').join('') +
    checks.filter(c => c.draftRMS == null).map(c => '<div class="info gold">' + label(c) +
      ' / Draft RMS unavailable. ' + escapeHTML(c.draftError || '') + '</div>').join('') +
    (worst ? '<div class="info">Largest measured trial RMS ' + score(worst.worstRMS) + ' µm at ' + label(worst) +
      ', ' + at(worst.worstAt) + '</div>' : '') +
    regressions.map(c => '<div class="info gold">' + label(c) + ' / ' + c.worse + ' worse. Largest increase +' +
      Number(c.increase.toPrecision(4)) + ' µm at ' + at(c.increaseAt) + '</div>').join('')
}
