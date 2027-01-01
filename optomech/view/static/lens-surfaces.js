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
// Assign each inserted face before tracing, including a plane surrounded by air.
// Existing fixed members of a linked element must stay fixed.
function newLensDefaults(p) {
  let pending = new Set(p.unassigned || []),
    cfg = p.adaptive,
    active = new Set(cfg?.surfaces || [])
  if (!pending.size) return
  let linked = cfg ? !!cfg.link_groups : true
  for (const group of diameterGroups(p, linked)) {
    const fixed = group.find(i => !pending.has(i) && !active.has(i))
    for (const i of group) {
      if (!pending.has(i)) continue
      if (fixed) p['D' + i] = p['D' + fixed]
      else active.add(i)
    }
  }
  p.unassigned = []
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
  let plan = {}, manual = {}
  for (let [id, bnd] of Object.entries(bounds)) {
    const [, prefix, index] = id.match(/^([RTK]|A\d+_)(\d+)$/)
    let j = shift(+index)
    if (j) {
      plan[prefix + j] = bnd
      if (manualBounds[id]) manual[prefix + j] = manualBounds[id]
    }
  }
  let expr = formula.replace(/\b([RTK]|A\d+_)(\d+)\b/g, (_, a, i) => shift(+i) ? a + shift(+i) : 'removed_' + a + i)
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
    manualBounds: manual,
    tol: shiftTolerances(p, next, shift),
    formula: expr,
    r: Math.min(start + Math.max(1, added.length), list.length || 1),
    c: 3
  })
}

function insertSurface(duplicate = false) {
  const start = Math.min(r, cur.p.N)
  const medium = start ? cur.p['M' + start] : 'Air'
  alter(start, 0, [duplicate ? getRows(cur.p)[r - 1] : face(null, 5, medium)], duplicate ? 'duplicate' : 'one')
}

function glassList() {
  return '<datalist id="glasslist">' + ['Air', ...glasses].map(v => '<option value="' + escapeHTML(v) + '">').join('') +
    '</datalist>'
}

function parseMedium(value) {
  const m = value.trim().toLowerCase()
  if (m === 'air') return 'Air'
  if (Number.isFinite(+m) && +m > 0) return +m
  return glasses.find(x => x.toLowerCase() === m)
}

function insertMenu() {
  if (review || busy || saving) return
  const n = cur.p.N, start = Math.min(r, n)
  const positions = [[start, !r ? 'After object' : r > n ? 'Before image' : 'After S' + r]]
  if (r && r <= n) positions.push([r - 1, 'Before S' + r])
  if (start < n) positions.push([n, 'Before image'])
  pop('<div class="line"><h2>Insert rows</h2>' + (n ? options(positions, start, 'numberRows()', 'Insertion position') : '') +
    '</div><p>Tab through cells or paste three columns from a spreadsheet. Use consecutive glass rows for cemented interfaces. Enter Air for a gap.</p>' +
    '<div class="entry"><table><thead><tr><th>#</th><th>Radius (mm)</th><th>Thickness (mm)</th><th>Medium after</th></tr></thead>' +
    '<tbody id="rows"></tbody></table></div>' + glassList() +
    '<p id="problem" class="gold" role="alert"></p>' + b('Insert rows', 'applyRows()', 'action') + b('Cancel', 'closeDialog()') +
    '<small>Ctrl / ⌘ + Enter to insert</small>')
  const body = $('rows')
  body.oninput = () => {
    $('problem').textContent = ''
    while (body.rows.length > 1 && !entryValues(body.lastElementChild).some(Boolean) &&
      !entryValues(body.lastElementChild.previousElementSibling).some(Boolean)) body.deleteRow(-1)
    if (entryValues(body.lastElementChild).some(Boolean)) addEntry()
  }
  body.onpaste = pasteRows
  body.onkeydown = e => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault()
      applyRows()
    }
  }
  addEntry()
  body.querySelector('input').focus()
}

function entryStart() {
  return Number($('dlg').querySelector('select')?.value || 0)
}

function numberRows() {
  const start = entryStart()
  for (const row of $('rows').rows) row.cells[0].textContent = start + row.sectionRowIndex + 1
}

function addEntry() {
  const row = $('rows').insertRow()
  row.insertCell().textContent = entryStart() + row.sectionRowIndex + 1
  for (const [name, hint] of [['Radius', 'Plane'], ['Thickness', '5'], ['Medium', 'Air']]) {
    const input = document.createElement('input')
    input.placeholder = hint
    input.setAttribute('aria-label', name + ' row ' + (row.sectionRowIndex + 1))
    if (name === 'Medium') input.setAttribute('list', 'glasslist')
    row.insertCell().append(input)
  }
}

function entryValues(row) {
  return Array.from(row.querySelectorAll('input'), input => input.value.trim())
}

document.addEventListener('paste', e => {
  if (!cur || mode !== 'Prescription' || review || busy || saving || $('dlg').open ||
      e.target.closest('input,textarea,select') || !e.clipboardData.getData('text/plain').includes('\t')) return
  insertMenu()
  pasteRows(e, $('rows').querySelector('input'))
})

function pasteRows(e, target = e.target) {
  const text = e.clipboardData.getData('text/plain').replace(/[\r\n]+$/, '')
  if (!/[\t\n]/.test(text)) return
  e.preventDefault()
  const cell = target.closest('td'), start = cell.parentNode.sectionRowIndex
  const lines = text.split(/\r?\n/).map(line => line.split('\t'))
  if (lines.some(line => cell.cellIndex + line.length > 4)) {
    $('problem').textContent = 'Paste radius, thickness and medium starting in the radius column.'
    return
  }
  const rows = $('rows').rows
  lines.forEach((values, i) => {
    if (!rows[start + i]) addEntry()
    values.forEach((v, j) => rows[start + i].cells[cell.cellIndex + j].firstChild.value = v.trim())
  })
  $('rows').oninput()
}

function applyRows() {
  const faces = []
  for (const row of $('rows').rows) {
    const [radius, thickness, medium] = entryValues(row)
    if (!radius && !thickness && !medium && row === $('rows').lastElementChild) break
    const R = /^(plane|inf|∞)?$/i.test(radius) ? null : Number(radius)
    const T = Number(thickness || 5), M = parseMedium(medium || 'Air')
    const error = !radius && !thickness && !medium ? [1, 'Fill this row or enter Air.'] :
      R !== null && (!Number.isFinite(R) || !R) ? [1, 'Use a nonzero radius or leave it blank for a plane.'] :
      !Number.isFinite(T) || T < 0 ? [2, 'Use a nonnegative thickness.'] :
      !M ? [3, 'Choose a catalog glass, Air or a positive index.'] : null
    if (error) {
      $('problem').textContent = 'S' + row.cells[0].textContent + ' — ' + error[1]
      row.cells[error[0]].firstChild.focus()
      return
    }
    faces.push(face(R, T, M))
  }
  if (!faces.length) {
    $('problem').textContent = 'Enter at least one surface.'
    return
  }
  const start = entryStart()
  closeDialog()
  alter(start, 0, faces)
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
    glassList() + '<label class="line"><input id="stop" type="checkbox" ' + (i === p.stop ? 'checked disabled' : '') +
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
    f = face($('rowR').value === '' ? null : +$('rowR').value, +$('rowT').value, parseMedium(m) ?? m, +$('rowD').value, +$('rowK')
      .value)
  if (!m || f.R === 0 || f.D <= 0 || f.T < 0 || !Object.values(f).every(v => typeof v !== 'number' || Number.isFinite(v))) {
    $('problem').textContent = 'Use a nonzero radius, positive diameter, nonnegative thickness and a medium.';
    return
  }
  let a = getRows(cur.p);
  if (f.R === null) f.K = 0
  f.A = a[i - 1].A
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
  if (x !== null && !Number.isFinite(x) || c === 3 && x === 0 || c === 4 && x < 0 || c === 6 && x <= 0) return err(Error(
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

function asphereDialog(i) {
  const p = cur.p, terms = p['A' + i] || []
  const fields = Array.from({length:Math.max(8, terms.length)}, (_, j) => {
    const order = 2 * j + 2
    return '<label class="line">A' + order + ' (mm<sup>−' + (order - 1) + '</sup>)' +
      '<input class="push" aria-label="A' + order + '" type="number" step="any" value="' +
      (terms[j] ?? 0) + '"></label>'
  })
  draw()
  pop('<h2>S' + i + ' &nbsp; Even asphere</h2><p>Sag = base conic + A2 r² + A4 r⁴ + … &nbsp; (r in mm). ' +
    'Set the base radius and conic in the table.</p><form id="terms">' + fields.join('') +
    '<p>Choose coefficients and set their bounds under Optimize → Variables.</p>' +
    '<button type="submit" class="action">Apply' +
    '</button><button type="button" onclick="closeDialog()">Cancel</button></form>')
  $('terms').onsubmit = event => {
    event.preventDefault()
    const values = Array.from($('terms').querySelectorAll('input'), input => Number(input.value))
    while (values.length > 2 && !values.at(-1)) values.pop()
    closeDialog()
    commit({...p, ['A' + i]:values}, {r:i, c:2})
  }
  $('terms').querySelector('[aria-label="A4"]').select()
}

function changeSurfaceType(i, type) {
  if (review || busy || saving) return
  if (type === 'Even asphere') return asphereDialog(i)
  const p = {...cur.p}
  delete p['A' + i]
  const plan = {...bounds}
  const radius = 'R' + i, conic = 'K' + i
  if (type === 'Plane') {
    p[radius] = null
    delete plan[radius]
  } else if (p[radius] === null) {
    p[radius] = Math.max(50, p['D' + i] * 2)
  }
  p[conic] = type === 'Conic' ? (p[conic] || -1) : 0
  if (type !== 'Conic') delete plan[conic]
  commit(p, {bounds:plan, r:i, c:2})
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
  if (cur.p['A' + r]) text += b('Coefficients…', 'asphereDialog(r)', 'solid')
  if (c === 6) text += options([
    [0, 'Fixed'],
    [1, 'Adaptive']
  ], +follows(r), 'setDiameterMode(r,+this.value)', 'Diameter mode')
  if (c === 6 && follows(r)) text += b('Ø ' + fixed(cur.p[field], 5), 'apertures()', 'solid')
  else if (c === 7 && cur.p['R' + r] === null) text += '<span>Choose Sphere or Conic to set a conic constant.</span>'
  else if ([3, 4, 6, 7].includes(c)) text +=
    '<input type="text" inputmode="decimal" id="value" aria-label="Selected value" placeholder="Plane" value="' + (cur.p[field] ??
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
