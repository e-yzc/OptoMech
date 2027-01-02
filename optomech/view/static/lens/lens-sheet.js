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
    rows.push([i + (p.stop === i ? ' *' : ''), desc, f.A ? 'Even asphere' : f.R === null ? 'Plane' : f.K ? 'Conic' : 'Sphere', f.R === null ? '∞' :
      fixed(f.R), fixed(f.T), escapeHTML(f.M) + (review ? '' : ' ▾'), (follows(i) ? '<span class="tag" title="Adaptive diameter">' + (p
        .adaptive?.link_groups ? 'A' + diameterGroups(p).find(g => g.includes(i))[0] : 'A') + '</span>' : '') + fixed(f
        .D, 3), fixed(f.K), fixed(x)
    ])
    x += f.T;
    last = f.M
  }
  rows.push(['IMG', 'Image', 'Plane', '∞', '—', '—', '—', '—', fixed(x)])
  let html = '<table class="grid"><thead><tr>' + cols.map(x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    rows.map((row, i) => '<tr class="' + (i === r ? 'selected ' : '') + (i === 0 || i === p.N + 1 ? 'fixed' : '') + '">' +
      row.map((v, j) => {
        const selected = r === i && c === j
        const reason = review ? 'Trial locked' : j === 6 && follows(i) ? 'Adaptive diameter. Change Diameter mode to Fixed to enter a value.' :
          j === 7 && p['R' + i] === null ? 'Choose Sphere or Conic to edit K.' : ''
        const cell = '<td class="' + (selected ? 'focus ' : '') + (reason ? 'readonly' : '') + '" title="' + reason + '">'
        if (j === 2 && i && i <= p.N && !review) {
          const types = ['Plane', 'Sphere', 'Conic', 'Even asphere'].map(type => [type, type])
          return cell + options(types, v, 'changeSurfaceType(' + i + ',this.value)', 'Surface type S' + i, selected) +
            (v === 'Even asphere' ? b('…', 'asphereDialog(' + i + ')', 'solid', false, 'Coefficients S' + i) : '') + '</td>'
        }
        if (j === 5 && i && i <= p.N && !review)
          return cell + '<button ' + (selected ? 'id="current"' : 'tabindex="-1"') +
            ' title="Choose medium after S' + i + '" onclick="openMaterials(' + i + ')">' + v + '</button></td>'
        return cell + '<button ' + (selected ? 'id="current"' : 'tabindex="-1"') +
          ' onclick="selectCell(' + i + ',' + j + ',true)">' +
          (bounds[(letters[j - 3] || '_') + i] ? '<span class="tag">V</span>' : '') + v + '</button></td>'
      }).join('') + '</tr>').join('') + '</tbody></table>'
  return '<div class="line actions">' + b('+ Surface', 'insertSurface()', 'action', review,
      'Insert after selection') + b('Insert rows…', 'insertMenu()', 'solid', review) + b('Apertures…', 'apertures()', 'solid',
      review || !p.N) + b('Duplicate', 'insertSurface(true)', 'solid', review || !r || r > p.N) + b('Delete surface',
      'removeRow()', 'solid', review || !r || r > p.N, 'Remove the selected surface and its thickness') +
    '<small class="push">* Stop &emsp; V Variable &emsp; ' + (p.adaptive?.link_groups ? 'A# Linked' : 'A Adaptive') +
    '</small></div><div class="sheet">' + html + '</div>' + editor()
}

function blank() {
  return '<div class="empty"><strong>Blank prescription</strong><p>Choose + Surface to add one interface, or Insert rows… to enter several.<br>Radius (mm), thickness (mm), medium after</p></div>'
}
let {
  bounds,
  manualBounds,
  goals,
  custom,
  formula,
  strategy,
  solveMode,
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
async function api(route, data, signal) {
  if (route === 'trace') data = {environment, ...data}
  let res = await parent.fetch('/api/lens/' + route, {
    method: 'POST',
    signal,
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
  pop('<h2>Calculation stopped</h2><p>' + escapeHTML(e.message) + '</p>' + (cur?.p.adaptive && !review && /aperture|clip|vignet/i.test(e.message) ? b('Apertures…',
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

// A trace temporarily makes the workspace inert. Keep typing in the next cell.
// A redraw replaces controls. Resolve the same action in the same panel,
// including when a click has to wait for the active cell's trace.
function controlLocator(element) {
  if (!element || !element.closest('#app, #float')) return () => null
  if (element.id) return () => $(element.id)
  const scope = ['.tools', 'header', '.grid', '.edit', '.actions', '.dock', '.review', 'aside', '#float']
    .find(selector => element.closest(selector)) || '#app'
  const attribute = ['aria-label', 'onclick', 'onchange', 'title'].find(name => element.getAttribute(name))
  const label = attribute ? element.getAttribute(attribute) : element.textContent
  const find = () => Array.from(document.querySelectorAll(scope + ' ' + element.localName)).filter(candidate =>
    (attribute ? candidate.getAttribute(attribute) : candidate.textContent) === label)
  const index = find().indexOf(element)
  return () => find()[index]
}

function drawFocus() {
  const active = document.activeElement
  const locate = controlLocator(active.closest('details')?.querySelector('summary') || active)
  const sheet = document.querySelector('.sheet')
  const left = sheet?.scrollLeft, top = sheet?.scrollTop
  return () => {
    if (sheet) document.querySelector('.sheet')?.scrollTo(left, top)
    pendingCell?.restore()
    if (!$('dlg').open && !pendingCell) {
      const element = locate()
      if (element && !element.disabled) element.focus({preventScroll:true})
    }
  }
}

function editableCell(i, j) {
  return !review && i >= 1 && i <= cur.p.N && j >= 3 && j <= 7 &&
    !(j === 6 && follows(i)) && !(j === 7 && cur.p['R' + i] === null)
}

// Tab advances the same way with or without a draft, and leaves the
// spreadsheet at its boundaries so keyboard users can reach other controls.
function adjacentCell(i, j, reverse) {
  for (;;) {
    j += reverse ? -1 : 1
    if (j > 7) { i++; j = 3 }
    if (j < 3) { i--; j = 7 }
    if (i < 1 || i > cur.p.N) return null
    if (editableCell(i, j)) return [i, j]
  }
}

function leaveSheet(reverse) {
  const controls = Array.from(document.querySelectorAll(reverse ?
    '.actions button:enabled' : '.edit input:enabled, .edit select:enabled, .edit button:enabled'))
  controls.at(reverse ? -1 : 0)?.focus()
}

let gridPending = false, gridKeys = [], pendingCell
function replayGridKeys() {
  while (!gridPending && gridKeys.length) {
    const target = $('cellEdit') || $('current')
    if (!target || $('dlg').open) {
      gridKeys = []
      return
    }
    const event = gridKeys.shift()
    if (target.id === 'cellEdit' && (event.key.length === 1 || event.key === 'Backspace')) {
      const back = event.key === 'Backspace'
      const start = target.selectionStart, end = target.selectionEnd
      target.setRangeText(back ? '' : event.key, back && start === end ? Math.max(0, start - 1) : start, end, 'end')
      target.dispatchEvent(new Event('input'))
    } else target.dispatchEvent(new KeyboardEvent('keydown', {...event, bubbles:true, cancelable:true}))
  }
}

function openMaterials(i) {
  selectCell(i, 5, true)
  startCellEdit(cur.p['M' + i], true, true)
}

// The focused cell owns the draft until a navigation key commits it.
function editGridCell(e) {
  if (!editableCell(r, c) || e.target.id !== 'current' || e.ctrlKey || e.metaKey || e.altKey) return false
  const replace = e.key.length === 1 && (c === 5 || /^[0-9.+-]$/.test(e.key))
  if (!replace && !['F2', 'Enter', 'Backspace', 'Delete'].includes(e.key)) return false
  e.preventDefault()
  startCellEdit(replace ? e.key : ['Backspace', 'Delete'].includes(e.key) ? '' : cur.p[letters[c - 3] + r] ?? '', !replace)
  return true
}

function startCellEdit(value, select, browse = false, lowerActive = false) {
  const field = letters[c - 3] + r
  const input = document.createElement('input')
  input.id = 'cellEdit'
  input.autocomplete = 'off'
  input.setAttribute('aria-label', cols[c] + ' S' + r)
  input.value = value
  let cell = $('current').parentElement
  cell.replaceChildren(input)
  if (!lowerActive) input.focus()
  if (select) input.select()
  const menu = document.createElement('div')
  menu.id = 'cellMenu'
  document.body.append(menu)
  let matches = [], choice = 0, closing = false, picked = false
  function position() {
    if (!menu.childElementCount && !menu.textContent) return
    const rect = cell.getBoundingClientRect()
    menu.style.left = Math.max(0, Math.min(rect.left, innerWidth - menu.offsetWidth)) + 'px'
    menu.style.top = (rect.bottom + menu.offsetHeight > innerHeight ? rect.top - menu.offsetHeight : rect.bottom) + 'px'
  }
  function suggest() {
    menu.replaceChildren()
    input.removeAttribute('aria-invalid')
    const query = browse ? '' : input.value.trim().toUpperCase()
    if (c !== 5 || Number(query) > 0) {
      matches = []
      return
    }
    const names = [...new Set([String(cur.p[field]), 'Air', ...glasses])]
    const rank = name => {
      const code = name.toUpperCase()
      if (code === query) return -3
      if (code === 'N-' + query) return -2
      if (code.endsWith('-' + query)) return -1
      return code.indexOf(query)
    }
    choice = 0
    matches = query ? names.filter(name => name.toUpperCase().includes(query))
      .sort((a, b) => rank(a) - rank(b)) : names
    menu.scrollTop = 0
    for (const name of matches) {
      const button = document.createElement('button')
      button.textContent = name
      button.title = '↑ / ↓ to choose, Enter to apply'
      button.onmousedown = ev => ev.preventDefault()
      button.onclick = () => finish('Enter', null, name)
      menu.append(button)
    }
    menu.firstElementChild?.classList.add('on')
    position()
  }
  function invalid(message) {
    input.setAttribute('aria-invalid', 'true')
    menu.textContent = message
    menu.setAttribute('role', 'alert')
    position()
    input.focus()
    return false
  }
  function restore() {
    const current = $('current')
    if (!current) return
    cell = current.parentElement
    const start = input.selectionStart, end = input.selectionEnd
    cell.replaceChildren(input)
    if (lowerActive && $('value')) {
      $('value').value = input.value
      $('value').focus({preventScroll:true})
    } else {
      input.focus({preventScroll:true})
      input.setSelectionRange(start, end)
    }
    mirror()
    position()
  }
  function mirror() {
    if (!lowerActive && $('value')) $('value').value = input.value
    syncDirty()
  }
  function changed() {
    return input.value.trim() !== String(cur.p[field] ?? '') ||
      !!(picked && matches[choice] !== String(cur.p[field]))
  }
  async function finish(key, next, material) {
    if (closing) return false
    const text = input.value.trim()
    let value = cur.p[field]
    if (key !== 'Escape') {
      if (c === 5) {
        const chosen = picked || key === 'Enter' && text ? matches[choice] : null
        value = parseMedium(material ?? chosen ?? text)
        if (!value) {
          if (matches.length && text) {
            input.setAttribute('aria-invalid', 'true')
            input.focus()
            if (!menu.querySelector('small')) {
              const hint = document.createElement('small')
              hint.textContent = 'Select a material or press Enter to accept.'
              hint.role = 'alert'
              menu.append(hint)
              position()
            }
            return false
          }
          return invalid('Choose a glass, Air or a positive index.')
        }
      } else {
        value = c === 3 && !text ? null : Number(text)
        if (value !== null && (!text || !Number.isFinite(value) || c === 3 && !value || c === 4 && value < 0 ||
          c === 6 && value <= 0)) return invalid('Invalid ' + cols[c].toLowerCase() + '. Esc cancels.')
      }
    }
    closing = true
    menu.remove()
    document.removeEventListener('pointerdown', outside, true)
    document.removeEventListener('scroll', position, true)
    pendingCell = null
    const [i, j] = next || [r, c]
    if (value === cur.p[field]) selectCell(i, j, true)
    else {
      gridPending = true
      try {
        await liveEdit(field, value, {r:i, c:j})
      } finally {
        gridPending = false
      }
      if ($('dlg').open) {
        gridKeys = []
        draw()
        return false
      }
      $('current')?.focus({preventScroll:true})
      $('current')?.scrollIntoView({block:'nearest', inline:'nearest'})
      syncDirty()
      replayGridKeys()
    }
    return true
  }
  async function outside(event) {
    const target = event.target
    if (menu.contains(target) || input === target || target.id === 'value' || $('dlg').open) return
    const td = target.closest('.grid td')
    const clicked = target.closest('button, input, select, textarea, summary, label, [onclick]')
    const locate = controlLocator(clicked)
    const next = td && [td.parentNode.sectionRowIndex, td.cellIndex]
    event.preventDefault()
    event.stopPropagation()
    if (!await finish('Blur', next)) return
    if (td && next[1] !== 2 && next[1] !== 5) return
    const action = locate()
    if (!action || action.disabled || action.getAttribute('onclick') === 'applyCell()') return
    action.focus({preventScroll:true})
    if (action.matches('select')) {
      try { action.showPicker?.() } catch { /* Some browsers only allow pointer gestures. */ }
    } else if (!action.matches('input:not([type=checkbox]),textarea')) action.click()
  }
  function onKey(ev) {
    if (closing) return
    if (matches.length && ['ArrowUp', 'ArrowDown'].includes(ev.key)) {
      ev.preventDefault()
      ev.stopPropagation()
      menu.children[choice].classList.remove('on')
      choice = (choice + (ev.key === 'ArrowUp' ? -1 : 1) + matches.length) % matches.length
      picked = true
      menu.children[choice].classList.add('on')
      menu.children[choice].scrollIntoView({block:'nearest'})
      syncDirty()
      return
    }
    if (!['Escape','Enter','Tab','ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(ev.key)) return
    ev.preventDefault()
    ev.stopPropagation()
    if (ev.key === 'Tab') {
      const next = adjacentCell(r, c, ev.shiftKey)
      finish('Tab', next).then(ok => { if (ok && !next) leaveSheet(ev.shiftKey) })
      return
    }
    let i = r, j = c
    if (ev.key === 'ArrowRight') j++
    else if (ev.key === 'ArrowLeft') j--
    else if (ev.key === 'ArrowUp') i--
    else if (ev.key === 'ArrowDown') i++
    finish(ev.key, [Math.max(0, Math.min(cur.p.N + 1, i)), Math.max(0, Math.min(8, j))])
  }
  document.addEventListener('pointerdown', outside, true)
  document.addEventListener('scroll', position, true)
  input.onfocus = () => { lowerActive = false }
  input.oninput = () => { lowerActive = false; picked = browse = false; suggest(); mirror() }
  input.onkeydown = onKey
  pendingCell = {
    restore, changed, finish, onKey,
    fromLower(text) { lowerActive = true; input.value = text; suggest(); syncDirty() }
  }
  suggest()
  mirror()
}

// The selected-value field and the spreadsheet share a single unsaved edit.
document.addEventListener('input', event => {
  if (event.target.id !== 'value' || !editableCell(r, c)) return
  if (!pendingCell) startCellEdit(event.target.value, false, false, true)
  else pendingCell.fromLower(event.target.value)
})
document.addEventListener('keydown', event => {
  if (event.target.id === 'value' && pendingCell) pendingCell.onKey(event)
}, true)
