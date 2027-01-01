function analysis() {
  const view = displayedTrace()
  const labels = {Spots:'Spot diagrams', MTF:'Modulation transfer function', PSF:'Point spread function',
    Energy:'Encircled energy', OPD:'Wavefront error', Focus:'Through focus', Fresnel:'Fresnel reflectance',
    Thermal:'Compare thermal conditions'}
  let html = '<div class="tabs analysisTabs">' + ['Spots', 'MTF', 'PSF', 'Energy', 'OPD', 'Focus', 'Fresnel', 'Thermal'].map(v => b(v, "kind='" +
    v + "';draw()", kind === v ? 'on' : '', false, labels[v])).join('') + '</div>';
  if (kind === 'Thermal') return html + thermalPanel()
  if (kind === 'Focus') return html + focusUI()
  if (kind === 'Fresnel') return html + fresnel()
  if (kind === 'Spots') return html + plots() + metrics()
  let field = Math.floor(sample / waves.length),
    id = [trial ? draft.solution : key, conditionNumber(), field, channel, samples].join('/'),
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
        p: view.p,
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
  return html + '<div class="info" title="Check convergence by increasing pupil samples.">Strehl &nbsp; ' + fixed(a.strehl, 5) + '<br>Pixel pitch &nbsp; ' + fixed(a.dx, 3) +
    ' µm</div>'
}

function analyze(x) {
  kind = x;
  show('Analysis')
}

let expanded = false

function prerequisites() {
  return !cur.p.N ? 'Add a surface or insert rows first.' : cur.issue ? 'Correct the prescription first.' : ''
}

function keyboardHelp() {
  pop('<h2>Prescription shortcuts</h2>' + table(['Key', 'Action'], [
    ['Type', 'Replace selected value'], ['Enter / F2', 'Edit selected value'],
    ['Enter / Esc', 'Commit or cancel an edit'], ['Tab / Shift+Tab', 'Next or previous editable cell'],
    ['Arrows', 'Commit and move'], ['↑ / ↓ in materials', 'Browse matches, then Enter to choose'],
    ['Delete / Backspace', 'Clear cell for editing'], ['V', 'Toggle optimization variable'],
    ['Insert', 'Insert rows'], ['Ctrl / Cmd + S', 'Save'], ['Ctrl / Cmd + Z', 'Undo']
  ]) + '<div class="line">' + b('Close', 'closeDialog()', 'push solid') + '</div>')
}

function lower() {
  const reason = prerequisites()
  if (reason && mode !== 'System') mode = 'Prescription'
  if (mode === "Ray report" && !cur.rows.length) mode = "Prescription";
  return '<div class="tabs">' + ['Prescription', 'System', 'First order', 'Ray report'].map((a, i) => b(a, "mode='" + a +
    "';draw()", mode === a ? 'on' : '', !!reason && i > 1, i > 1 ? reason : '')).join('') +
    '<small class="push desktop">Surface data in mm</small>' + b('Keys', 'keyboardHelp()', 'solid', false, 'Prescription shortcuts') +
    '<button hidden id="scrollGrid" title="Show more columns" onclick="scrollColumns()">→</button></div>' + (
    mode === 'Prescription' ? grid() : mode === 'First order' ? firstOrder() : mode === 'System' ? table(['Setting',
      'Value', 'Units'
    ], [
      ['Entrance pupil', b(fixed(cur.p.pupil, 3), 'settings()', 'solid', review), 'mm'],
      ['Fields (X, Y)', b(angles.map(f => '(' + f.join(', ') + ')').join(' / '), 'settings()', 'solid', review), 'deg'],
      ['Wavelengths', b(waves.join(', '), 'settings()', 'solid', review), 'nm'],
      ['Object', 'Infinity', ''], ...stages.map((v, i) => [v, b(fmtCount(counts[i]), 'sampling()', 'solid'),
        'rays / bundle'
      ]), ['Transmission', 'Fresnel', ''],
      ['Total track', fixed(track()), 'mm']
    ], 'metrics') : '<div class="sheet">' + table(['Field', 'λ (nm)', 'Hits', 'Clip', 'Miss', 'TIR', 'X (mm)', 'Y (mm)',
      'RMS (µm)'
    ], displayedTrace().rows.map((x, i) => [b(fieldLabel(Math.floor(i / waves.length)), 'choose(' + i + ')', sample === i ? 'on' :
      ''), waves[i % waves.length], x.hits, x.clip, x.miss, x.tir, fixed(x.x, 5), fixed(x.y, 5), rms(x, 3)])) + '</div>')
}

function scrollColumns() {
  const sheet = document.querySelector('.sheet')
  if (!sheet) return
  const next = sheet.scrollLeft + sheet.clientWidth - 70
  const end = sheet.scrollWidth - sheet.clientWidth
  sheet.scrollLeft = $('scrollGrid').textContent === '←' ? 0 : end - next < 60 ? end : next
}

function columnHint() {
  const sheet = document.querySelector('.grid')?.parentElement
  if (!sheet || !$('scrollGrid')) return
  sheet.onscroll = () => {
    const end = sheet.scrollWidth - sheet.clientWidth
    const back = sheet.scrollLeft >= end - 1
    const button = $('scrollGrid')
    button.hidden = end < 1
    button.textContent = back ? '←' : '→'
    button.title = back ? 'Return to first columns' : 'Show more columns'
    button.setAttribute('aria-label', button.title)
  }
  sheet.onscroll()
}

let panelSize = null

function setupPanelDivider() {
  const grip = $('panelGrip')
  if (innerWidth <= 900) return
  const min = 342, max = Math.min(820, innerWidth - 504)
  const main = grip.parentElement
  function resize(size) {
    panelSize = size
    const width = Math.round(Math.max(min, Math.min(max, size ?? Math.min(innerWidth * .28, 450))))
    main.style.setProperty('--panel-width', width + 'px')
    grip.setAttribute('aria-valuenow', width)
    grip.setAttribute('aria-valuetext', width + ' pixels')
    columnHint()
  }
  grip.setAttribute('aria-valuemin', min)
  grip.setAttribute('aria-valuemax', max)
  resize(panelSize)
  grip.ondblclick = () => resize(null)
  grip.onpointerdown = event => {
    if (event.button !== 0) return
    const start = event.clientX, width = Number(grip.getAttribute('aria-valuenow'))
    grip.setPointerCapture(event.pointerId)
    grip.onpointermove = e => resize(width + start - e.clientX)
    grip.onlostpointercapture = () => { grip.onpointermove = null }
  }
  grip.onkeydown = event => {
    const step = event.shiftKey ? 64 : 16, current = Number(grip.getAttribute('aria-valuenow'))
    const sizes = {ArrowLeft:current + step, ArrowRight:current - step, Home:min, End:max, Enter:null}
    if (!Object.hasOwn(sizes, event.key)) return
    event.preventDefault()
    resize(sizes[event.key])
  }
}

function verificationControl() {
  if (review) return trialVerificationControl()
  const checked = cur.checked && !cur.stale
  const target = counts[checked ? 0 : 2]
  const hint = (checked ? 'Return to preview with ' : 'Check the pupil and retrace with ') +
    fmtCount(target) + ' rays per field and wavelength'
  return b(checked ? 'Return to preview' : 'Verify', 'verify()', 'solid', !!prerequisites(), prerequisites() || hint) +
    '<small>' + fmtCount(target) + ' rays</small>' + (checked && cur.pupil ?
      b(cur.pupil.ok ? 'Passed' : 'Failed', 'verificationReport()', cur.pupil.ok ? 'ok' : 'gold', false,
        'Inspect pupil verification results') : '')
}

function verificationReport() {
  pop('<h2>Pupil verification</h2>' + verifyPupil(cur) +
    '<div class="line">' + b('Close', 'closeDialog()', 'push solid') + '</div>')
}

function navigation(reason, lock) {
  const narrow = innerWidth < 630
  const compact = innerWidth <= 1100
  const noFocus = lock || reason || (conditionNumber() >= 0 || selectedCondition ?
    'Select Reference to refocus the prescription.' : '')
  const sep = '<i class="sep"></i>'
  const files = menu('Design', [
    ['New lens…', 'newDoc()', '', lock],
    ['Open design…', 'loadFile()', '', lock],
    ['Import YAML…', "parent.workspaceAction('l')", '', lock],
    ['Download YAML', 'download()', '', lock],
    ...(narrow ? [['Undo', 'undo()'], ['Redo', 'undo(true)'], ['Ray sampling', 'sampling()']] : [])
  ])
  const view = menu('View', [
    ...(compact ? [
      ['Fit section', 'setZoom(1)', 'F'],
      ['Zoom in', 'setZoom(zoom*1.3)', '', zoom === 4 ? 'Maximum zoom' : ''],
      ['Zoom out', 'setZoom(zoom/1.3)', '', zoom === 1 ? 'Minimum zoom' : ''],
      ...(cur.p.N ? [[mesh ? 'Hide grid' : 'Show grid', 'mesh=!mesh;draw()']] : [])
    ] : []),
    [rays ? 'Hide rays' : 'Show rays', 'rays=!rays;draw()'],
    [dims ? 'Hide dimensions' : 'Show dimensions', 'dims=!dims;draw()'],
    ['Float / dock spots', 'floatPlot()', '', reason]
  ])
  const history = narrow || review ? '' :
    b('↶ Undo', 'undo()', '', !historyList.length) + b('↷ Redo', 'undo(true)', '', !future.length)
  const tools = (review ? b('Draft', 'trial=false;draw()', trial ? '' : 'on') +
    b('Trial', 'trial=true;draw()', trial ? 'on' : '') + b('Review', 'compare()', 'action') :
    b('Save', 'saveLens()', 'solid', !dirty()) + history + sep +
    b('Fields & λ', 'settings()', 'solid', false, 'System settings, pupil, fields and wavelengths') +
    b('Environment', 'editEnvironment()', 'solid')) +
    (narrow ? '' : b('Ray sampling', 'sampling()', 'solid')) +
    b('Refocus', 'quickRefocus()', 'action', !!noFocus,
      noFocus || 'Move the image plane to weighted polychromatic RMS best focus at reference temperature using preview rays.')
  const zoomTools = compact ? '' : sep + b('Fit', 'setZoom(1)', '', false, 'Fit optical section (F)') +
    b('−', 'setZoom(zoom/1.3)', 'solid', zoom === 1, 'Zoom out') +
    b('+', 'setZoom(zoom*1.3)', 'solid', zoom === 4, 'Zoom in') +
    (cur.p.N ? '<label><input type="checkbox" ' + (mesh ? 'checked' : '') +
      ' onchange="mesh=this.checked;draw()">Grid</label>' : '')
  return '<header>' + files + view + '<div class="tools">' + tools + zoomTools +
    '</div><b class="push docname">' + escapeHTML(cur.p.name) + '</b></header>'
}

function draw() {
  const restoreFocus = drawFocus()
  if (!db[key]) return;
  let prev = document.querySelector('.spots'),
    left = prev?.scrollLeft || 0,
    top = prev?.scrollTop || 0
  let aside = document.querySelector('aside'),
    scroll = aside?.dataset.side === side ? aside.scrollTop : 0
  draft = db[key];
  cur = trial ? db[draft.solution] : draft.baseline ?? draft;
  refreshCondition()
  syncSpec();
  if (cur.p.adaptive) pupilPlan.allowClip = false;
  t = trial;
  k = sample;
  refresh();
  const reason = prerequisites()
  const lock = review ? 'Keep or discard the trial first.' : ''
  if (reason) {
    side = 'Analysis'
    $('float').hidden = true
  }
  const head = navigation(reason, lock)
  const condition = conditionTools()
  let view =
    '<div class="strip sectionTools">' + (condition ||
      '<span class="desktop sectionName" title="Meridional view at 1:1 aspect ratio">Optical section</span>') + '<span class="push"></span>' +
    b(expanded ? 'Show section' : 'Hide section', 'expanded=!expanded;draw()', 'solid', false,
      expanded ? 'Show optical section' : 'Hide optical section for more editing space') + '<small>Field</small>' +
    options(fieldOptions(), Math.floor(sample / waves.length),
      'choose(waves.length*Number(this.value)+sample%waves.length)', 'Active field') + options(waves.map((x, i) => [i, x +
      ' nm'
    ]), sample % waves.length, 'choose(sample-sample%waves.length+Number(this.value))', 'Wavelength') + options([
      ['Both', 'All fields'],
      ['Single', 'Active only']
    ], fields, 'fields=this.value;draw()', 'Visible fields') + '</div>';
  const optical = displayedTrace()
  let drawing = section()
  let legend = rays && cur.n ? angles.map((_, i) => fields === 'Both' || i === Math.floor(sample / waves.length) ?
    '<span><i style="color:' + fieldColor(i) + '"></i>' + fieldLabel(i) + '</span>' : '').join('') : ''
  if (mesh && cur.p.N) legend += '<span class="pitch">' + gridPitch + '</span>'
  const issue = cur.issue && cur.p.N ? '<div role="alert" class="geometryIssue">' + escapeHTML(cur.issue) + '</div>' : ''
  let stage = (legend ? '<div class="key">' + legend + '</div>' : '') + '<div class="stage">' + drawing + issue +
    '</div><div class="line"><span class="desktop">Pupil Ø ' + fixed(cur.p.pupil, 2) + ' mm &emsp; Track ' + fixed(
  track(optical.p)) + ' mm</span><span class="push num">' + fieldLabel(Math.floor(sample / waves.length)) + ' &nbsp; ' + waves[
      sample % waves.length] + ' nm &nbsp; RMS ' + rms(optical.rows[sample], 2) + ' µm</span></div>';
  const sideTabs = active => ['Analysis', 'Optimize', 'Tolerance'].map(a =>
    b(a, "show('" + a + "')", active && side === a ? 'on' : '', !!reason && a !== 'Analysis',
      a === 'Analysis' ? '' : reason)).join('')
  let tabs = '<div class="tabs mobile">' + b('Table', 'mobile=false;draw()', !mobile ? 'on' : '') + sideTabs(mobile) + '</div>'
  let panel = '<aside data-side="' + side + '"><div class="tabs desktop">' + sideTabs(true) + '</div><div class="ana">' +
    (cur.issue ? '<div class="strip">' + (cur.p.N ? 'Check prescription' : 'Surface data') +
    '</div><div class="info">' + (cur.p.N ? escapeHTML(cur.issue) :
      'Add a surface or insert rows to enable analysis, optimization and tolerancing.') +
    '<p>Thickness runs from this vertex to the next. The final thickness ends at the image.</p><p>For a cemented group, choose glass after consecutive rows and air after the last face.</p></div>' :
    side === 'Analysis' ? analysis() : side === 'Tolerance' ? tolerance() : solver()) + '</div>' + (review ?
    '<div class="line review">' + b('Discard', 'discard()', 'push solid') + b('Keep changes', 'keep()', 'action', failedTrial(),
      keepHint()) + '</div>' : side === 'Optimize' && !prerequisites() ? solverActions() : '') + '</aside>';
  $('app').innerHTML = head + '<main class="' + (mobile ? 'showAnalysis' :
      '') + (expanded ? ' expanded' : '') + '"><article>' + view + stage + tabs +
    '<div class="grip" onpointerdown="resizeDock(event)"></div><div id="dock" class="dock" ' + (height ? 'style="height:' +
      height + 'px"' : '') + '>' + lower() + '</div></article>' +
    '<div id="panelGrip" role="separator" aria-label="Analysis panel width" tabindex="0" aria-orientation="vertical" ' +
    'title="Drag or use left and right arrows to resize. Double-click or press Enter to reset."></div>' + panel + '</main><footer><span class="' + (cur.stale || cur
      .pupil?.ok === false || failedTrial() ? 'gold' : 'ok') + '">' + (review ? trial ? 'Trial' : 'Draft' : stageLabel()) +
    '</span><span class="rayCount" title="Current rays per field and wavelength">' + fmtCount(nRays()) +
    ' rays</span><div id="verifyControl">' + verificationControl() + '</div><div class="losses">' + losses() +
    '</div><span class="push desktop">Fresnel</span></footer>';
  if (!$('float').hidden) $('float').innerHTML = '<div class="strip" onpointerdown="movePlot(event)">Spot diagrams (µm)' +
    b('Dock', 'floatPlot()', 'push solid') + '</div>' + spots() + '<div class="line">' + span() +
    ' µm across &emsp; Centroid origin</div>';
  document.querySelector('aside').scrollTop = scroll
  document.querySelector('.spots')?.scrollTo(left, top)
  for (const button of document.querySelectorAll('.tabs button:not(.solid,#scrollGrid),button.spot,button[onclick^="trial="]')) {
    button.setAttribute('aria-pressed', String(button.classList.contains('on')))
  }
  historyLabels()
  updateReferenceWarning()
  restoreFocus()
  setupPanelDivider()
  columnHint()
  syncDirty()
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
  if (gridPending && !e.ctrlKey && !e.metaKey && !e.altKey &&
      (e.key.length === 1 || ['Enter', 'Tab', 'Backspace', 'Escape', 'ArrowLeft', 'ArrowRight', 'ArrowDown', 'ArrowUp'].includes(e.key))) {
    e.preventDefault()
    gridKeys.push({key:e.key, shiftKey:e.shiftKey})
    return
  }
  if ((e.ctrlKey || e.metaKey) && !$('dlg').open) {
    const code = e.key.toLowerCase()
    if (['s', 'n', 'o', 'l'].includes(code)) {
      e.preventDefault()
      if (code === 's') saveLens()
      else parent.workspaceAction(code === 'o' && e.shiftKey ? 'l' : code)
      return
    }
  }
  if (busy || saving || $('dlg').open) return
  const menu = e.target.closest('details')
  if (menu && ['Escape', 'ArrowUp', 'ArrowDown'].includes(e.key)) {
    e.preventDefault()
    if (e.key === 'Escape') {
      menu.open = false
      menu.querySelector('summary').focus()
    } else {
      menu.open = true
      const items = Array.from(menu.querySelectorAll('button:enabled'))
      const index = items.indexOf(e.target)
      const next = e.key === 'ArrowDown' ? index + 1 : index <= 0 ? items.length - 1 : index - 1
      items[next % items.length]?.focus()
    }
    return
  }
  if (e.target.matches('input,select,textarea') && !(e.target.id === 'current' && e.key === 'Tab')) return
  if (mode === 'Prescription' && editGridCell(e)) return
  if (e.key === 'Escape') {
    closeMenus();
    $('float').hidden = true;
    draw();
    return
  }
  if (!e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'f' && (e.target === document.body || e.target.id === 'current')) {
    setZoom(1);
    return
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    undo(e.shiftKey);
    return
  }
  if (e.target.id !== 'current' || mode !== 'Prescription' || mobile && innerWidth <= 900) return
  if (!e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'v' && variable()) {
    setVar(variable(), !bounds[variable()]);
    return
  }
  let i = r,
    j = c;
  if (e.key === 'Insert') {
    e.preventDefault();
    insertMenu();
    return
  }
  if (e.key === 'Tab') {
    e.preventDefault()
    const next = adjacentCell(r, c, e.shiftKey)
    if (next) selectCell(...next, true)
    else leaveSheet(e.shiftKey)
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

function documentData() {
  const {
    rays,
    ...data
  } = db[key].p
  return {p: data, optimizer: {...optimizer(), counts}}
}

function dirty() {
  return !!db[key] && (review || gridPending || pendingCell?.changed() || saved !== JSON.stringify(documentData()))
}

function syncDirty() {
  if (!db[key] || review) return
  const save = document.querySelector('.tools button[onclick="saveLens()"]')
  if (save) save.disabled = !dirty()
  parent.dispatchEvent(new parent.Event('lens-dirty'))
}

document.addEventListener('input', event => {
  if (event.target.closest('.ana')) syncDirty()
})

async function saveForClose() {
  if (review) throw Error('Keep or discard the trial before saving.')
  if (busy || saving) throw Error('Wait for the current operation to finish.')
  if (pendingCell && !await pendingCell.finish('Save'))
    throw Error('Correct the selected field before saving or press Escape to cancel it.')
  if (!dirty()) return
  saving = true
  $('app').inert = true
  try {
    const data = documentData()
    const result = await api('save', {
      file,
      version,
      ...data
    })
    version = result.version
    saved = JSON.stringify(data)
    draw()
  } finally {
    saving = false
    $('app').inert = false
  }
}

function saveLens() {
  if (!busy && !saving && !$('dlg').open) saveForClose().catch(error => { if (!pendingCell) err(error) })
}
window.__viewer = {
  dirty,
  sceneDirty: dirty,
  saving: () => busy || saving || gridPending,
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
  const [result, catalog] = await Promise.all([
    api('open', {file, preview: counts[0]}),
    api('glasses', {})
  ])
  glasses = catalog
  version = result.version
  db[key] = result.design
  tol.errors = defaultToleranceErrors(result.design.p)
  if (result.design.optimizer) {
    const {counts: sampling, ...plan} = result.design.optimizer
    counts = sampling
    if (!plan.manualBounds) {
      plan.manualBounds = {}
      for (const [id, pair] of Object.entries(plan.bounds)) {
        const defaults = automaticRange(result.design.p, id)
        plan.manualBounds[id] = pair.map((value, j) => value !== defaults[j])
      }
    }
    restore({...snapshot(), ...plan})
  }
  saved = JSON.stringify(documentData())
  draw()
}
openLens().catch(error => {
  if (!db[key]) $('app').textContent = error.message
  else err(error)
})
