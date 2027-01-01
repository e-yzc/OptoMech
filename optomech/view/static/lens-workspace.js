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
