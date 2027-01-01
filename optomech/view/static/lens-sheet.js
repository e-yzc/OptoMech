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
