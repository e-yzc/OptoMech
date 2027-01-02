let gridPitch = ''

function section() {
  const view = displayedTrace()
  if (!cur.p.N) return blank()
  let p = view.p,
    list = getRows(p),
    pos = [0],
    sag = (f, y) => (f.R === null ? 0 : (y * y / f.R) / (1 + Math.sqrt(Math.max(0, 1 - (1 + f.K) * (y / f.R) ** 2)))) +
      (f.A?.reduce((sum, a, j) => sum + a * y ** (2 * j + 2), 0) ?? 0)
  for (let f of list) pos.push(pos.at(-1) + f.T)
  // Fit the visible detector footprint as well as the glass.
  let footprint = 0
  if (rays) displayedTrace().rows.forEach((row, i) => {
    if (i % waves.length !== sample % waves.length || fields !== 'Both' && i !== sample) return
    let h = Math.hypot(row.x, row.y)
    footprint = Math.max(footprint, h)
    for (let [x, y] of row.pts) footprint = Math.max(footprint, h + Math.hypot(x, y) / 1000)
  })
  let radius = Math.max(...list.map(f => f.D / 2), p.pupil / 2, footprint),
    sc = Math.min(730 / Math.max(track(p), 1), 102 / radius),
    X = x => 90 + x * sc,
    Y = y => 151 - y * sc
  let pitch = 10 ** Math.floor(Math.log10(36 / sc))
  pitch *= [1, 2, 5, 10].find(x => x * pitch * sc >= 22)
  let step = pitch * sc
  gridPitch = Number(pitch.toPrecision(4)) + ' mm grid'
  let html = mesh ? '<defs><pattern id="lines" x="90" y="151" width="' + step + '" height="' + step +
    '" patternUnits="userSpaceOnUse"><path d="M0 ' + step + 'V0H' + step +
    '" fill="none" stroke="var(--grid,#384552)" stroke-width="1.7"/></pattern></defs><rect y="-100" width="900" height="520" fill="url(#lines)"/>' :
    ''
  html += '<path stroke="var(--quiet,#60626e)" stroke-dasharray="7 6" d="M0 151H900"/>'
  let font = Math.max(13, Math.min(32, Math.ceil(10800 / (innerWidth <= 900 ? innerWidth : Math.max(550, innerWidth *
    .71)))))
  let pad = Math.max((innerWidth <= 540 ? 3 : 2) * font - 21, (font - 13) * 3 + 5)
  const text = (x, y, v, col = 'var(--quiet,#b7c9d8)') => '<text style="font-size:' + font + 'px" pointer-events="none" x="' + x +
    '" y="' + y + '" fill="' + col + '" text-anchor="middle">' + escapeHTML(v) + '</text>'
  const points = (i, dir) => {
    let f = list[i] || face(null, 0, 'Air', radius * 2);
    return Array.from({
      length: 49
    }, (_, j) => {
      let y = f.D * dir * (.5 - j / 48);
      return [X(pos[i] + sag(f, y)), Y(y)]
    }).join(' ')
  }
  for (let [i, f] of list.entries())
    if (f.M !== 'Air') {
      let col = ['#87c9ff47', '#80dfbd50', '#d4a2ff50'][i % 3]
      html += '<polygon class="pick" onclick="pick(' + (i + 1) + ',4)" fill="' + col +
        '" stroke="var(--quiet,#8fa6b5)" stroke-width=".6" points="' + points(i, 1) + ' ' + points(i + 1, -1) + '"/>'
    }
  // Place selected labels first. Alternate lanes for close vertices and skip labels that cannot fit.
  let labels = [],
    ids = innerWidth <= 540 ? [
      [],
      [],
      []
    ] : [
      [],
      []
    ],
    dimensions = [
      [],
      []
    ]

  function label(lanes, x, y, dir, value, color, selected) {
    let half = String(value).length * .32 * font + (lanes === dimensions ? .62 * font : 4)
    labels.push({
      selected,
      draw() {
        let row = lanes.findIndex(line => line.every(([a, b]) => x + half < a || x - half > b))
        if (row < 0) return
        lanes[row].push([x - half, x + half])
        html += text(x, y + row * dir * (font + 4), value, color)
      }
    })
  }

  for (let [i, f] of list.entries()) {
    let j = i + 1,
      on = j === r,
      offset = X(pos[i]),
      right = X(pos[j]),
      clr = on ? 'var(--link,#75d6ff)' : 'var(--quiet,#b4c9db)'
    html += '<polyline points="' + points(i, 1) + '" stroke="' + clr + '" fill="none" stroke-width="' + (on ? 2.7 : 1.25) +
      '"/><polyline class="pick" onclick="pick(' + j + ')" points="' + points(i, 1) +
      '" stroke="transparent" fill="none" stroke-width="10"/>'
    if (j === p.stop) html += '<path stroke="var(--caution,#e5c386)" stroke-width="3" d="M' + offset + ' ' + Y(f.D / 2) + 'v-9 M' +
      offset + ' ' + Y(-f.D / 2) + 'v9"/>'
    label(ids, offset, 31, -1, 'S' + j + (j === p.stop ? ' *' : ''), clr, on)
    if (dims) {
      let color = on && c === 4 ? 'var(--link,#75d6ff)' : 'var(--quiet,#89a3b7)'
      html += '<path d="M' + offset + ' 269v10m0 -5H' + right + 'm0 -5v10" stroke="' + color + '" stroke-width="' + (on &&
          c === 4 ? 3 : 1) + '"/><path class="pick" onclick="pick(' + j + ',4)" d="M' + offset + ' 274H' + right +
        '" stroke="transparent" stroke-width="15"/>'
      let mid = (offset + right) / 2,
        dist = +f.T.toFixed(3)
      label(dimensions, mid, 280 + font, 1, dist, color, on)
      if (right - offset > String(f.M).length * .65 * font + 12) html += text(mid, 262, f.M)
    }
  }
  label(ids, X(track(p)), 31, -1, 'Image', 'var(--ink,#f1f4f6)', true)
  html += '<path stroke="var(--ink,white)" d="M' + X(track(p)) + ' 44V258"/>'
  html +=
    '<defs><clipPath id="sectionRays"><rect y="39" width="900" height="222"/></clipPath></defs><g clip-path="url(#sectionRays)">'
  if (rays && view.n)
    for (let field of angles.keys())
      if (fields === 'Both' || field === Math.floor(sample / waves.length))
        for (let m = 0; m < displayRays; m++) {
          let angle = meridian(field),
            x = 0,
            y = (m / (displayRays - 1) - .5) * p.pupil - (view.pupil_z?.[sample % waves.length] || 0) * Math.tan(angle),
            idx = view.n[sample % waves.length],
            n = 1,
            pass = true,
            pts = [
              [0, Y(y - 90 / sc * Math.tan(angle))]
            ]
          for (let [i, f] of list.entries()) {
            let sl = Math.tan(angle),
              u = y + (pos[i] - x) * sl,
              h = u,
              z = 0,
              d = 0
            for (let j = 0; j < 12; j++) {
              let den = f.R === null ? 1 : 1 - (1 + f.K) * (h / f.R) ** 2
              if (den <= 0) {
                pass = false;
                break
              }
              d = f.R === null ? 0 : h / (f.R * Math.sqrt(den));
              if (f.A) d += f.A.reduce((sum, a, j) => sum + (2 * j + 2) * a * h ** (2 * j + 1), 0)
              z = sag(f, h)
              let delta = (h - u - sl * z) / (1 - sl * d)
              if (Math.abs(delta) < 1e-9) break
              h -= delta;
              if (j === 11) pass = false
            }
            if (!pass) break
            x = pos[i] + z;
            y = h;
            pts.push([X(x), Y(y)])
            let normal = -Math.atan(d),
              a = n / idx[i] * Math.sin(angle - normal)
            if (Math.abs(a) > 1 || Math.abs(y) > f.D / 2 + 1e-7) {
              pass = false;
              break
            }
            angle = normal + Math.asin(a);
            n = idx[i]
          }
          if (pass) pts.push([X(track(p)), Y(y + (track(p) - x) * Math.tan(angle))])
          html += '<polyline fill="none" stroke="' + fieldColor(field) + '" pointer-events="none" points="' + pts.join(
            ' ') + '"/>'
        }
  html += '</g>'
  labels.sort((a, b) => Number(b.selected) - Number(a.selected)).forEach(item => item.draw())
  let w = 900 / zoom,
    center = X(pos[Math.max(0, r - 1)])
  return '<svg viewBox="' + Math.max(0, Math.min(900 - w, center - w / 2)) + ' ' + (160 - (160 + pad) / zoom) + ' ' + w +
    ' ' + (320 + 2 * pad) / zoom + '">' + html + '</svg>'
}

function losses() {
  let sum = k => displayedTrace().rows.reduce((n, z) => n + z[k], 0)
  if (cur.issue) return '<span class="gold">' + (cur.p.N ? 'Trace unavailable' : 'No surfaces') + '</span>'
  let undersampled = displayedTrace().rows.filter(z => z.hits < 2).length
  return (!draft.verifying && (cur.pupil?.ok === false || failedTrial()) ?
    '<span class="gold failedCheck">Verification failed</span>' : '') +
    (undersampled ? '<span class="gold">RMS unavailable for ' + undersampled + ' bundle' + (undersampled === 1 ? '' : 's') +
      ' with fewer than 2 hits</span>' : '') +
    '<span class="' + (sum('hits') < bundles() * nRays() ? 'gold' : '') + '">' + sum('hits').toLocaleString('en-US') +
    ' / ' + (bundles() * nRays()).toLocaleString('en-US') + ' hits</span><span class="desktop">' + sum('clip') +
    ' clipped &emsp; ' + sum('miss') + ' missed &emsp; ' + sum('tir') + ' TIR</span>'
}

function graph(xs, ys, ys2, unit) {
  let max = xs.at(-1),
    x = i => 39 + 280 * xs[i] / max,
    y = v => 175 - v * 150;
  let g = '<svg viewBox="0 0 335 224" width="100%" style="background:var(--paper,#14171b)">';
  for (let i = 0; i < 5; i++) {
    let u = 39 + 70 * i,
      v = 175 - i * 37.5;
    g += '<path d="M39 ' + v + 'H319 M' + u +
      ' 25V175" stroke="var(--grid,#323b43)"/><g fill="var(--quiet,#c7d3de)" font-size="11"><text x="5" y="' + (v + 4) + '">' + fixed(i / 4, 2) +
      '</text><text text-anchor="middle" x="' + u + '" y="192">' + fixed(max * i / 4, 0) + '</text></g>'
  }
  for (let [a, col] of [
      [ys, 'var(--field1,#8ad6ff)'],
      [ys2, 'var(--field0,#ffbf69)']
    ])
    if (a) g += '<polyline fill="none" stroke="' + col + '" stroke-width="1.6" points="' + a.map((v, i) => x(i) + ',' + y(
      v)).join(' ') + '"/>'
  return g + '<text x="175" y="215" fill="var(--quiet,#bbcbd5)" text-anchor="middle">' + unit + '</text></svg>'
}
let surfaceMode = {
    PSF: true,
    MTF: false
  },
  pitch = .59,
  yaw = .68,
  logZ = false,
  extent = 0,
  activeSurface
const palette = ['#1b2851', '#294eaa', '#208cdc', '#30cdc4', '#8fd67a', '#ede453', '#ff9939', '#ec4a28', '#fff4ce']

function gradient(u) {
  const v = Math.max(0, Math.min(.999999, u)) * (palette.length - 1),
    i = Math.floor(v)
  return 'rgb(' + [1, 3, 5].map(j => Math.round(parseInt(palette[i].slice(j, j + 2), 16) * (1 - v + i) + parseInt(palette[
    i + 1].slice(j, j + 2), 16) * (v - i))).join(',') + ')'
}
const lut = Array.from({
  length: 256
}, (_, i) => gradient(i / 255))

function plotSurface(a, large = false) {
  activeSurface = a
  const id = large ? 'expandedSurface' : 'surface',
    isPSF = kind === 'PSF',
    n = isPSF ? a.psfN : samples,
    unit = isPSF ? 'µm' : 'lp/mm',
    dx = isPSF ? a.dx * samples / n : a.f[1]
  if (!a.values) a.values = {}
  if (!a.values[kind]) a.values[kind] = new Float32Array(Uint8Array.from(atob(a[kind]), v => v.charCodeAt(0)).buffer)
  let data = a.values[kind],
    half = n / 2,
    lim = half - 1
  if (!extent) {
    let outer = 1
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++)
        if (data[j * n + i] > (isPSF ? .01 : .065)) outer = Math.max(outer, Math.abs(i - half), Math.abs(j - half))
    lim = Math.min(lim, Math.max(8, Math.ceil(outer * 1.25)))
  } else lim = Math.min(lim, Math.ceil(half / extent))
  let range = fixed(dx * lim, 1)
  let h = '<div class="strip">' + (isPSF ? 'PSF / Interpolated intensity' : 'MTF / Modulation') +
    '<span class="push"></span>' + (large ? b('Close', 'closeDialog();draw()', 'solid') : b('Expand', 'expandSurface()',
      'solid')) + '</div>'
  h += '<canvas tabindex="0" aria-label="Rotate ' + kind + ' surface with arrow keys" id="' + id +
    '" style="display:block;touch-action:none;cursor:grab;background:#11161c;width:100%;height:' + (large ?
      'min(62vh,610px)' : 'clamp(240px,32vh,375px)') +
    '"></canvas><div class="line">0 <span style="height:9px;flex:1;background:linear-gradient(to right,' + palette.join(
    ',') + ')"></span> 1 &emsp; ' + (logZ ? 'Log scale' : 'Linear') + '</div><div class="line">T, S &nbsp; ±' + range +
    ' ' + unit + '<span class="push"></span>Drag to rotate</div><div class="line">' + options([
      [0, 'Auto range'],
      [1, 'Full grid'],
      [2, '½ range'],
      [4, '¼ range'],
      [8, '⅛ range']
    ], extent, 'extent=+this.value;refreshSurface()', 'Axis range') + '<label><input type="checkbox" ' + (logZ ? 'checked' :
      '') + ' onchange="logZ=this.checked;refreshSurface()">Log height</label>' + b('Reset',
      'yaw=.68;pitch=.59;logZ=false;extent=0;refreshSurface()', 'solid push') + '</div>'
  requestAnimationFrame(() => {
    let canvas = $(id);
    if (!canvas) return
    const ctx = canvas.getContext('2d'),
      W = canvas.clientWidth,
      H = canvas.clientHeight,
      D = Math.max(2, devicePixelRatio)
    canvas.width = W * D;
    canvas.height = H * D;
    ctx.scale(D, D)

    function paint() {
      ctx.clearRect(0, 0, W, H)
      const co = Math.cos(yaw),
        si = Math.sin(yaw),
        sp = Math.sin(pitch),
        cp = Math.cos(pitch),
        width = Math.min(W * .294, H / (2.85 * sp + 1.38 * cp + 1)),
        height = width * 1.38 * cp
      const project = (x, y, z) => [W / 2 + width * (co * x - si * y), H / 2 + height / 2 - width * sp * (si * x + co *
        y) - height * z]
      const line = (p, q, col) => {
        ctx.beginPath();
        ctx.moveTo(...p);
        ctx.lineTo(...q);
        ctx.strokeStyle = col;
        ctx.stroke()
      }
      const sx = si > 0 ? 1 : -1,
        sy = co > 0 ? 1 : -1;
      ctx.lineWidth = .7;
      ctx.font = (large ? 12 : 10) + 'px Menlo,monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle'
      for (let i = 0; i <= 4; i++) {
        let u = i / 4,
          v = 2 * u - 1
        for (let [x, y] of [
            [sx, sy],
            [-sx, sy],
            [sx, -sy]
          ]) line(project(x, y, 0), project(x, y, 1), '#445061')
        line(project(-sx, sy, u), project(sx, sy, u), '#34404d');
        line(project(sx, -sy, u), project(sx, sy, u), '#34404d')
        line(project(v, sy, 0), project(v, sy, 1), '#34404d');
        line(project(sx, v, 0), project(sx, v, 1), '#34404d')
      }
      const steps = large ? 144 : 96,
        rows = []

      function heightAt(x, y) {
        let i = Math.floor(x),
          j = Math.floor(y),
          k = j * n + i,
          u = x - i,
          v = y - j
        return (1 - v) * ((1 - u) * data[k] + u * data[k + 1]) + v * ((1 - u) * data[k + n] + u * data[k + n + 1])
      }
      for (let j = 0; j <= steps; j++) {
        let row = [],
          y = sy * (1 - 2 * j / steps)
        for (let i = 0; i <= steps; i++) {
          let x = sx * (1 - 2 * i / steps),
            z = heightAt(half + x * lim, half + y * lim)
          if (logZ) z = Math.log1p(999 * z) / Math.log(1000)
          row.push([...project(x, y, z), z])
        }
        rows.push(row)
      }
      for (let j = 1; j <= steps; j++)
        for (let i = 1; i <= steps; i++) {
          let p = rows[j - 1][i - 1],
            q = rows[j - 1][i],
            r = rows[j][i],
            s = rows[j][i - 1]
          let v = (p[2] + q[2] + r[2] + s[2]) / 4
          ctx.beginPath();
          ctx.moveTo(p[0], p[1]);
          ctx.lineTo(q[0], q[1]);
          ctx.lineTo(r[0], r[1]);
          ctx.lineTo(s[0], s[1]);
          ctx.closePath();
          ctx.fillStyle = ctx.strokeStyle = lut[Math.round(v * 255)];
          ctx.fill();
          ctx.lineWidth = .55;
          ctx.stroke()
          ctx.lineWidth = .55
          if (j % Math.max(1, Math.floor(steps / 16)) === 0) line(s, r, '#d7efff50')
          if (i % Math.max(1, Math.floor(steps / 16)) === 0) line(q, r, '#d7efff50')
        }
      ctx.fillStyle = '#c0d4e5'
      let [originX, originY] = project(-sx, -sy, 0)
      for (let axis of [0, 1]) {
        let [a, b] = axis ? project(-sx, sy, 0) : project(sx, -sy, 0), dir = Math.sign(a - originX) || 1;
        for (let f of (large ? [0, .25, .5, .75, 1] : [0, .5, 1])) {
          let v = (axis ? sy : sx) * (2 * f - 1) * dx * lim
          ctx.fillText(f === .5 ? (axis ? 'S' : 'T') + ' (' + unit + ')' : fixed(v, large ? 1 : 0), originX + (a -
            originX) * f + dir * (large ? 29 : 18), originY + (b - originY) * f + (large ? 16 : 12))
        }
      }
      let left = project(-sx, sy, 0)[0] < project(sx, -sy, 0)[0]
      for (let f of [0, .5, 1]) {
        let [x, y] = project(left ? -sx : sx, left ? sy : -sy, f)
        ctx.fillText(logZ && f === .5 ? '0.031' : String(f), x - 12, y - 6)
      }
    }
    let last
    canvas.onpointerdown = e => {
      canvas.setPointerCapture(e.pointerId);
      last = [e.clientX, e.clientY]
    }
    canvas.onpointermove = e => {
      if (!last) return;
      yaw += (e.clientX - last[0]) * .012;
      pitch = Math.min(1.42, Math.max(.12, pitch + (e.clientY - last[1]) * .01));
      last = [e.clientX, e.clientY];
      paint()
    }
    canvas.onlostpointercapture = () => last = null
    canvas.onkeydown = e => {
      if (e.key.startsWith('Arrow')) {
        e.stopPropagation();
        e.preventDefault();
        yaw += e.key === 'ArrowLeft' ? -.1 : e.key === 'ArrowRight' ? .1 : 0;
        pitch = Math.min(1.42, Math.max(.12, pitch + (e.key === 'ArrowUp' ? .08 : e.key === 'ArrowDown' ? -.08 : 0)));
        paint()
      }
    }
    paint()
  })
  return h
}

function expandSurface() {
  pop('<div class="largeplot">' + plotSurface(activeSurface, true) +
    '<div class="info">T = tangential &emsp; S = sagittal &emsp; ' + fieldLabel(Math.floor(sample / waves.length)) +
    ' &emsp; ' + (channel === -1 ? 'Polychromatic' : waves[channel] + ' nm') + ' &emsp; ' + samples +
    ' pupil samples</div></div>')
}

function refreshSurface() {
  if ($('expandedSurface')) expandSurface();
  else draw()
}
