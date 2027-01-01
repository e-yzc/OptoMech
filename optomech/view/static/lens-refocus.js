// The physical reference prescription owns the image gap. Condition views
// are derived from that prescription and cannot be edited independently.
function quickRefocus() {
  if (review || selectedCondition || !cur.p.N || cur.issue) return
  return work(async () => {
    const {design, shift, rms} = await api('refocus', {p:{...cur.p, rays:counts[0]}, environment})
    const id = 'T' + cur.p.N
    const gap = design.p[id]
    let message = 'Already at best focus'
    if (Math.abs(shift) > 1e-10 * Math.max(1, gap)) {
      const next = {...bounds}
      message = 'Image gap ' + (shift > 0 ? '+' : '') + fixed(shift, 5) + ' mm'
      if (bounds[id]) {
        const auto = automaticRange(design.p, id)
        const pair = bounds[id].map((value, j) => manualBounds[id]?.[j] ? value : auto[j])
        // An edit outside a manual limit must not invert the saved pair.
        if (pair[0] < pair[1]) next[id] = pair
        if (gap < pair[0] || gap > pair[1]) message += ' (outside manual bounds)'
      }
      change(saveDesign(design), {bounds:next}, 'refocus image plane')
    }
    document.getElementById('refocusStatus')?.remove()
    const status = document.createElement('div')
    status.id = 'refocusStatus'
    status.role = 'status'
    status.style.cssText = 'position:fixed;bottom:32px;left:8px;right:auto;max-width:calc(100% - 16px);z-index:98;' +
      'pointer-events:none;background:#203c52;color:white;padding:6px 10px'
    status.textContent = message + ' / Weighted RMS ' + fixed(rms, 3) + ' µm at ' + environment.reference + ' °C'
    $('app').append(status)
    setTimeout(() => status.remove(), 4000)
  }, 'Finding best focus')
}
