// Export full precision, independent of the compact numbers shown in the inspector.
function download(report, filename) {
  const columns = ['model','source','reference','launched_power','reference_power','name','type',
    'direction','power','throughput','loss_db','message'];
  function cell(value) {
    if (value == null) return '';
    if (typeof value === 'number') return String(value);
    const prefix = /^[\s=+@-]/.test(value) ? "'" : '';
    return '"' + prefix + value.replaceAll('"','""') + '"';
  }
  const lines = report.rows.map(row => columns.map(k => cell(row[k] ?? report[k])).join(','));
  const url = URL.createObjectURL(new Blob([[columns.join(','), ...lines].join('\r\n')],{type:'text/csv'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = (filename || 'scene').replace(/\.ya?ml$/i,'') + '-throughput.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function analysisPanel({$,h,num,setIssues,refresh,openProfile,select,syncProfile,inspectPower,inspecting,trial=()=>false}) {
  const source = $('powerSource'), ref = $('powerRef'), model = $('powerModel'), direction = $('powerDirection');
  const results = $('powerResults'), totals = $('powerTotals'), info = $('powerInfo'), save = $('exportPower');
  let data, planes, manual = false, baseline, baselineKey;
  function settings() { return {source:source.value,model:model.value}; }
  function selectPower(next) {
    if (next.model === 'physical') {
      // Physical propagation is a profile-only solver.
      next = {source:next.source,model:(data.channels || data.sources).find(s=>s.name===next.source)?.wave ? model.value : 'rays'};
    }
    manual = true;
    model.value = next.model;
    choices();
    source.value = next.source;
    scope();
  }
  function options(menu, choices) {
    const old = menu.value;
    menu.replaceChildren(...choices.map(([value,text]) => h('option',{value,text})));
    if (choices.some(([value]) => value === old)) menu.value = old;
  }
  const fmt = value => value == null ? '—' : num(value,5);
  function scope() {
    const lane = $('powerCrossings').hidden ? '' : direction.value+' on two-way monitors';
    $('powerScope').textContent = [model.value === 'field' ? 'Coherent field' : 'Geometric rays',
      source.value || 'All sources','vs '+(ref.value || 'launch'),lane].filter(Boolean).join(' · ');
  }
  function comparison(rows,draft) {
    const headers = ['Output','Power','Throughput'];
    const saved = new Map(baseline?.rows.map(row => [row.name,row]));
    if (draft) headers.push('Δ pp');
    const head = h('tr',{},headers.map((text,i) => h('th',{scope:'col',class:i ? 'n' : '',text,
      title:i === 3 ? 'Throughput change from saved in percentage points' : null})));
    const entries = rows.flatMap(row => {
      const el = planes.find(e => e.name === row.name);
      const profile = h('button',{class:'plane',text:row.name,'aria-label':'Open Beam Profile for '+row.name,
        onclick:() => openProfile(el,{source:source.value,model:model.value,direction:row.direction})});
      const prior = saved.get(row.name)?.throughput;
      const ratio = row.throughput;
      const delta = Number.isFinite(prior) && Number.isFinite(ratio) ? (ratio-prior)*100 : null;
      const value = h('tr',{},
        h('th',{scope:'row'},profile,row.name === ref.value ? h('small',{text:'Reference'}) : null),
        h('td',{class:'n',text:fmt(row.power)}),
        h('td',{class:'n',text:ratio == null ? '—' : fmt(ratio*100)+'%'}),
        draft ? h('td',{class:'n',text:(delta > 0 ? '+' : '')+fmt(delta)}) : null);
      return row.message ? [value,h('tr',{},h('td',{class:'powerMessage',colspan:headers.length,text:row.message}))] : [value];
    });
    return h('table',{'aria-label':'Output powers and throughput'},h('thead',{},head),h('tbody',{},entries));
  }
  function distribution(row) {
    const prior = baseline?.rows.find(r => r.name === row.name)?.power;
    const change = Number.isFinite(prior) && Number.isFinite(row.power) && prior !== row.power ?
      ' ('+(row.power > prior ? '+' : '')+fmt(row.power-prior)+')' : '';
    const inspect = h('button',{class:'plane',text:row.name,'aria-label':'Inspect '+row.name,
      onclick:() => select({kind:'element',name:row.name})});
    const ratio = row.throughput;
    const loss = ratio === 0 ? '∞ dB' : row.loss_db == null ? '—' : fmt(row.loss_db)+' dB';
    return h('div',{class:'powerItem'},
      h('div',{class:'row'},inspect,h('span',{text:'Loss '+loss})),
      ratio == null ? null : h('div',{class:'meter'},h('div',{style:'width:'+Math.min(100,100*ratio)+'%'})),
      h('div',{class:'row meta'},h('span',{text:[row.type,row.direction].filter(Boolean).join(' · ')}),
        h('span',{text:'Power '+fmt(row.power)+change})));
  }
  function choices() {
    if (!data) return;
    const field = model.value === 'field';
    options(source,[...(field ? [] : [['','All sources']]), ...(data.channels || data.sources).filter(s => !field || s.wave)
      .map(s => [s.name,(s.label || s.name)+' '+s.wavelength_nm+' nm'])]);
    totals.replaceChildren();
    $('powerDistribution').hidden = true;
    $('powerBreakdown').replaceChildren();
    info.textContent = '';
    save.disabled = true;
    scope();
    if (!planes.length) {
      results.textContent = data.editor ? 'Add a monitor to measure power anywhere along a beam.' : 'No monitors or detectors in this trace.';
      return;
    }
    results.textContent = 'Measuring…';
  }
  function query() {
    if (!data || !planes.length || (!$('tab-analysis').classList.contains('on') && !inspecting?.())) return null;
    return {source:source.value,reference:ref.value,model:model.value,direction:direction.value};
  }
  function receive(report,draft,waiting,_,savedReport) {
    const key = JSON.stringify(query());
    if (!draft || key !== baselineKey) baseline = null;
    if (!draft && !report.error) baseline = report;
    if (savedReport?.rows) baseline = savedReport;
    baselineKey = key;
    results.setAttribute('aria-busy','false');
    if (inspectPower) inspectPower(report,baseline,draft);
    totals.replaceChildren();
    $('powerDistribution').hidden = true;
    $('powerBreakdown').replaceChildren();
    $('powerDraft').hidden = false;
    $('powerDraft').className = draft || waiting ? 'meta' : 'meta saved';
    const label = trial() ? 'Optimizer trial' : 'Live draft';
    $('powerDraft').textContent = waiting ? 'Updating…' : !draft ? 'Saved trace' : label+(baseline ? ' · Δ pp vs saved' : ' · Saved comparison unavailable');
    if (report.error) {
      setIssues('Analysis',[{text:report.error,error:true}]);
      results.textContent = report.error;
      save.disabled = true;
      return;
    }
    const field = model.value === 'field';
    totals.append(h('span',{text:'Launched '+fmt(report.launched_power)}));
    if (ref.value) totals.append(h('span',{text:'Reference '+fmt(report.reference_power)}));
    const issues = report.rows.filter(row => row.message).map(row => ({
      text:row.name+' — '+row.message,error:row.power == null,target:{element:row.name}
    }));
    if (!report.reference_power) {
      const text = 'No reference signal. Choose another reference to calculate throughput.';
      totals.append(h('p',{class:'diag',text}));
      issues.push({text});
    }
    setIssues('Analysis',issues);
    results.replaceChildren(comparison(report.rows,draft));
    $('powerDistribution').hidden = !report.rows.length;
    $('powerBreakdown').replaceChildren(...report.rows.map(distribution));
    info.textContent = 'Throughput is plane power divided by reference power. Power uses scene units. ' +
      (field ? 'Port power includes interference between paths from the selected source.' :
        'Ray power excludes interference and ghosts. Repeated crossings can exceed 100%.' +
        (model.options[1].disabled ? ' Enable diffraction on a collimated source or use a Gaussian source for coherent power.' : ''));
    save.onclick = () => download(report,data.file);
    save.disabled = waiting;
  }
  function pending() {
    save.disabled = true;
    $('powerDraft').hidden = false;
    $('powerDraft').textContent = 'Updating… Previous results shown until the trace finishes.';
    results.setAttribute('aria-busy','true');
    if (inspectPower) inspectPower(null);
  }
  $('powerAdd').onclick = () => $('addMonitor').click();
  for (const menu of [source,ref,model,direction]) menu.onchange = () => {
    choices();
    if (menu === model || menu === source) {
      manual = true;
      syncProfile?.(settings());
    }
    refresh();
  };
  return {query, receive, pending, settings, selectPower,
    needsBaseline: () => !baseline || baselineKey !== JSON.stringify(query()),
    load(scene) {
    baseline = null;
    data = scene;
    $('powerDraft').hidden = true;
    $('powerAdd').hidden = !data?.editor;
    save.disabled = true;
    $('powerSettings').hidden = !data;
    $('advancedMeasurements').hidden = !Object.keys(data?.report.detectors || {}).length;
    const elements = Object.values(data?.report.elements || {});
    const clipped = elements.filter(el => el.rays_clipped > 0).length;
    $('rayClipping').hidden = !elements.length;
    $('clipCount').textContent = clipped ? clipped+' affected' : 'None clipped';
    $('clipCount').className = clipped ? 'warn' : '';
    totals.replaceChildren();
    $('powerDistribution').hidden = true;
    $('powerBreakdown').replaceChildren();
    info.textContent = '';
    results.setAttribute('aria-busy','false');
    results.textContent = 'Trace unavailable';
    $('fieldHint').hidden = true;
    if (!data) return;
    planes = data.elements.filter(e => ['monitor','detector'].includes(e.type));
    options(ref,[['','Launched power'],...planes.map(e => [e.name,e.name])]);
    const twoWay = planes.some(e => e.type === 'monitor' && (e.entry?.direction || 'both') === 'both');
    $('powerCrossings').hidden = !twoWay;
    if (!twoWay) direction.value = 'both';
    const wave = data.sources.some(s => s.wave);
    model.options[1].disabled = !wave;
    if (!manual) model.value = wave && Object.values(data.report.detectors).some(d => d.wave?.port_power != null) ? 'field' : 'rays';
    if (wave) {
      $('fieldHint').hidden = false;
      $('fieldHint').textContent = 'Geometric power excludes interference. Coherent power uses one wave source and one crossing direction per plane.';
    }
    if (!wave) {
      model.value = 'rays';
      const lamp = data.sources.find(s => s.type === 'collimated');
      $('fieldHint').hidden = false;
      $('fieldHint').textContent = 'Coherent field needs a wave source. ' + (lamp
        ? 'Select '+lamp.name+' and enable diffraction in Properties. Use at least 200 rays.'
        : 'Use a Gaussian source or a collimated source with diffraction enabled.');
    }
    choices();
  }};
}

// Compare like quantities only. A field port and ray-counted power can differ
// even when no optic has moved. Ray locations always use geometric hits.
export function lengthLabel(mm) {
  if (!Number.isFinite(mm)) return '—';
  const micro = mm !== 0 && Math.abs(mm) < 1;
  return Number((micro ? 1000*mm : mm).toPrecision(4)) + (micro ? ' µm' : ' mm');
}

export function detectorMetrics(d, launched, saved, savedLaunch, num) {
  const power = d.wave?.port_power ?? d.power;
  const port = d.wave?.port_power != null;
  const dark = !power || (port && power <= d.power*1e-12);
  const comparable = saved && port === (saved.wave?.port_power != null);
  const basePower = comparable ? (saved.wave?.port_power ?? saved.power) : null;
  const baseLit = basePower && (!port || basePower > saved.power*1e-12);
  function change(value, base, format) {
    if (!Number.isFinite(value) || !Number.isFinite(base) || value === base) return '';
    const diff = value-base;
    return ' (' + (diff > 0 ? '+' : '−') + format(Math.abs(diff)) + ')';
  }
  const pct = launched > 0 ? 100*power/launched : null;
  const before = basePower != null && savedLaunch > 0 ? 100*basePower/savedLaunch : null;
  const digits = value => num(value,4);
  const throughput = pct == null ? '—' : digits(pct)+'%'+change(pct,before,v => digits(v)+' pp');
  const signal = (port ? 'Port power ' : 'Geometric power ')+digits(power)+change(power,basePower,digits);
  const rms = dark ? '' : 'RMS '+lengthLabel(d.rms_radius_mm)+change(d.rms_radius_mm,baseLit ? saved.rms_radius_mm : null,lengthLabel);
  const centroid = dark ? '' : 'Centroid ('+d.centroid_mm.map((v,i) =>
    lengthLabel(v)+change(v,baseLit ? saved.centroid_mm?.[i] : null,lengthLabel)).join(', ')+')';
  return {throughput,signal,rms,centroid,dark:dark ? (port ? 'Dark port' : 'No signal') : ''};
}

export function detectorPanel({$,h,num,select,drawSpot,trial=()=>false}) {
  const panel = $('readouts'), details = $('readingDetails');
  const labels = {throughput:'Throughput',rms:'RMS radius',signal:'Power',centroid:'Centroid'};
  const key = 'optomech.readouts.1';
  let visible = Object.keys(labels);
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (Array.isArray(saved) && saved.length && saved.every(id => Object.hasOwn(labels,id))) visible = saved;
  } catch { /* Storage is optional. */ }
  const choices = Object.entries(labels).map(([id,label]) => {
    const box = h('input',{type:'checkbox',value:id});
    box.checked = visible.includes(id);
    box.onchange = () => {
      visible = choices.filter(input => input.checked).map(input => input.value);
      applyChoices();
      try { localStorage.setItem(key,JSON.stringify(visible)); } catch {}
    };
    $('metricChoices').append(h('label',{},box,label));
    return box;
  });
  function applyChoices() {
    for (const box of choices) box.disabled = box.checked && visible.length === 1;
    for (const row of details.querySelectorAll('[data-metric]')) row.hidden = !visible.includes(row.dataset.metric);
  }
  applyChoices();
  function clear() {
    panel.hidden = true;
    details.replaceChildren();
  }
  function load(data, quality) {
    clear();
    for (const name of Object.keys(data.report.detectors)) {
      details.append(h('button',{'data-name':name,onclick:() => select({kind:'element',name})},
        h('canvas',{'aria-label':'Ray hits'}),h('span',{},h('b',{text:name}))));
    }
    panel.hidden = !details.childElementCount;
    render(data,quality);
  }
  let frame;
  function inspect(name) {
    const slot = $('liveElement');
    if (!slot || !frame || name !== slot.dataset.name) return;
    const {data,quality,readings} = frame;
    const saved = quality === 'saved';
    const old = data.report.elements[name];
    const stats = saved ? old : readings?.elements?.[name];
    const state = {saved:'Saved trace',full:trial() ? 'Trial · changes from saved' : 'Draft · changes from saved',quick:'Reduced preview',medium:'Reduced preview',
      pending:'Updating… Previous values',error:'Trace unavailable'};
    if (quality === 'pending') {
      slot.firstChild.textContent = state.pending;
      return;
    }
    slot.replaceChildren(h('div',{class:'meta',text:state[quality]}));
    if (stats) {
      const count = (key,label) => {
        const n = stats[key], diff = n-old?.[key];
        return label+' '+n+(diff && quality==='full' ? ' ('+(diff>0 ? '+' : '')+diff+')' : '');
      };
      slot.append(h('div',{text:count('rays_hit','Hits')+' · '+count('rays_clipped','Clipped')}));
    }
    const d = saved ? data.report.detectors[name] : readings?.detectors?.[name];
    if (d) {
      const launch = data.sources.reduce((sum,s)=>sum+s.power,0);
      const m = detectorMetrics(d,saved ? launch : readings.launched_power,saved ? null : data.report.detectors[name],launch,num);
      slot.append(h('div',{class:'meta',text:'All sources · '+[m.rms,m.centroid,m.dark].filter(Boolean).join(' · ')}));
      if (quality==='quick' || quality==='medium') slot.append(h('div',{text:m.signal}));
    }
  }
  function pending() {
    if (frame) frame.quality='pending';
    inspect($('liveElement')?.dataset.name);
    panel.dataset.quality = 'pending';
    $('readingState').textContent = 'Updating…';
  }
  function render(data,quality,readings) {
    frame = {data,quality,readings};
    inspect($('liveElement')?.dataset.name);
    panel.dataset.quality = quality;
    const state = {full:trial() ? 'Optimizer trial' : 'Live draft',quick:'Reduced preview',medium:'Reduced preview',pending:'Updating…',error:'Unavailable'};
    $('readingState').textContent = state[quality] || 'Saved trace';
    const saved = quality === 'saved';
    const detectors = saved ? data.report.detectors : readings?.detectors;
    const spots = saved ? data.spots : readings?.spots;
    const savedLaunch = data.sources.reduce((sum,s) => sum+s.power,0);
    const launched = saved ? savedLaunch : readings?.launched_power;
    for (const button of details.children) {
      const name = button.dataset.name, d = detectors?.[name];
      const el = data.elements.find(el => el.name === name);
      const [spot, summary] = button.children;
      const metrics = d && detectorMetrics(d,launched,saved ? null : data.report.detectors[name],savedLaunch,num);
      drawSpot(spot, metrics?.dark ? null : spots?.[name], (d?.diameter ?? el.diameter) / 2, el.outline, el.hole_radius);
      summary.replaceChildren(summary.firstChild);
      if (!metrics) {
        if (quality !== 'pending') summary.append(h('small',{text:'Preview unavailable'}));
        continue;
      }
      for (const id of Object.keys(labels)) {
        if (metrics[id]) summary.append(h('small',{'data-metric':id,text:metrics[id]}));
      }
      if (metrics.dark) summary.append(h('small',{text:metrics.dark}));
    }
    applyChoices();
  }
  return {load,render,pending,clear,inspect};
}
