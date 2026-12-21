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

export function analysisPanel({$,h,num,refresh,openProfile,select}) {
  const source = $('powerSource'), ref = $('powerRef'), model = $('powerModel'), direction = $('powerDirection');
  const results = $('powerResults'), totals = $('powerTotals'), info = $('powerInfo'), save = $('exportPower');
  let data, planes;
  function options(menu, choices) {
    const old = menu.value;
    menu.replaceChildren(...choices.map(([value,text]) => h('option',{value,text})));
    if (choices.some(([value]) => value === old)) menu.value = old;
  }
  const fmt = value => value == null ? '—' : num(value,5);
  function card(row) {
    const el = planes.find(e => e.name === row.name);
    const inspect = h('button',{class:'plane',text:row.name,title:'Open properties',
      onclick:() => select({kind:'element',name:row.name})});
    const profile = h('button',{class:'btn',text:'Beam profile',
      onclick:() => openProfile(el,{source:source.value,model:model.value,direction:row.direction})});
    const ratio = row.throughput;
    const loss = ratio === 0 ? '∞ dB' : row.loss_db == null ? '—' : fmt(row.loss_db)+' dB';
    return h('div',{class:'card'},
      h('div',{class:'row'},inspect,h('strong',{text:ratio == null ? '—' : fmt(100*ratio)+'%'})),
      h('div',{class:'meta',text:[row.type,row.direction,row.name === ref.value ? 'reference' : ''].filter(Boolean).join(' · ')}),
      h('div',{class:'meter'},h('div',{style:'width:'+Math.min(100,100*ratio)+'%'})),
      h('div',{class:'row'},h('div',{},h('div',{text:'Power '+fmt(row.power)}),
        h('div',{class:'meta',text:'Loss '+loss})),profile),
      row.message ? h('p',{class:'meta',text:row.message}) : null);
  }
  function choices() {
    if (!data) return;
    const field = model.value === 'field';
    options(source,[...(field ? [] : [['','All sources']]), ...data.sources.filter(s => !field || s.wave)
      .map(s => [s.name,s.name+' · '+s.wavelength_nm+' nm'])]);
    totals.replaceChildren();
    info.textContent = '';
    save.disabled = true;
    if (!planes.length) {
      results.textContent = data.editor ? 'Add a monitor to measure power anywhere along a beam.' : 'No monitors or detectors in this trace.';
      return;
    }
    results.textContent = 'Measuring…';
  }
  function query() {
    if (!data || !planes.length || !$('tab-analysis').classList.contains('on')) return null;
    return {source:source.value,reference:ref.value,model:model.value,direction:direction.value};
  }
  function receive(report,draft,waiting) {
    totals.replaceChildren();
    $('powerDraft').hidden = !draft && !waiting;
    $('powerDraft').textContent = waiting ? 'Updating…' : 'Live draft · Unsaved';
    if (report.error) {
      results.textContent = report.error;
      save.disabled = true;
      return;
    }
    const field = model.value === 'field';
    const line = (label,value) => h('div',{class:'row'},h('span',{class:'meta',text:label}),h('b',{text:fmt(value)}));
    totals.append(line('Launched power',report.launched_power));
    if (ref.value) totals.append(line('Reference power',report.reference_power));
    if (!report.reference_power) totals.append(h('p',{class:'diag',text:'No reference signal. Choose another reference to calculate throughput.'}));
    results.replaceChildren(...report.rows.map(card));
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
    $('powerDraft').textContent = 'Updating…';
  }
  $('powerAdd').onclick = () => $('addMonitor').click();
  for (const menu of [source,ref,model,direction]) menu.onchange = () => { choices(); refresh(); };
  return {query, receive, pending, load(scene) {
    data = scene;
    $('powerDraft').hidden = true;
    $('powerAdd').hidden = !data?.editor;
    save.disabled = true;
    $('powerFilters').hidden = !data;
    totals.replaceChildren();
    info.textContent = '';
    results.textContent = 'Trace unavailable';
    if (!data) return;
    planes = data.elements.filter(e => ['monitor','detector'].includes(e.type));
    options(ref,[['','Launched power'],...planes.map(e => [e.name,e.name])]);
    const twoWay = planes.some(e => e.type === 'monitor' && (e.entry?.direction || 'both') === 'both');
    $('powerCrossings').hidden = !twoWay;
    if (!twoWay) direction.value = 'both';
    const wave = data.sources.some(s => s.wave);
    model.options[1].disabled = !wave;
    if (!wave) model.value = 'rays';
    choices();
  }};
}
