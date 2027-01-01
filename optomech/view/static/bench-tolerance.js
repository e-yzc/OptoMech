// Read-only native studies on a saved, version-pinned bench.
export function benchTolerance({$,h,getJSON,ready}) {
  let version;
  return data => {
    $('benchTolTab').style.display = data.editor ? '' : 'none';
    if (!data.editor || version === data.version) return;
    const base = version = data.version;
    const output = h('div',{role:'status'});
    const fields = {};
    function field(name,label,values) {
      const control = Array.isArray(values)
        ? h('select',{name},values.map(([value,text])=>h('option',{value,text})))
        : h('input',{name,type:'number',step:'any',value:values,required:''});
      fields[name] = control;
      return h('label',{},label,control);
    }
    const group = (...items) => h('div',{class:'tolRow'},items);
    const detectors = data.elements.filter(el=>el.type==='detector').map(el=>[el.name,el.name]);
    const {thermal:hasThermal, saved:hasSaved} = data.benchStudies || {};
    const quick = group(field('target','Detector',detectors),
      field('axis','World shift',['x','y','z'].map(k=>[k,k.toUpperCase()])),
      field('halfWidth','± shift (mm)',0.05),field('limit','Max centroid shift (mm)',0.1),
      field('support','Environment',hasThermal ? [['','Saved temperatures']] : [['','No thermal model'],['aluminum_6061_t6','Al 6061-T6 support'],
        ['invar_36','Invar 36 support'],['stainless_304','304 stainless support']]));
    const thermal = group(field('length','Support (mm)',100),field('cold','Cold (°C)',-40),
      field('reference','Reference (°C)',20),field('hot','Hot (°C)',25),
      h('small',{text:'Support extends from a fixed datum along the positive shift axis. Built-in material ranges apply.'}));
    const mc = group(field('samples','Trials',100),field('seed','Seed',73));
    const run = h('button',{class:'btn',type:'submit',text:'Run study'});
    const controls = group(field('mode','Errors',[['saved',hasSaved?'Saved YAML study':'No saved study'],['detector','Detector shift']]),
      field('method','Method',[['sensitivity','Sensitivity'],['monte_carlo','Monte Carlo']]),run);
    if (!hasSaved) {
      fields.mode.value = 'detector';
      fields.mode.options[0].disabled = true;
    }
    const form = h('form',{},controls,output,mc,quick,thermal,
      h('small',{text:'Saved geometry and source rays. Fixed alignment. Panel settings reset on scene changes.'}));
    $('tab-tolerance').replaceChildren(form);
    function update() {
      output.replaceChildren();
      quick.hidden = fields.mode.value !== 'detector';
      thermal.hidden = quick.hidden || !fields.support.value;
      mc.hidden = fields.method.value !== 'monte_carlo';
      for (const group of [quick,thermal,mc])
        for (const el of group.querySelectorAll('input,select')) el.disabled = group.hidden;
      run.disabled = !quick.hidden && !detectors.length;
      if (run.disabled) output.textContent = 'Add a detector to study its displacement.';
      else if (!hasSaved) output.textContent = 'No saved study. Run a temporary detector shift below.';
      else if (quick.hidden) output.textContent = hasThermal ? 'Uses the saved thermal model and error limits.' : 'Saved errors at reference conditions only.';
    }
    form.oninput = update;
    update();
    form.onsubmit = async event => {
      event.preventDefault();
      if (!ready(base)) {
        output.textContent = 'Save or discard bench edits and close any trial before running.';
        return;
      }
      const request = {};
      for (const [key,input] of Object.entries(fields)) {
        if (!input.disabled) request[key] = input.type === 'number' ? input.valueAsNumber : input.value;
      }
      form.inert = true;
      $('tab-tolerance').scrollTop = 0;
      output.textContent = 'Tracing tolerance study…';
      try {
        const result = await getJSON('./api/tolerance?version='+encodeURIComponent(base),{
          method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
        if (!ready(base)) {
          output.textContent = 'Bench changed during study. Run again.';
          return;
        }
        const celsius = k => Number((k-273.15).toFixed(3))+' °C';
        const random = request.method === 'monte_carlo';
        const row = (name,temp,n) => h('tr',{},h('td',{text:name}),h('td',{text:temp}),
          h('td',{text:n+' / '+result.samples}),
          h('td',{class:n<result.samples?'tolMiss':'',text:random?(100*n/result.samples).toFixed(1)+'%':result.samples-n}));
        const table = h('table',{},h('thead',{},h('tr',{},['Condition','Temperature',random?'Passed':'Extremes passed',
          random?'Yield':'Failed'].map(text=>h('th',{text})))),
          h('tbody',{},row(result.cases.length?'All conditions':'As saved','—',result.passed),
            result.cases.map(c=>row(c.name,celsius(c.temperature_k),c.passed))));
        const details = h('details',{},h('summary',{text:'Errors and requirement failures'}),
          result.errors.map(e=>h('div',{text:e.name+'   '+(e.half_width!=null?'± '+e.half_width:'σ '+e.sigma)+' '+e.unit})),
          result.requirements.map(r=>h('div',{class:r.failures?'tolMiss':'',text:[r.case,r.at,
            r.measure.replaceAll('_',' '),r.max!=null?'≤ '+r.max:'≥ '+r.min,r.failures+' failed'].filter(Boolean).join(' / ')})));
        output.replaceChildren(table,h('div',{text:(result.cases.length?'Reference '+celsius(result.reference)+' / ':'')+
          'Zero-error assembly '+(result.nominal?'passed':'failed')}),details);
      } catch (e) {
        output.textContent = 'Study unavailable. '+e.message;
      } finally { form.inert = false; }
    };
  };
}
