// Preview a saved scene. The server retains the candidate until Apply or another edit.
export function optimizerPanel({$,h,num,getJSON,saveEdit,locks,ready}) {
  const form = $('optForm'), output = $('optResult'), run = $('optRun');
  const move = $('optMove'), detector = $('optDetector');
  let version, running = false;
  const fmt = value => Array.isArray(value) ? value.map(fmt).join(', ') : num(value) ?? '—';
  const measure = name => name === 'rms_radius_mm' ? 'RMS radius (mm)' : String(name || '').replaceAll('_',' ');
  const line = (text, cls='') => h('div',{class:cls,text});
  const saved = 'Save or reset your edits before optimizing the current scene.';
  function options(menu,items) {
    const last = menu.value;
    menu.replaceChildren(...items.map(({name}) => h('option',{value:name,text:name})));
    if (items.some(item => item.name === last)) menu.value = last;
  }
  function render(result,base) {
    const {converged,valid,feasible,all_targets_met:met,variables,token} = result;
    output.replaceChildren(line([converged ? 'Converged' : 'Did not converge',
      result.status === 'converged' ? '' : result.status?.replaceAll('_',' '),
      valid == null ? '' : valid ? 'Valid' : 'Invalid',feasible == null ? '' : feasible ? 'Feasible' : 'Infeasible',
      met == null ? '' : met ? 'Targets met' : 'Targets missed'].filter(Boolean).join(' ')));
    if (result.remounted) output.append(line('Automatic mounts changed after the search. Results include the new hardware.','meta'));
    if (result.reason) output.append(line(result.reason,'miss'));
    if (result.objective != null) output.append(line('Objective  '+fmt(result.initial_objective)+' → '+fmt(result.objective)));
    for (const t of result.targets || []) output.append(line(t.at+'  '+measure(t.measure)+'  '+fmt(t.start)+' → '+fmt(t.value)));
    for (const v of variables) output.append(line(v.of.join(', ')+'  '+v.vary.replaceAll('_',' ')+'  '+fmt(v.change ?? v.shift)+' '+
      (v.unit || (v.vary.endsWith('_deg') ? 'deg' : 'mm'))));
    const messages = [...(result.diagnostics || []),...(result.scene_diagnostics || [])];
    if (messages.length) output.append(h('details',{},h('summary',{text:'Diagnostics ('+messages.length+')'}),
      ...messages.map(text => line(text,'meta'))));
    if (!token) return output.append(line(valid === false || feasible === false ?
      'Cannot apply this placement.' : 'No changes to apply.','meta'));
    output.append(h('button',{class:'btn',type:'button',text:'Apply & save',onclick:async () => {
      if (!ready(base)) return output.replaceChildren(saved);
      if (locks.blocked(variables.flatMap(v => v.of))) return;
      await saveEdit({op:'optimize',token},base);
    }}));
  }
  form.oninput = () => output.replaceChildren();
  form.onsubmit = async event => {
    event.preventDefault();
    if (running) return;
    const base = version;
    if (!ready(base)) return output.replaceChildren(saved);
    const settings = {iterations:$('optIterations').valueAsNumber,move:move.value,
      detector:detector.value,vary:$('optVary').value,range:$('optRange').valueAsNumber};
    running = form.inert = run.disabled = true;
    output.replaceChildren('Optimizing saved scene…');
    try {
      const result = await getJSON('./api/optimize?version='+encodeURIComponent(base),{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
      if (version === base) render(result,base);
    } catch (error) {
      if (version === base) output.replaceChildren(line(error.message,'miss'));
    } finally { running = form.inert = run.disabled = false; }
  };
  return data => {
    $('optimizer').hidden = !data.editor;
    if (!data.editor || version === data.version) return;
    version = data.version;
    output.replaceChildren();
    const config = data.optimization;
    $('focusFields').hidden = !!config;
    for (const field of $('focusFields').querySelectorAll('select,input')) field.disabled = !!config;
    const elements = data.elements.filter(e => e.entry);
    options(move,elements);
    options(detector,elements.filter(e => e.type === 'detector'));
    const goals = config?.targets || [config?.objective];
    $('optGoal').textContent = config ? 'Scene optimization '+(Array.isArray(goals) ?
      goals.map(t => [t?.at,measure(t?.measure)].filter(Boolean).join(' ')).join(', ') : '') :
      detector.value ? 'Quick focus minimizes the RMS spot radius on the detector. Review the result before saving.' :
        'Add a detector for quick focus or define an optimize block in the scene.';
  };
}
