// Rows represent independent variables. A scene-defined group can also move as one.
const axes = {along_axis:'Along axis',x:'X',y:'Y',z:'Z',yaw_deg:'Yaw',pitch_deg:'Pitch',
  fast_axis_deg:'Fast axis',transmission_axis_deg:'Transmission axis',rotation_deg:'Rotation'};
const members = v => [v.of].flat();
const angle = key => key.endsWith('_deg');
const measure = name => name === 'rms_radius_mm' ? 'RMS radius (mm)' : String(name || '').replaceAll('_',' ');

export function optimizerPanel({$,h,num,setIssues,getJSON,locks,ready,draftEntries,apply,highlight}) {
  const form = $('optForm'), output = $('optResult'), run = $('optRun'), goal = $('optDetector');
  const fmt = value => Array.isArray(value) ? value.map(fmt).join(', ') : num(value) ?? '—';
  const line = (text, cls='') => h('div',{class:cls,text});
  const option = (value,text) => h('option',{value,text});
  let version, config, items, rows = [], running = false, resultDraft;

  function names() { return [...new Set(rows.flatMap(members))]; }
  function update() {
    resultDraft = undefined;
    setIssues('Optimizer',[]);
    output.replaceChildren();
    run.disabled = running || !rows.length || !goal.value;
    highlight(names());
  }
  function choices(of) {
    if (Array.isArray(of)) return ['x','y','z'];
    const entry = items.find(e => e.name === of)?.entry || {};
    return Object.keys(axes).filter(key => !angle(key) ||
      (['yaw_deg','pitch_deg'].includes(key) ? entry.axis || 'yaw_deg' in entry || 'pitch_deg' in entry : key in entry));
  }
  function renderRows() {
    const groups = (config?.variables || []).filter(v => Array.isArray(v.of)).map(v => v.of);
    const targets = [...items.map(e => e.name),...groups];
    $('optVars').replaceChildren(...rows.map((v,i) => {
      const who = h('select',{'aria-label':'Component '+(i+1)},targets.map((of,j) => option(j,[of].flat().join(' + '))));
      who.selectedIndex = targets.findIndex(t => JSON.stringify(t) === JSON.stringify(v.of));
      const dof = h('select',{'aria-label':'Degree of freedom '+(i+1)},choices(v.of).map(k=>option(k,axes[k])));
      dof.value = v.vary;
      const field = (key,title) => {
        const input = h('input',{type:'number',step:'any',required:'',value:v[key],
          'aria-label':title+' '+(i+1),oninput:() => { v[key] = input.valueAsNumber; update(); }});
        return h('label',{},title,input);
      };
      function change(of,key) {
        rows[i] = {of,vary:key,range:angle(key) === angle(v.vary) && v.range ? v.range : angle(key) ? 5 : 10};
        renderRows();
      }
      who.onchange = () => {
        const of = targets[who.selectedIndex], keys = choices(of);
        change(of, keys.includes(v.vary) ? v.vary : keys[0]);
      };
      dof.onchange = () => change(v.of,dof.value);
      const unit = angle(v.vary) ? '°' : 'mm';
      return h('div',{class:'variable'+('range' in v ? '' : ' bounded')},
        h('label',{},'Component',who),h('label',{},'Motion',dof),
        'range' in v ? field('range','± '+unit) : [field('min','Min '+unit),field('max','Max '+unit)],
        h('button',{type:'button',text:'×','aria-label':'Remove variable '+(i+1),
          onclick:() => { rows.splice(i,1); renderRows(); }}));
    }));
    $('optAdd').disabled = !items.length;
    update();
  }
  function describe() {
    const goals = config?.targets || [config?.objective];
    $('optGoal').textContent = goal.value === 'scene' ?
      goals.map(t => [t.at,measure(t.measure)].join(' ')).join(', ') :
      goal.value ? 'Minimize geometric RMS spot radius. Yaw turns about Z. Pitch tilts toward +Z.' :
        'Add a detector or define an optimize block in the scene.';
    update();
  }
  function reset() {
    $('optIterations').value = 40;
    goal.selectedIndex = 0;
    rows = config ? structuredClone(config.variables) : items.length ? [{of:items[0].name,vary:'along_axis',range:10}] : [];
    describe();
    renderRows();
  }
  $('optReset').onclick = reset;
  goal.onchange = describe;
  $('optIterations').oninput = update;
  $('optAdd').onclick = () => {
    const of = items.find(e => !names().includes(e.name))?.name ?? items[0].name;
    const vary = choices(of).find(k => !rows.some(v => members(v).includes(of) && v.vary === k)) || 'x';
    rows.push({of,vary,range:angle(vary) ? 5 : 10});
    renderRows();
    $('optVars').lastChild.querySelector('select').focus();
  };

  function render(result) {
    resultDraft = JSON.stringify(draftEntries());
    const {converged,valid,feasible,all_targets_met:met,variables} = result;
    output.replaceChildren(line(result.entries.length ? 'Applied to draft' : valid === false || feasible === false ?
      'Placement rejected' : 'No changes to apply'));
    output.append(line([converged ? 'Converged' : 'Did not converge',
      result.status === 'converged' ? '' : result.status?.replaceAll('_',' '),
      valid == null ? '' : valid ? 'Valid' : 'Invalid',feasible == null ? '' : feasible ? 'Feasible' : 'Infeasible',
      met == null ? '' : met ? 'Targets met' : 'Targets missed'].filter(Boolean).join(' '),'meta'));
    if (result.remounted) output.append(line('Results include the updated automatic mounts.','meta'));
    if (result.reason) output.append(line(result.reason,'miss'));
    if (result.objective != null) output.append(line('Objective  '+fmt(result.initial_objective)+' → '+fmt(result.objective)));
    for (const t of result.targets || []) output.append(line(t.at+'  '+measure(t.measure)+'  '+fmt(t.start)+' → '+fmt(t.value)));
    for (const v of variables) output.append(line(v.of.join(', ')+'  '+axes[v.vary]+'  '+fmt(v.change ?? v.shift)+' '+
      (v.unit || (angle(v.vary) ? 'deg' : 'mm'))));
    const messages = [...(result.diagnostics || []),...(result.scene_diagnostics || [])];
    const issues = messages.map(text => ({text}));
    if (result.reason || valid === false || feasible === false) {
      issues.unshift({text:result.reason || 'Placement rejected',error:valid === false || feasible === false});
    }
    setIssues('Optimizer',issues);
    if (messages.length) output.append(h('details',{},h('summary',{text:'Diagnostics ('+messages.length+')'}),
      ...messages.map(text => line(text,'meta'))));
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (running) return;
    const base = version;
    if (!ready(base)) return output.replaceChildren('Finish the current edit before optimizing.');
    if (locks.blocked(names())) return output.replaceChildren('Unlock the chosen components first.');
    running = form.inert = run.disabled = true;
    output.replaceChildren('Optimizing the current draft…');
    try {
      const entries = draftEntries();
      const settings = {iterations:$('optIterations').valueAsNumber,variables:rows,entries,
        quick:goal.value !== 'scene',detector:goal.value.slice(4)};
      const result = await getJSON('./api/optimize?version='+encodeURIComponent(base),{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
      if (version !== base) return;
      if (!ready(base) || locks.blocked(names()) || JSON.stringify(entries) !== JSON.stringify(draftEntries())) {
        return output.replaceChildren('The draft changed during optimization. Run again to use the latest edits.');
      }
      if (result.entries.length) apply(result.entries);
      render(result);
    } catch (error) {
      if (version === base) {
        output.replaceChildren(line(error.message,'miss'));
        setIssues('Optimizer',[{text:error.message,error:true}]);
      }
    } finally { running = form.inert = false; run.disabled = !rows.length || !goal.value; }
  };
  function load(data) {
    $('optTab').style.display = data.editor ? '' : 'none';
    if (!data.editor) { highlight([]); return; }
    if (version === data.version) return;
    version = data.version;
    config = data.optimization;
    items = [...data.elements,...data.sources].filter(e => e.entry && !e.entry.bundle && e.entry.position);
    const last = goal.value;
    goal.replaceChildren(...(config ? [option('scene','Scene targets')] : []),
      ...data.elements.filter(e=>e.type==='detector').map(e=>option('det:'+e.name,'Focus on '+e.name)));
    if (rows.length && names().every(name => items.some(e => e.name === name)) &&
        [...goal.options].some(o=>o.value===last)) {
      goal.value = last;
      describe();
      renderRows();
    } else reset();
  }
  load.draftChanged = () => {
    if (!resultDraft) return;
    try {
      if (resultDraft === JSON.stringify(draftEntries())) return;
    } catch { /* An incomplete number also invalidates the displayed results. */ }
    resultDraft = undefined;
    output.replaceChildren();
  };
  return load;
}
