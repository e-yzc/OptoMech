// Rows represent independent variables. A scene-defined group can also move as one.
const axes = {along_axis:'Along axis',x:'X',y:'Y',z:'Z',yaw_deg:'Yaw',pitch_deg:'Pitch',
  fast_axis_deg:'Fast axis',transmission_axis_deg:'Transmission axis',rotation_deg:'Rotation',
  adjust_yaw_deg:'Tip / yaw',adjust_pitch_deg:'Tilt / pitch',adjust_height_mm:'Post lift',adjust_post_deg:'Post rotation',
  adjust_x_mm:'Transverse',adjust_y_mm:'Vertical',adjust_axial_mm:'Axial',adjust_roll_deg:'Optic roll'};
const members = v => [v.of].flat();
const angle = key => key.endsWith('_deg');
// A configured variable always retains its own limits. New motions use the
// installed support's known absolute travel only for the relevant axis.
function newVariable(of,vary,stack) {
  const [min,max] = stack?.height_range_mm || [];
  if (vary === 'z' && stack?.reachable && min < max) return {of,vary,min,max};
  const tilt = stack?.adjust_range_deg;
  if (vary === 'pitch_deg' && tilt > 0) return {of,vary,min:-tilt,max:tilt};
  return {of,vary,range:angle(vary) ? 5 : 10};
}
const measure = name => name === 'rms_radius_mm' ? 'RMS radius (mm)' : String(name || '').replaceAll('_',' ');

export function optimizerPanel({$,h,num,setIssues,getJSON,locks,ready,draftEntries,apply,highlight,selectionNames}) {
  const form = $('optForm'), output = $('optResult'), run = $('optRun'), goal = $('optDetector');
  const fmt = value => Array.isArray(value) ? value.map(fmt).join(', ') : num(value) ?? '—';
  const line = (text, cls='') => h('div',{class:cls,text});
  const option = (value,text) => h('option',{value,text});
  let version, config, items, rows = [], running = false, resultDraft;
  const motion = $('optMotion');
  const installed = v => v.vary.startsWith('adjust_');
  let otherRows = [];
  motion.onchange = () => {
    [rows,otherRows] = [otherRows,rows];
    renderRows();
    update();
  };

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
    const item = items.find(e => e.name === of);
    const entry = item?.entry || {};
    return Object.keys(axes).filter(key => {
      if (key.startsWith('adjust_')) {
        const limits = item?.adjustment_limits?.[key];
        return limits && limits[0] < limits[1] && (motion.value === 'mount' || rows.some(v=>v.of===of && v.vary===key));
      }
      if (motion.value === 'mount') return false;
      return !angle(key) || (['yaw_deg','pitch_deg'].includes(key) ? entry.axis || 'yaw_deg' in entry || 'pitch_deg' in entry : key in entry);
    });
  }
  let selection = [];
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  function renderRows() {
    const targets = [...selection.filter(n => items.some(e => e.name === n)),
      ...rows.map(v=>v.of), ...(config?.variables || []).filter(v=>motion.value!=='mount' && Array.isArray(v.of)).map(v=>v.of)];
    const unique = targets.filter((of,i) => targets.findIndex(other=>same(other,of)) === i);
    const panel = $('optVars');
    panel.replaceChildren(...unique.map(of => {
      const label = [of].flat().join(' + '), locked = [of].flat().some(locks.isLocked);
      const boxes = choices(of).map(key => {
        const current = rows.find(v => same(v.of,of) && v.vary === key);
        const check = h('input',{type:'checkbox','aria-label':label+' '+axes[key]});
        check.checked = !!current;
        check.disabled = locked && !current;
        check.onchange = () => {
          if (check.checked) {
            const saved = config?.variables.find(v => same(v.of,of) && v.vary === key);
            const item = items.find(e=>e.name===of);
            const limits = item?.adjustment_limits?.[key];
            rows.push(saved ? structuredClone(saved) : limits
              ? {of,vary:key,min:limits[0],max:limits[1]} : newVariable(of,key,item?.stack));
          } else rows = rows.filter(v => v !== current);
          renderRows();
          update();
          [...panel.querySelectorAll('input')].find(el => el.ariaLabel === check.ariaLabel)?.focus({preventScroll:true});
        };
        return h('label',{},check,axes[key]);
      });
      return h('fieldset',{class:selection.includes(of)?'chosen':''},
        h('legend',{text:label+(locked?' · Locked':'')}),h('div',{class:'motions'},boxes.length ? boxes :
          line('No supported adjusters on this component.','meta')));
    }));
    if (!unique.length) panel.append(line('Select a movable component to begin.','meta'));
    $('optCount').textContent = rows.length ? rows.length+' active · preview only' : 'Tick a motion to begin';
    $('optBounds').replaceChildren(...rows.map(v => {
      const unit = angle(v.vary) ? '°' : 'mm', name = members(v).join(' + ')+' · '+axes[v.vary];
      const field = (key,title) => {
        const input = h('input',{type:'number',step:'any',required:'',value:v[key],
          'aria-label':name+' '+title,oninput:() => { v[key] = input.valueAsNumber; update(); }});
        return h('label',{},title,input);
      };
      return h('div',{class:'limit'},h('span',{text:name}),
        'range' in v ? field('range','± '+unit) : [field('min','Min '+unit),field('max','Max '+unit)]);
    }));
  }
  form.addEventListener('invalid',()=>{ $('optAdvanced').open = true; },true);
  function describe() {
    const goals = config?.targets || [config?.objective];
    $('optGoal').textContent = goal.value === 'scene' ?
      goals.map(t => [t.at,measure(t.measure)].join(' ')).join(', ') :
      goal.value ? '' :
        'Add a detector or define an optimize block in the scene.';
    update();
  }
  function reset() {
    $('optIterations').value = 40;
    goal.selectedIndex = 0;
    rows = config ? structuredClone(config.variables) : [];
    otherRows = [];
    motion.value = rows.length && rows.every(installed) ? 'mount' : 'layout';
    describe();
    renderRows();
  }
  $('optReset').onclick = reset;
  goal.onchange = describe;
  $('optIterations').oninput = update;
  function showSelection(names) {
    selection = [...names];
    if (items) renderRows();
  }

  function render(result, revert) {
    resultDraft = JSON.stringify(draftEntries());
    const {converged,valid,feasible,all_targets_met:met,variables} = result;
    output.replaceChildren(line(result.entries.length ? 'Previewing in draft' : valid === false || feasible === false ?
      'Placement rejected' : 'No changes to apply'));
    if (revert) {
      const actions = h('div',{class:'row'},
        h('button',{class:'btn primary',text:'Accept draft',onclick:()=>{
          actions.remove();
          output.firstChild.textContent = 'Accepted · Save to write changes';
        }}),
        h('button',{class:'btn',text:'Revert',onclick:()=>{
          if (!ready(version) || locks.blocked(names())) return;
          revert();
          update();
          output.append(line('Previous draft restored.'));
        }}));
      output.append(actions);
    }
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
      const revert = result.entries.length ? apply(result.entries) : null;
      render(result,revert);
    } catch (error) {
      if (version === base) {
        output.replaceChildren(line(error.message,'miss'));
        setIssues('Optimizer',[{text:error.message,error:true}]);
      }
    } finally {
      running = form.inert = false;
      run.disabled = !rows.length || !goal.value;
      if (version === base && output.offsetHeight) output.scrollIntoView({block:'nearest'});
    }
  };
  function load(data) {
    $('optTab').style.display = data.editor ? '' : 'none';
    if (!data.editor) { highlight([]); return; }
    if (version === data.version) return;
    const changed = !same(config,data.optimization);
    version = data.version;
    selection = selectionNames();
    config = data.optimization;
    items = [...data.elements,...data.sources].filter(e => e.entry && !e.entry.bundle && e.entry.position);
    const last = goal.value;
    goal.replaceChildren(...(config ? [option('scene','Scene targets')] : []),
      ...data.elements.filter(e=>['detector','monitor'].includes(e.type)).map(e=>option('det:'+e.name,'Minimize RMS radius · '+e.name)));
    if (!changed && (rows.length || otherRows.length) && [...rows,...otherRows].flatMap(members).every(name => items.some(e => e.name === name)) &&
        [...goal.options].some(o=>o.value===last)) {
      goal.value = last;
      describe();
      renderRows();
    } else reset();
  }
  load.selection = showSelection;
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
