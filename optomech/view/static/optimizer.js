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

export function optimizerPanel({$,h,num,setIssues,getJSON,locks,ready,draftEntries,apply,trialChanged,highlight,selectionNames}) {
  const form = $('optForm'), output = $('optResult'), run = $('optRun'), goal = $('optDetector');
  const motion = $('optMotion'), clear = $('optClear');
  const fmt = value => Array.isArray(value) ? value.map(fmt).join(', ') : value == null ? '—' : num(value);
  const line = (text, cls='') => h('div',{class:cls,text});
  const option = (value,text) => h('option',{value,text});
  const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
  const installed = v => v.vary.startsWith('adjust_');
  const opened = new Set();
  let version, config, items, selection = [], rows = [], otherRows = [];
  let running = false, resultDraft, trial, keeping = false;

  function names() { return [...new Set(rows.flatMap(members))]; }
  function controls() {
    form.inert = running || !!trial;
    run.disabled = form.inert || !rows.length || !goal.value;
    clear.disabled = form.inert || !rows.length;
  }
  function update() {
    if (trial) return;
    resultDraft = undefined;
    setIssues('Optimizer',[]);
    output.replaceChildren();
    controls();
    highlight(names());
  }
  motion.onchange = () => {
    [rows,otherRows] = [otherRows,rows];
    renderRows();
    update();
  };
  clear.onclick = () => {
    rows = [];
    opened.clear();
    renderRows();
    update();
  };
  function choices(of) {
    if (Array.isArray(of)) return ['x','y','z'];
    const item = items.find(e => e.name === of);
    const entry = item?.entry || {};
    const keys = Object.keys(axes).filter(key => {
      if (key.startsWith('adjust_')) {
        const limits = item?.adjustment_limits?.[key];
        return limits && limits[0] < limits[1] && motion.value === 'mount';
      }
      if (motion.value === 'mount') return false;
      return !angle(key) || (['yaw_deg','pitch_deg'].includes(key) ? entry.axis || 'yaw_deg' in entry || 'pitch_deg' in entry : key in entry);
    });
    // Scene variables can mix assembly and mount motions. Never hide a checked
    // motion just because it isn't offered for new variables in this mode.
    return [...new Set([...keys,...rows.filter(v=>v.of===of).map(v=>v.vary)])];
  }

  function limitsFor(of,label,active) {
    const id = JSON.stringify(of);
    const details = h('details',{class:'optLimits'},h('summary',{text:'Limits','aria-label':'Limits for '+label}));
    details.open = opened.has(id);
    details.ontoggle = () => {
      if (!details.isConnected) return;
      if (details.open) opened.add(id); else opened.delete(id);
    };
    for (const v of active) {
      const unit = angle(v.vary) ? '°' : 'mm', name = label+' · '+axes[v.vary];
      const field = (key,title) => {
        const input = h('input',{type:'number',step:'any',required:'',value:v[key],
          'aria-label':name+' '+title,oninput:() => { v[key] = input.valueAsNumber; update(); }});
        return h('label',{},title,input);
      };
      details.append(h('div',{class:'limit'},h('span',{text:axes[v.vary]}),
        'range' in v ? field('range','± '+unit) : [field('min','Min '+unit),field('max','Max '+unit)]));
    }
    return details;
  }

  function variableRow(of,chosen) {
    const label = [of].flat().join(' + '), locked = [of].flat().some(locks.isLocked);
    const active = rows.filter(v => same(v.of,of));
    const boxes = choices(of).map(key => {
      const current = active.find(v => v.vary === key);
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
        [...$('optVars').querySelectorAll('input')].find(el => el.ariaLabel === check.ariaLabel)?.focus({preventScroll:true});
      };
      return h('label',{},check,axes[key]);
    });
    return h('fieldset',{class:chosen?'chosen':''},
      h('legend',{text:label+(locked?' · Locked':'')}),h('div',{class:'motions'},boxes.length ? boxes :
        line('No supported adjusters on this component.','meta')),
      active.length ? limitsFor(of,label,active) : null);
  }

  function renderRows() {
    const selected = selection.filter(n => items.some(e => e.name === n));
    const remaining = rows.map(v=>v.of).filter((of,i,a) => !selected.includes(of) && a.findIndex(o=>same(o,of)) === i);
    const groups = (config?.variables || []).map(v=>v.of).filter((of,i,a) =>
      motion.value!=='mount' && Array.isArray(of) && !remaining.some(o=>same(o,of)) && a.findIndex(o=>same(o,of)) === i);
    const lines = [];
    function section(label,targets,chosen=false) {
      if (targets.length) lines.push(line(label,'optSection'),...targets.map(of=>variableRow(of,chosen)));
    }
    section('Selected',selected,true);
    section('Also active',remaining);
    section('Scene groups',groups);
    if (!lines.length) lines.push(line('Select components, then tick the motions to optimize.','meta'));
    if (otherRows.length) lines.unshift(line(otherRows.length+' inactive in '+
      (motion.value === 'layout' ? 'Adjust mounts' : 'Move assemblies')+'.','meta'));
    if (rows.some(installed) && motion.value === 'layout')
      lines.unshift(line('This scene includes mount adjustments with assembly motions.','meta'));
    $('optVars').replaceChildren(...lines);
    $('optCount').textContent = rows.length ? rows.length+' active · preview only' : 'Tick a motion to begin';
  }

  form.addEventListener('invalid',e=>{
    const section = e.target.closest('details');
    if (section) section.open = true;
  },true);
  function describe() {
    const goals = config?.targets || [config?.objective];
    goal.title = goal.selectedOptions?.[0]?.textContent || '';
    $('optGoal').textContent = goal.value === 'scene' ?
      goals.map(t => [t.at,measure(t.measure)].join(' ')).join(', ') :
      goal.value ? '' : 'Add a detector or define an optimize block in the scene.';
    update();
  }
  function reset() {
    $('optIterations').value = 40;
    goal.selectedIndex = 0;
    rows = config ? structuredClone(config.variables) : [];
    otherRows = [];
    opened.clear();
    motion.value = rows.length && rows.every(installed) ? 'mount' : 'layout';
    describe();
    renderRows();
  }
  $('optReset').onclick = reset;
  goal.onchange = describe;
  $('optIterations').oninput = update;

  // A trial overlays the preview only. Editing the original draft invalidates
  // the trial, never the user's edit. Keep commits it as one undoable draft.
  function releaseTrial() {
    trial = null;
    controls();
    trialChanged(null);
  }
  function discard(message) {
    releaseTrial();
    update();
    if (message) output.replaceChildren(line(message,'meta'));
  }
  function keep() {
    if (!trial || keeping) return;
    if (!ready(version) || locks.blocked(names())) {
      trial.message.textContent = 'Finish editing and unlock the active components to keep this trial.';
      return;
    }
    if (draftChanged()) return;
    keeping = true;
    try {
      apply(trial.entries);
      trial.actions.replaceChildren(line('Kept in draft · Save to write changes','meta'));
      releaseTrial();
      resultDraft = JSON.stringify(draftEntries());
    } finally { keeping = false; }
  }
  function draftChanged() {
    if (keeping || !resultDraft) return false;
    try {
      if (resultDraft === JSON.stringify(draftEntries())) return false;
    } catch { /* Incomplete fields also invalidate results. */ }
    resultDraft = undefined;
    if (trial) discard('Trial discarded because the draft changed.');
    else output.replaceChildren();
    return true;
  }

  function render(result) {
    resultDraft = JSON.stringify(draftEntries());
    const {converged,valid,feasible,all_targets_met:met,variables,targets=[]} = result;
    const rejected = valid === false || feasible === false;
    const actions = h('div',{class:'trialActions'});
    const header = h('div',{class:'optSummary'},actions);
    output.replaceChildren(header);
    if (!rejected && result.entries.length) {
      const message = line('Trial preview');
      actions.append(message,h('button',{class:'btn primary',text:'Keep changes',onclick:keep}),
        h('button',{class:'btn',text:'Discard',onclick:()=>discard()}));
      trial = {entries:result.entries,message,actions};
      trialChanged(trial.entries);
    } else actions.append(line(rejected ? 'Placement rejected' : 'No changes to apply'));
    const metrics = [];
    if (result.objective != null) metrics.push('Objective  '+fmt(result.initial_objective)+' → '+fmt(result.objective));
    for (const t of targets) metrics.push(t.at+'  '+measure(t.measure)+'  '+fmt(t.start)+' → '+fmt(t.value));
    if (metrics.length) header.append(line(metrics[0],'optMetric'));
    const status = (value,yes,no) => value == null ? null : h('span',{class:value?'ok':'miss',text:value?yes:no});
    header.append(h('div',{class:'optStatus'},
      status(valid,'Valid','Invalid'),status(feasible,'Feasible','Infeasible'),
      status(converged,'Converged','Did not converge'),status(met,'Targets met','Targets missed')));
    if (metrics.length > 1) output.append(...metrics.slice(1).map(text=>line(text,'optMetric')));
    if (result.status && result.status !== 'converged') output.append(line(result.status.replaceAll('_',' '),'meta'));
    if (result.remounted) output.append(line('Results include the updated automatic mounts.','meta'));
    if (result.reason) output.append(line(result.reason,'miss'));
    if (variables.length) output.append(h('details',{},h('summary',{text:'Motion changes ('+variables.length+')'}),
      ...variables.map(v=>line(members(v).join(', ')+'  '+axes[v.vary]+'  '+fmt(v.change ?? v.shift)+' '+
        (v.unit || (angle(v.vary) ? 'deg' : 'mm'))))));
    const messages = [...(result.diagnostics || []),...(result.scene_diagnostics || [])];
    const issues = messages.map(text => ({text}));
    if (result.reason || rejected) issues.unshift({text:result.reason || 'Placement rejected',error:rejected});
    setIssues('Optimizer',issues);
    if (messages.length) output.append(h('details',{},h('summary',{text:'Diagnostics ('+messages.length+')'}),
      ...messages.map(text => line(text,'meta'))));
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (running || trial || !rows.length || !goal.value) return;
    const base = version;
    if (!ready(base)) return output.replaceChildren('Finish the current edit before optimizing.');
    if (locks.blocked(names())) return output.replaceChildren('Unlock the chosen components first.');
    running = true;
    controls();
    output.replaceChildren('Optimizing the current draft…');
    try {
      const entries = draftEntries();
      const settings = {iterations:$('optIterations').valueAsNumber,variables:rows,entries,
        quick:goal.value !== 'scene',detector:goal.value.slice(4)};
      const result = await getJSON('./api/optimize?version='+encodeURIComponent(base),{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(settings)});
      if (version !== base) return;
      if (!ready(base) || locks.blocked(names()) || !same(entries,draftEntries())) {
        return output.replaceChildren('The draft changed during optimization. Run again to use the latest edits.');
      }
      render(result);
    } catch (error) {
      if (version === base) {
        if (trial) releaseTrial();
        output.replaceChildren(line(error.message,'miss'));
        setIssues('Optimizer',[{text:error.message,error:true}]);
      }
    } finally {
      running = false;
      controls();
      if (version === base && output.offsetHeight) output.scrollIntoView({block:'start'});
    }
  };
  function load(data) {
    $('optTab').style.display = data.editor ? '' : 'none';
    if (trial && (!data.editor || version !== data.version)) releaseTrial();
    if (!data.editor) { highlight([]); return; }
    if (version === data.version) return;
    const changed = !same(config,data.optimization);
    version = data.version;
    selection = selectionNames();
    config = data.optimization;
    items = [...data.elements,...data.sources].filter(e => e.entry && !e.entry.bundle && e.entry.position);
    const last = goal.value;
    goal.replaceChildren(...(config ? [option('scene','Scene targets')] : []),
      ...data.elements.filter(e=>['detector','monitor'].includes(e.type)).map(e=>option('det:'+e.name,e.name+' · Minimize RMS radius')));
    if (!changed && [...rows,...otherRows].flatMap(members).every(name => items.some(e => e.name === name)) &&
        [...goal.options].some(o=>o.value===last)) {
      goal.value = last;
      describe();
      renderRows();
    } else reset();
  }
  load.selection = names => {
    selection = [...names];
    if (items) renderRows();
  };
  load.useGoal = name => {
    const value = 'det:'+name;
    if (trial || running || ![...goal.options].some(o=>o.value===value)) return false;
    goal.value = value;
    describe();
    return true;
  };
  load.pending = () => !!trial;
  load.draftChanged = draftChanged;
  return load;
}
