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

// Plot only measured points. The line follows improvements, while the
// final independent trace gets its own marker, including after rounding.
function progressPlot(h, fmt, result) {
  const {history,accepted,rejected,sampled} = result.search;
  const count = n => n.toLocaleString('en-US');
  const label = result.merit ? 'Merit' : 'Objective';
  const points = history.filter(p=>Number.isFinite(p.value));
  const chart = h('section',{class:'optTrend'},
    h('div',{class:'optLegend'}, h('strong',{text:label+' history'}),
      h('span',{text:count(result.rays_traced)+' rays traced'})));
  const stats = h('div',{class:'optCounts'},
    h('span',{text:result.iterations+' iterations'}),
    h('span',{class:'optImproved',text:accepted+(result.merit?' accepted':' improvements')}),
    h('span',{text:rejected+(result.merit?' rejected':' other trials')}));
  if (!points.length) {
    chart.append(stats);
    return chart;
  }
  const values = points.map(p=>p.value);
  const hi = Math.max(...values), lo = Math.min(...values);
  const log = lo > 0 && hi/lo > 100;
  const scale = log ? Math.log10 : x=>x;
  const range = scale(hi)-scale(lo);
  const first = history[0].rays, last = history.at(-1).rays;
  const x = p => 2 + 96*(p.rays-first)/(last-first || 1);
  const y = p => range ? 7 + 86*(scale(hi)-scale(p.value))/range : 50;
  const svg = (tag,attrs) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
    return node;
  };
  const plot = svg('svg',{'aria-hidden':true,width:'100%',height:'100%'});
  const line = (x1,y1,x2,y2,cls) => svg('line',{x1:x1+'%',y1:y1+'%',x2:x2+'%',y2:y2+'%',class:cls});
  for (const row of [7,50,93]) plot.append(line(0,row,100,row,'grid'));
  let previous;
  for (const p of points) {
    if (p.kind === 'rejected') continue;
    if (previous) plot.append(line(x(previous),y(previous),x(p),y(p),p.kind==='verification'?'check':'path'));
    previous = p;
  }
  for (const p of points) plot.append(svg('circle',{cx:x(p)+'%',cy:y(p)+'%',
    r:p.kind==='verification'?4:p.kind==='rejected'?2:3,class:p.kind}));
  const cursor = line(0,0,0,100,'cursor');
  plot.append(cursor);
  const readout = h('div',{class:'optReadout'});
  const canvas = h('div',{class:'optPlot',role:'slider',tabindex:0,'aria-label':label+' history',
    'aria-valuemin':0,'aria-valuemax':history.length-1},plot);
  let selected;
  function select(i) {
    selected = Math.max(0,Math.min(i,history.length-1));
    const p = history[selected];
    const title = p.kind==='verification' ? 'Final check' : p.kind==='start' ? 'Start' :
      'Trial '+p.trial+' · '+(result.merit ? p.kind : p.kind==='accepted'?'improved':'no gain');
    const text = title+' · '+count(p.rays)+' rays · '+fmt(p.value)+(p.value==null?' · invalid':p.feasible===false?' · limits missed':'');
    readout.textContent = text;
    canvas.setAttribute('aria-valuenow',selected);
    canvas.setAttribute('aria-valuetext',text);
    for (const attr of ['x1','x2']) cursor.setAttribute(attr,x(p)+'%');
  }
  canvas.onpointermove = canvas.onpointerdown = e => {
    const rect = canvas.getBoundingClientRect(), pos = 100*(e.clientX-rect.left)/rect.width;
    let nearest = 0;
    history.forEach((p,i)=>{if (Math.abs(x(p)-pos)<=Math.abs(x(history[nearest])-pos)) nearest=i;});
    select(nearest);
  };
  canvas.onkeydown = e => {
    const i = {ArrowLeft:selected-1,ArrowDown:selected-1,ArrowRight:selected+1,ArrowUp:selected+1,
      Home:0,End:history.length-1}[e.key];
    if (i !== undefined) {e.preventDefault();select(i);}
  };
  select(history.length-1);
  chart.append(h('div',{class:'optGraph'},
    h('div',{class:'optTicks'},h('span',{text:fmt(hi)}),h('span',{text:log?'log':''}),h('span',{text:fmt(lo)})),
    canvas,h('div',{class:'optEnds'},h('span',{text:count(first)}),h('span',{text:count(last)}))),
    readout,stats);
  if (sampled) chart.append(h('div',{class:'meta',text:'Showing a sample of trials. Counts include all trials.'}));
  return chart;
}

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
    const rejected = valid === false || feasible === false || result.search?.verification==='invalid';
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
      status(result.search?null:valid,'Valid','Invalid'),status(feasible,'Feasible','Infeasible'),
      status(result.search?.search_converged ?? converged,'Converged','Did not converge'),
      status(met,'Targets met','Targets missed'),
      status(result.search ? result.search.verification!=='invalid' : null,'Trace valid','Invalid trace')));

    if (result.search) output.append(progressPlot(h,fmt,result));
    if (result.status && result.status !== 'converged') output.append(line(result.status.replaceAll('_',' '),'meta'));
    if (result.remounted) output.append(line('Results include the updated automatic mounts.','meta'));
    if (result.reason) output.append(line(result.reason,'miss'));
    if (result.search) {
      const {model,strategy,verification,stages=[]} = result.search;
      const bound = v => members(v).join(', ')+' · '+axes[v.vary];
      const limits = variables.filter(v=>v.at_limit);
      const fieldName = field => [field?.source,field?.field].filter(v=>v!=null).join(' / ');
      const limiting = fieldName(result.objective_limiting_field);
      if (limiting) output.append(line('Limiting field · '+limiting,'meta'));
      for (const c of result.constraints || []) {
        const field = fieldName(c.limiting_field);
        output.append(h('div',{class:'optLimitRow'},
          line(c.name+(field?' · '+field:'')),
          line(fmt(c.value)+' · '+c.bound+' '+fmt(c.limit)+' · margin '+
            (c.margin>0?'+':'')+fmt(c.margin),c.met?'ok':'miss')));
      }
      for (const v of limits) output.append(line(bound(v)+' at '+v.active_bound+' limit','clip'));
      const details = h('details',{},h('summary',{text:'Solver details · '+strategy}),
        line('Stop reason · '+result.status.replaceAll('_',' ')),
        line('Final check · '+verification.replaceAll('_',' ')));
      if (model) {
        details.append(line('Jacobian rank · '+model.rank+' of '+model.columns,
          model.rank<model.columns?'clip':''),
          line('Condition number · '+(model.condition==null?'rank deficient':fmt(model.condition))),
          line('Projected gradient (∞ norm) · '+fmt(model.projected_gradient_inf)),
          line('Slopes at the search solution, scaled by half the travel range.','meta'));
      } else if (result.merit) details.append(line('Final slopes unavailable.','meta'));
      if (result.collision_rejections) details.append(line('Collision rejections · '+result.collision_rejections));
      for (const s of stages) details.append(line('Warm-up · '+s.rays_per_source+' per source · '+s.rays+' rays'));
      for (const v of result.sensitivity?.variables || []) {
        const interval = v.holds_targets;
        if (interval) details.append(line(bound(v)+' · estimated travel within tolerance '+
          (interval[0]==null?'−∞':fmt(interval[0]))+' to '+(interval[1]==null?'+∞':fmt(interval[1]))+' '+v.unit));
      }
      output.append(details);
    }
    if (metrics.length > 1) output.append(...metrics.slice(1).map(text=>line(text,'optMetric')));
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
