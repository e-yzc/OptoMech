export function incoming(data,name) {
  const rows = [], exits = new Set();
  data.seg_info.forEach(([id,surface,bounce],i) => {
    const from = data.sources[data.rays[id]?.[0]];
    const chief = from?.first_ray === id;
    const at = data.surface_elements[surface];
    const direct = at===name;
    if (!direct && !chief) return;
    const segment = Array.from(data.segments[i]);
    // Offer the air-side incident ray, not each interior face of a lens or cube.
    if (direct) exits.add([id,bounce+1,...segment.slice(3,6)].join());
    if (exits.has([id,bounce,...segment.slice(0,3)].join())) return;
    const label = (chief ? 'Chief · ' : '')+(from?.name || '')+' · '+segment[6]+' nm · ray '+id+
      ' → '+(at || (surface===-1?'free space':'hardware'))+' · segment '+(i+1);
    rows.push({id,bounce,chief,direct,segment,label});
  });
  return rows.sort((a,b) => Number(b.direct)-Number(a.direct) || Number(b.chief)-Number(a.chief));
}

function aimPanel(h,item,state,apply,solve) {
  const panel = h('details',{class:'autoTarget'},h('summary',{text:'Auto-target'}));
  const option = (value,text) => h('option',{value,text});
  const label = (title,el) => h('label',{},title,el);
  const redirect = ['mirror','beamsplitter','lens','prism','grating','ideal_lens'].includes(item.type);
  const action = h('select',{'aria-label':'Alignment action'},
    redirect ? option('aim','Aim at target') : null,
    option('center','Center on beam'),option('align','Align to beam'));
  const rays = h('select',{'aria-label':'Incoming ray'});
  const motion = h('select',{'aria-label':'Alignment motion'});
  const port = h('select',{'aria-label':'Outgoing port'},option('reflected','Reflected'),option('transmitted','Transmitted'));
  const target = h('select',{'aria-label':'Target centre'});
  const xyz = [...'XYZ'].map(axis => h('input',{type:'number',step:'any',placeholder:axis,'aria-label':'Target '+axis+' (mm)'}));
  const point = h('div',{class:'row'},xyz);
  const incidence = h('input',{type:'number',step:'any',min:0,max:90,value:0});
  const azimuth = h('input',{type:'number',step:'any',value:0});
  const angles = h('div',{},label('Angle from beam (°)',incidence),label('Azimuth around beam (°)',azimuth),
    h('p',{class:'meta',text:'Align the optical axis, preserving the side facing the beam. Zero azimuth follows the beam’s local X.'}));
  const message = h('p',{class:'meta',role:'status'});
  const aim = h('button',{type:'button',class:'btn primary',text:'Preview alignment'});
  const refresh = h('button',{type:'button',class:'btn',text:'Refresh rays'});
  const pick = h('button',{type:'button',class:'btn',text:'Pick on bench'});
  const targeting = h('div',{},item.type==='beamsplitter' ? label('Outgoing port',port) : null,
    label('Target centre or point',target),point,pick);
  const hint = h('p',{class:'meta'});
  let data, paths;
  function populate() {
    data = state();
    paths = data ? incoming(data,item.name) : [];
    rays.replaceChildren(...paths.map((p,i) => option(i,p.label)));
    if (paths.filter(p=>p.direct && p.chief).length !== 1 && paths.length>1) rays.selectedIndex = -1;
    const prior = target.options.length ? target.value : null;
    const elements = data?.elements || [];
    const next = elements[elements.findIndex(e=>e.name===item.name)+1];
    target.replaceChildren(option('','Point (mm)'),...elements.filter(e=>e.name!==item.name)
      .map(e=>option(e.name,e.name)));
    if (prior !== null) target.value = prior;
    else if (next) target.value = next.name;
    point.hidden = !!target.value;
    aim.disabled = !paths.length;
    message.textContent = !data ? 'Wait for a full trace, then refresh rays.' :
      !paths.length ? 'No beam segments available.' : !paths[0].direct ? 'Select a chief ray to align the component.' : '';
  }
  function picking(active) {
    target.toggleAttribute('data-pick-centre',active);
    pick.textContent = active ? 'Cancel picking' : 'Pick on bench';
    message.textContent = active ? 'Pick another component centre or a point on the bench.' : '';
  }
  panel.ontoggle = () => { picking(false); if (panel.open) populate(); };
  refresh.onclick = populate;
  pick.onclick = () => picking(!target.hasAttribute('data-pick-centre'));
  target.onchange = () => { picking(false); point.hidden = !!target.value; };
  target.addEventListener('targetpoint',event => {
    target.value = '';
    xyz.forEach((input,i) => input.value = event.detail[i]);
    target.onchange();
  });
  motion.onchange = () => {
    hint.textContent = ['tilt','xy'].includes(motion.value) ?
      'Uses the installed mount within its travel.' : 'Repositions the assembly. Check its supports before saving.';
    if (item.type==='grating' && action.value==='aim') hint.textContent += ' Uses the primary diffraction order.';
  };
  action.onchange = () => {
    picking(false);
    targeting.hidden = action.value!=='aim';
    angles.hidden = action.value!=='align';
    const turns = action.value!=='center', shifts = action.value!=='align';
    const limits = item.adjustment_limits || {};
    const choices = [];
    if (turns && limits.adjust_yaw_deg && limits.adjust_pitch_deg) choices.push(option('tilt','Mount tip and tilt'));
    if (shifts && limits.adjust_x_mm && limits.adjust_y_mm) choices.push(option('xy','Mount XY'));
    if (turns) choices.push(option('turn','Rotate assembly'));
    if (shifts) choices.push(option('shift','Translate across beam'));
    motion.replaceChildren(...choices);
    if (['lens','ideal_lens'].includes(item.type) && !limits.adjust_x_mm && action.value==='aim') motion.value = 'shift';
    motion.onchange();
  };
  action.onchange();
  aim.onclick = async () => {
    picking(false);
    try {
      if (!data || data !== state()) { populate(); throw Error('Trace changed. Review the incoming ray and target.'); }
      const path = paths[rays.selectedIndex];
      if (!path) throw Error('Select an incoming ray.');
      const req = {name:item.name,ray:path.id,bounce:path.bounce,segment:path.segment,
        action:action.value,motion:motion.value};
      if (req.action==='aim') {
        if (item.type==='beamsplitter') req.port = port.value;
        if (target.value) req.target_name = target.value;
        else {
          req.target = xyz.map(i=>i.valueAsNumber);
          if (!req.target.every(Number.isFinite)) throw Error('Enter all three point coordinates in mm.');
        }
      }
      if (req.action==='align') {
        req.incidence = incidence.valueAsNumber;
        req.azimuth = azimuth.valueAsNumber;
        if (![req.incidence,req.azimuth].every(Number.isFinite)) throw Error('Enter both angles.');
      }
      panel.inert = true;
      message.textContent = 'Checking the selected path…';
      const result = await solve(req);
      if (!panel.isConnected || data !== state()) throw Error('Trace changed. Refresh rays and try again.');
      // Suppress numerical noise when the solver returns a neutral mount setting.
      for (const [key,value] of Object.entries(result.changes)) {
        if (key.startsWith('adjust_') && Math.abs(value) < 1e-10) result.changes[key] = 0;
      }
      apply(result.changes);
      message.textContent = result.message;
    } catch (e) { message.textContent = e.message; }
    finally { panel.inert = false; }
  };
  panel.append(label('Action',action),label('Incoming ray',rays),label('Motion',motion),hint,targeting,angles,
    h('div',{class:'row'},aim,refresh),message);
  return panel;
}

const mountLabels = {
  adjust_yaw_deg:'Mirror yaw', adjust_pitch_deg:'Mirror pitch', adjust_x_mm:'Transverse',
  adjust_y_mm:'Vertical', adjust_axial_mm:'Axial', adjust_roll_deg:'Optic roll',
  adjust_height_mm:'Post lift', adjust_post_deg:'Post rotation'
};

export function mountAxes(limits = {}) {
  return Object.entries(mountLabels).flatMap(([key,label]) => {
    const [min,max] = limits[key] || [];
    return min < max ? [{key,label,min,max,unit:key.endsWith('_deg') ? '°' : 'mm'}] : [];
  });
}

export function alignmentTools({h,item,state,apply,solve,field}) {
  const tools = h('div',{class:'alignmentTools'});
  const sliders = [];
  let syncPitch;
  tools.sync = bounds => {
    if (bounds) syncPitch?.(...bounds);
    for (const [slider,input] of sliders) if (Number.isFinite(input.valueAsNumber)) slider.value = input.value;
  };
  const axes = mountAxes(item.adjustment_limits);
  if (axes.length) {
    const panel = h('details',{class:'fineAdjust'},h('summary',{text:'Fine tune'}));
    for (const {key,label,unit,min,max} of axes) {
      const input = field(key,label+' ('+unit+')');
      input.min = min;
      input.max = max;
      const slider = h('input',{type:'range',min,max,step:'any','aria-label':label,'data-prop':key});
      sliders.push([slider,input]);
      slider.oninput = () => {
        input.value = Math.min(+input.max,Math.max(+input.min,+slider.valueAsNumber.toFixed(6)));
      };
      const fmt = n => +n.toFixed(6)+' '+unit;
      const low = h('span',{text:fmt(min)}), high = h('span',{text:fmt(max)});
      if (key === 'adjust_pitch_deg') syncPitch = (lo,hi) => {
        input.min = slider.min = lo;
        input.max = slider.max = hi;
        low.textContent = fmt(lo);
        high.textContent = fmt(hi);
      };
      panel.append(h('div',{class:'tuneAxis'},
        h('label',{},label,input,unit),slider,
        h('div',{class:'tuneBounds'},low,high)));
    }
    panel.append(h('button',{type:'button',class:'btn',text:'Return to neutral',
      onclick:()=>apply(Object.fromEntries(axes.map(a=>[a.key,0])))}));
    tools.append(panel);
  }
  tools.append(aimPanel(h,item,state,apply,solve));
  for (const panel of tools.children) {
    panel.name = 'opticTool';
    const title = item.name+(panel.classList.contains('fineAdjust') && item.stack?.optic_mount ? ' · '+item.stack.optic_mount : '');
    const close = h('button',{type:'button',text:'×','aria-label':'Close '+panel.firstChild.textContent,
      onclick:()=>{ panel.open = false; panel.firstChild.focus(); }});
    const content = [...panel.children].slice(1);
    panel.append(h('div',{class:'opticPanel'},h('header',{},title,close),content));
  }
  tools.onkeydown = event => {
    if (event.key === 'Enter' && event.target.matches('input[type=number]') && event.target.reportValidity())
      event.target.blur();
    if (event.key !== 'Escape') return;
    event.stopPropagation();
    const panel = tools.querySelector('details[open]');
    if (panel) { panel.open = false; panel.firstChild.focus(); }
  };
  return tools;
}
