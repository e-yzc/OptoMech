import { angles, orientation } from './arrange.js';

const minus = (a,b) => a.map((v,i) => v-b[i]);
const along = (a,d,t) => a.map((v,i) => v+t*d[i]);
const dot = (a,b) => a.reduce((sum,v,i) => sum+v*b[i],0);
const norm = v => Math.hypot(...v);
const unit = v => v.map(x => x/norm(v));

// The target's virtual image lies on the incident line, as far from the
// pivot as the target. The perpendicular bisector is the reflecting plane.
// Use the downstream intersection, including for rays missing the centre.
export function mirrorNormal(start,end,centre,target,radius) {
  const d = unit(minus(end,start)), r = minus(target,centre);
  const foot = along(start,d,dot(minus(centre,start),d));
  const offset = minus(foot,centre);
  const depth = Math.sqrt(dot(r,r)-dot(offset,offset));
  const image = along(foot,d,depth);
  const n = unit(minus(target,image));
  if (!(dot(n,d)<-1e-9)) throw Error('Choose a reachable target away from the incoming line.');
  const distance = dot(minus(centre,start),n)/dot(n,d);
  if (!(distance>0 && dot(minus(image,start),d)>distance)) throw Error('Target requires a reflection outside this path.');
  const hit = along(start,d,distance);
  if (norm(minus(hit,centre)) > radius+1e-7) throw Error('The reflection would miss the mirror aperture.');
  return n;
}

export function incoming(data,name) {
  const rows = [];
  data.seg_info.forEach(([id,surface,bounce],i) => {
    if (data.surface_elements[surface] !== name) return;
    const source = data.sources[data.rays[id]?.[0]];
    const chief = source?.first_ray === id;
    const segment = data.segments[i];
    rows.push({chief,segment,label:(chief ? 'Chief · ' : '')+(source?.name || '')+
      ' · ray '+id+' · bounce '+bounce+' · segment '+(i+1)});
  });
  return rows.sort((a,b) => Number(b.chief)-Number(a.chief));
}

function aimPanel(h,item,state,apply,locate) {
  const panel = h('details',{},h('summary',{text:'Auto-target'}));
  const face = item.surfaces[0];
  if (face?.radius_mm !== 'inf' || face.asphere) {
    panel.append(h('p',{class:'meta',text:'Auto-target requires a flat mirror.'}));
    return panel;
  }
  const rays = h('select',{'aria-label':'Incoming ray'});
  const target = h('select',{'aria-label':'Target centre'});
  const xyz = [...'XYZ'].map(axis => h('input',{type:'number',step:'any',placeholder:axis,'aria-label':'Target '+axis+' (mm)'}));
  const point = h('div',{class:'row'},xyz);
  const message = h('p',{class:'meta',role:'status'});
  const aim = h('button',{type:'button',class:'btn',text:'Preview reflection'});
  const refresh = h('button',{type:'button',class:'btn',text:'Refresh rays'});
  const option = (value,text) => h('option',{value,text});
  let data, paths;
  function populate() {
    data = state();
    paths = data ? incoming(data,item.name) : [];
    rays.replaceChildren(...paths.map((p,i) => option(i,p.label)));
    if (paths.filter(p=>p.chief).length !== 1 && paths.length>1) rays.selectedIndex = -1;
    const prior = target.value;
    target.replaceChildren(option('','Point (mm)'),...(data?.elements || []).filter(e=>e.name!==item.name)
      .map(e=>option(e.name,e.name)));
    if (prior) target.value = prior;
    else if (target.options.length>1) target.selectedIndex = 1;
    point.hidden = !!target.value;
    aim.disabled = !paths.length;
    message.textContent = !data ? 'Wait for a full trace, then refresh rays.' :
      paths.length ? 'Uses drawn rays. Check the traced path for obstructions before saving.' : 'No drawn ray reaches this mirror.';
  }
  panel.ontoggle = () => { picking(false); if (panel.open) populate(); };
  refresh.onclick = populate;
  const pick = h('button',{type:'button',class:'btn',text:'Pick on bench'});
  function picking(active) {
    target.toggleAttribute('data-pick-centre',active);
    pick.textContent = active ? 'Cancel picking' : 'Pick on bench';
    message.textContent = active ? 'Pick another component centre or a point on the bench.' : '';
  }
  pick.onclick = () => picking(!target.hasAttribute('data-pick-centre'));
  target.onchange = () => { picking(false); point.hidden = !!target.value; };
  target.addEventListener('targetpoint',event => {
    target.value = '';
    xyz.forEach((input,i) => input.value = event.detail[i]);
    target.onchange();
  });
  aim.onclick = () => {
    picking(false);
    try {
      if (!data || data !== state()) { populate(); throw Error('Trace changed. Review the incoming ray and target.'); }
      const path = paths[rays.selectedIndex];
      if (!path) throw Error('Select an incoming ray.');
      const position = name => locate(data.elements.find(e=>e.name===name));
      const destination = target.value ? position(target.value) : xyz.map(i=>i.valueAsNumber);
      if (!destination.every(Number.isFinite)) throw Error('Enter all three point coordinates in mm.');
      const s = Array.from(path.segment);
      const normal = mirrorNormal(s.slice(0,3),s.slice(3,6),position(item.name),destination,face.aperture_radius_mm);
      const pose = angles(normal);
      apply(orientation(item.entry,...pose));
      message.textContent = 'Draft normal · yaw '+pose[0].toFixed(4)+'° · pitch '+pose[1].toFixed(4)+'°. Check the retraced path.';
    } catch (e) { message.textContent = e.message; }
  };
  panel.append(h('label',{},'Incoming ray',rays),h('label',{},'Target centre or point',target),point,
    h('div',{class:'row'},aim,pick,refresh),message);
  return panel;
}

export function mountAxes(stack) {
  const m = stack.parts?.optic_mount?.mechanical;
  const axes = [];
  function offset(key,label,range) {
    if (range > 0) axes.push({key,label,min:-range,max:range});
  }
  offset('yaw','Δ yaw (°)',stack.adjust_range_deg);
  offset('pitch','Δ pitch (°)',stack.adjust_range_deg);
  offset('across','Across (mm)',m?.xy_travel?.transverse_mm);
  offset('up','Vertical (mm)',m?.xy_travel?.vertical_mm);
  offset('forward','Axial (mm)',m?.axial_travel?.axial_mm);
  const [min,max] = stack.height_range_mm || [];
  if (stack.post && stack.post_holder && max>min) axes.push({key:'height',label:'Post height · beam Z (mm)',min,max});
  return axes;
}

export function mountChange(item,values) {
  const [yaw,pitch] = angles(item.axis), a = yaw*Math.PI/180;
  const changes = {};
  if (values.yaw || values.pitch) {
    const elevation = pitch+(values.pitch || 0);
    if (Math.abs(elevation)>item.stack.adjust_range_deg+1e-8) throw Error('Pitch exceeds mount travel.');
    Object.assign(changes,orientation(item.entry,yaw+(values.yaw||0),elevation));
  } else if ('yaw' in values) {
    Object.assign(changes,item.entry.axis ? {axis:item.entry.axis} :
      {yaw_deg:item.entry.yaw_deg ?? 0,pitch_deg:item.entry.pitch_deg ?? 0});
  }
  if (['height','up','forward','across'].some(key=>key in values)) {
    const position = [...item.position];
    position[2] = (values.height ?? position[2])+(values.up || 0);
    changes.position = along(along(position,[-Math.sin(a),Math.cos(a),0],values.across||0),item.axis,values.forward||0);
  }
  return changes;
}

export function alignmentTools({h,item,state,apply,position}) {
  const tools = h('div',{class:'alignmentTools'});
  if (item.type==='mirror') tools.append(aimPanel(h,item,state,apply,position));
  const axes = item.stack && mountAxes(item.stack);
  if (axes?.length) {
    const panel = h('details',{},h('summary',{text:'Fine adjustment · '+(item.stack.optic_mount || 'post')}),
      h('p',{class:'meta',text:'Offsets from the saved pose. Optical preview only. The engine refits supports and may move the base. Use Move for whole assemblies.'}));
    const changed = new Set();
    const inputs = axes.map(({key,label,min,max}) => {
      const input = h('input',{type:'number',step:'any',min,max,value:key==='height' ? item.position[2] : 0});
      input.oninput = () => changed.add(key);
      panel.append(h('label',{},label+' · '+min+' to '+max,input));
      return [key,input];
    });
    const message = h('p',{class:'meta',role:'status'});
    panel.append(h('button',{type:'button',class:'btn',text:'Preview adjustment',onclick:()=>{
      try {
        const values = {};
        for (const [key,input] of inputs) {
          if (!changed.has(key)) continue;
          if (!Number.isFinite(input.valueAsNumber) || !input.checkValidity()) throw Error('Check the stated travel for each field.');
          values[key] = input.valueAsNumber;
        }
        if (!changed.size) throw Error('Set an offset or height first.');
        if ('pitch' in values) values.yaw ??= 0;
        apply(mountChange(item,values));
        message.textContent = 'Draft updated. Check support placement before saving.';
      } catch(e) { message.textContent=e.message; }
    }}),message);
    tools.append(panel);
  }
  return tools;
}
