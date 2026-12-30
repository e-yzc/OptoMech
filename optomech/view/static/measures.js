// Linked surfaces use rigid local coordinates. A changed body or ray path
// invalidates the pick instead of silently reporting the old world distance.
export const pointCount = {distance:2, angle:3, height:1};
const triple = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
const dot = (u,v) => u.reduce((s,x,i)=>s+x*v[i],0);
const diff = (a,b) => a.map((x,i)=>x-b[i]);
const sum = (a,b) => a.map((x,i)=>x+b[i]);
function basis(yaw,pitch,roll) {
  const [a,b,c] = [yaw,pitch,roll].map(deg=>deg*Math.PI/180);
  const x = [Math.cos(a)*Math.cos(b),Math.sin(a)*Math.cos(b),Math.sin(b)];
  const y = [-Math.sin(a),Math.cos(a),0];
  const z = [-Math.cos(a)*Math.sin(b),-Math.sin(a)*Math.sin(b),Math.cos(b)];
  return [x,y.map((v,i)=>v*Math.cos(c)+z[i]*Math.sin(c)),z.map((v,i)=>v*Math.cos(c)-y[i]*Math.sin(c))];
}
function frameFor(anchor,data,preview,drafts,hardware) {
  const item = data[anchor.group].find(e=>e.name===anchor.name);
  if (!item) return;
  if (anchor.role) {
    const shapes = (hardware?.shapes || data.shapes || []).filter(s=>s.owner===item.name && s.role===anchor.role);
    if (shapes.length!==1 || (!hardware && drafts.size)) return;
    const s = shapes[0];
    return {origin:s.center,axes:s.axes || basis(s.yaw||0,s.pitch||0,0),body:[s.part,s.size]};
  }
  const entry = {...item.defaults,...item.entry}, pending = drafts.get(JSON.stringify([anchor.group,item.name])) || {};
  const value = key => pending[key] ? pending[key].map(Number) : [entry[key] ?? 0].flat();
  const axis = item.livePose?.axis || pending.axis?.map(Number) || (item.stack ? item.axis : entry.axis);
  const yaw = axis ? Math.atan2(axis[1],axis[0])*180/Math.PI : value('yaw_deg')[0];
  const pitch = axis ? Math.atan2(axis[2],Math.hypot(axis[0],axis[1]))*180/Math.PI : value('pitch_deg')[0];
  const body = [item.type,item.part,entry.flip,...['diameter','size','thickness','opening','clear_aperture'].map(value)];
  const rollKey = {lens:'cylinder_deg',grating:'groove_deg',waveplate:'fast_axis_deg',
    polarizer:'transmission_axis_deg',aom:'sound_deg'}[item.type] || 'roll_deg';
  return {origin:preview(anchor.group,item),axes:basis(yaw,pitch,value(rollKey)[0]+value('adjust_roll_deg')[0]),body};
}
export function surfaceAnchor(p,data,preview,drafts,hardware) {
  if (p.kind!=='element' && !p.role) return;
  const a = {group:p.kind==='source'?'sources':'elements',name:p.name,role:p.role};
  const frame = frameFor(a,data,preview,drafts,hardware);
  if (!frame) return;
  const delta = diff(p.point.toArray(),frame.origin);
  return {...a,local:frame.axes.map(axis=>dot(axis,delta)),body:frame.body};
}
export function positionOf(anchor,data,preview,drafts,hardware,rays) {
  if (anchor.ray) {
    const {segment,path,info} = anchor.ray;
    if (!rays || JSON.stringify([rays.segments?.[segment],rays.seg_info?.[segment]]) !== JSON.stringify([path,info])) return;
  }
  if (anchor.point) return anchor.point;
  if (anchor.local) {
    const frame = frameFor(anchor,data,preview,drafts,hardware);
    if (!frame || JSON.stringify(frame.body)!==JSON.stringify(anchor.body)) return;
    const point = frame.axes.reduce((p,v,i)=>sum(p,v.map(x=>x*anchor.local[i])),frame.origin);
    return triple(point) ? point : undefined;
  }
  const item = data[anchor.group].find(item => item.name === anchor.name);
  return item && preview(anchor.group,item);
}

function validAnchor(a) {
  if (a?.point) return triple(a.point) && typeof a.what === 'string';
  return ['sources','elements'].includes(a?.group) && typeof a.name === 'string' && (!a.local || triple(a.local));
}

function parse(value) {
  let entries;
  try { entries = JSON.parse(value); } catch {}
  if (!Array.isArray(entries)) return [];
  const seen = new Set();
  return entries.filter(m => {
    if (typeof m?.id !== 'string' || seen.has(m.id) || !Array.isArray(m.anchors) ||
        m.anchors.length !== pointCount[m.kind] || !m.anchors.every(validAnchor)) return false;
    seen.add(m.id);
    return true;
  });
}

// Persist only anchors. Values and projected geometry always come from the
// current bench. Read-only traces and recording steps keep transient rulers.
export function dimensions({remember,refresh,status}) {
  let key, temporary = false, items = [];
  function read() {
    if (!key || temporary) return;
    try { items = parse(localStorage.getItem(key)); }
    catch { temporary = true; }
  }
  function write() {
    if (!key) return;
    if (!temporary) {
      try {
        if (items.length) localStorage.setItem(key,JSON.stringify(items));
        else localStorage.removeItem(key);
      } catch { temporary = true; }
    }
    if (temporary) status('Measurements are available only until this editor closes.',true);
  }
  window.addEventListener('storage',event => {
    if (!key || temporary || (event.key !== key && event.key !== null)) return;
    read();
    refresh();
  });
  function load(data) {
    const next = data.editor ? window.frameElement?.dataset.measureKey ??
      (data.editor.design_id ? 'optomech.measures.1:' + data.editor.design_id : null) : null;
    if (!next || key !== next) items = [];
    key = next;
    read();
    if (!key) return;
    // The server keeps saved undo history across editor closes. Retain linked
    // anchors only while that specific deletion can still be undone. Reusing
    // a name or opening a copy without the history must never revive them.
    const {deletions = [], restored = []} = data.editor;
    let changed = false;
    items = items.filter(m => {
      if (m.deletedBy) {
        if (deletions.some(d => d.id === m.deletedBy)) return true;
        changed = true;
        if (!restored.includes(m.deletedBy)) return false;
        delete m.deletedBy;
      }
      const missing = m.anchors.find(a => !a.point && !data[a.group].some(item => item.name === a.name));
      if (!missing) return true;
      changed = true;
      const deletion = deletions.findLast(d => d.names.includes(missing.name));
      if (!deletion) return false;
      m.deletedBy = deletion.id;
      return true;
    });
    if (changed) write();
  }
  function remove(predicate) {
    const removed = [];
    items = items.filter((item,index) => {
      if (item.deletedBy || !predicate(item)) return true;
      removed.push({item,index});
      return false;
    });
    if (!removed.length) return;
    write();
    return {restore:removed};
  }
  // Inverses touch only the affected IDs, preserving other tabs' additions.
  function apply(change) {
    read();
    if (change.remove) {
      return remove(item => change.remove.includes(item.id)) || {restore:[]};
    }
    const added = [];
    for (const {item,index} of change.restore) {
      if (items.some(m => m.id === item.id)) continue;
      items.splice(index,0,item);
      added.push(item.id);
    }
    if (added.length) write();
    return {remove:added};
  }
  function add(kind,anchors) {
    read();
    const id = Date.now()+'-'+Math.random();
    items.push({id,kind,anchors});
    write();
    if (key) remember({measureChange:{remove:[id]}});
    refresh();
  }
  function clear(id) {
    read();
    const change = remove(m => id === undefined || m.id === id);
    if (key && change) remember({measureChange:change});
    refresh();
  }
  const list = () => items.filter(m => !m.deletedBy);
  return {load,add,clear,apply,list,
    countAttached:names => list().filter(m => m.anchors.some(a => !a.point && names.includes(a.name))).length,
    handoff:() => !key || temporary ? items : undefined,
    resume(saved) { if (saved && (!key || temporary)) items = parse(JSON.stringify(saved)); }};
}
