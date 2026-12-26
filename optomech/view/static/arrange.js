import * as THREE from 'three';

const rad = Math.PI / 180;
const rounded = n => +n.toFixed(12);

function angles(axis) {
  const [x,y,z] = axis;
  return [Math.atan2(y,x)/rad, Math.atan2(z,Math.hypot(x,y))/rad];
}
function pose(entry, pending) {
  const values = key => pending?.[key]?.every(v => v !== '' && Number.isFinite(+v)) ? pending[key].map(Number) : entry[key];
  return entry.axis ? angles(values('axis')) : [Number(values('yaw_deg') ?? 0),Number(values('pitch_deg') ?? 0)];
}
function orientation(entry, yaw, pitch) {
  if (!entry.axis) return {yaw_deg:yaw,pitch_deg:pitch};
  return {axis:direction(yaw,pitch)};
}
function direction(yaw,pitch) {
  const c = Math.cos(pitch*rad);
  return [Math.cos(yaw*rad)*c,Math.sin(yaw*rad)*c,Math.sin(pitch*rad)].map(rounded);
}

// Resolve the same unsaved pose for placement that the user sees on the bench.
export function placementScene(data, drafts) {
  if (!drafts.size) return data;
  const resolve = group => data[group].map(item => {
    const pending = drafts.get(JSON.stringify([group,item.name]));
    if (!pending || !item.entry) return item;
    const values = pending.position;
    const position = values?.every(v => v !== '' && Number.isFinite(+v)) ? values.map(Number) : item.position;
    let axis = item.axis;
    if (pending.axis || pending.yaw_deg || pending.pitch_deg) {
      axis = direction(...pose(item.entry,pending));
    }
    return {...item, position, axis};
  });
  return {...data, sources:resolve('sources'), elements:resolve('elements')};
}

// Preview every transform from its original frame so repeated redraws don't accumulate errors.
export function previewPose(obj, item, pending, center, shift, schematic) {
  obj.userData.basePosition ??= obj.position.clone();
  obj.position.copy(obj.userData.basePosition).add(shift);
  if (obj.isCSS2DObject || !item.entry) return;
  const base = obj.userData.baseOrientation ??= obj.quaternion.clone();
  obj.quaternion.copy(base);
  if (!(pending?.axis || pending?.yaw_deg || pending?.pitch_deg)) return;
  const rotation = ([yaw,pitch]) => new THREE.Quaternion().setFromEuler(
    new THREE.Euler(0,schematic ? 0 : -pitch*rad,yaw*rad,'ZYX'));
  const q = rotation(pose(item.entry,pending)).multiply(rotation(pose(item.entry)).invert());
  obj.position.copy(obj.userData.basePosition).sub(center).applyQuaternion(q).add(center).add(shift);
  obj.quaternion.premultiply(q);
}

export function arrangement({$,h,state,drafts,begin,finish,preview}) {
  const button = $('arrange'), menu = $('arrangeMenu'), handle = $('turnHandle');
  const snap = $('turnStep'), angle = $('turnValue'), plane = $('turnPlane');
  const rows = () => {
    const {names,data,isLocked} = state();
    if (names.some(isLocked)) return [];
    return names.map(name => {
      const group = data.sources.some(s => s.name === name) ? 'sources' : 'elements';
      const entry = data[group].find(s => s.name === name)?.entry;
      if (!entry || !Array.isArray(entry.position) || !entry.position.every(Number.isFinite)) return null;
      const key = JSON.stringify([group,name]), pending = drafts.get(key);
      const position = pending?.position?.map(Number) || entry.position;
      return {entry,key,position,angles:pose(entry,pending),originalAxis:pending?.axis?.map(Number) || entry.axis};
    }).filter(Boolean);
  };
  function patch({key,entry}, changes) {
    const next = {...drafts.get(key)};
    for (const [prop,v] of Object.entries(changes)) {
      const values = [v].flat();
      if (values.some(n => !Number.isFinite(n))) continue;
      const original = [entry[prop] ?? 0].flat();
      if (values.every((n,i) => n === original[i])) delete next[prop];
      else next[prop] = values.map(String);
    }
    if (Object.keys(next).length) drafts.set(key,next);
    else drafts.delete(key);
  }
  function turn(items,i,delta) {
    for (const row of items) {
      const a = row.angles.slice();
      a[i] = rounded(a[i]+delta);
      patch(row,delta === 0 && row.originalAxis ? {axis:row.originalAxis} : orientation(row.entry,...a));
    }
    preview();
  }
  function change(action) {
    const items = rows();
    if (!items.length || !state().enabled || !begin()) return;
    action(items);
    preview();
    finish(false);
    menu.hidePopover();
  }
  for (const type of ['align','distribute']) {
    for (const [axis,label] of [...'XYZ'].entries()) {
      $(type).append(h('button',{class:'btn',text:label,'aria-label':type+' '+label,onclick:() => change(items => {
        if (type === 'distribute') items.sort((a,b) => a.position[axis]-b.position[axis]);
        const start = items[0].position[axis], end = items.at(-1).position[axis];
        items.forEach((row,i) => {
          if (!i || (type === 'distribute' && i === items.length-1)) return;
          const position = row.position.slice();
          position[axis] = type === 'align' ? start : rounded(start+(end-start)*i/(items.length-1));
          patch(row,{position});
        });
      })}));
    }
  }
  function setAngle() {
    const row = rows()[0];
    angle.value = row ? +row.angles[+plane.value].toFixed(8) : '';
  }
  plane.onchange = setAngle;
  $('turnForm').onsubmit = e => {
    e.preventDefault();
    change(items => turn(items,+plane.value,angle.valueAsNumber-items[0].angles[+plane.value]));
  };
  button.onclick = () => {
    if (menu.matches(':popover-open')) return menu.hidePopover();
    const items = rows(), rect = button.getBoundingClientRect();
    const {names,isLocked,enabled} = state();
    $('arrangeNote').textContent = names.some(isLocked) ? 'Unlock the selection to arrange it.' :
      items.length ? 'Reference '+items[0].entry.name+'  ('+items.length+' selected)' : 'Select a component to move or rotate.';
    $('moveExactly').disabled = !enabled || !items.length || items.length !== names.length;
    $('turnSet').disabled = !items.length;
    $('align').disabled = items.length < 2;
    $('distribute').disabled = items.length < 3;
    plane.value = state().view === 'side' ? '1' : '0';
    setAngle();
    menu.showPopover();
    menu.style.left = Math.max(4,Math.min(rect.left,innerWidth-menu.offsetWidth-4))+'px';
    menu.style.top = Math.max(4,Math.min(rect.bottom+5,innerHeight-menu.offsetHeight-4))+'px';
  };
  const center = row => {
    const {camera,place} = state(), stage = $('stage');
    const point = new THREE.Vector3(...place(row.position)).project(camera);
    return [(point.x+1)*stage.clientWidth/2,(1-point.y)*stage.clientHeight/2];
  };
  let rotation, group;
  function bearing(e,r) {
    const rect = $('stage').getBoundingClientRect();
    return Math.atan2(rect.top+r.y-e.clientY,e.clientX-rect.left-r.x)/rad;
  }
  handle.onpointerdown = e => {
    if (e.button || rotation || !state().enabled) return;
    const items = rows();
    if (!items.length || !begin()) return;
    const [x,y] = center(items[0]);
    rotation = {items,x,y,id:e.pointerId,index:state().view === 'side' ? 1 : 0,startX:e.clientX,startY:e.clientY};
    rotation.last = bearing(e,rotation);
    rotation.delta = 0;
    handle.setPointerCapture(e.pointerId);
  };
  handle.onpointermove = e => {
    const r = rotation;
    if (!r || e.pointerId !== r.id) return;
    if (!r.moved && Math.hypot(e.clientX-r.startX,e.clientY-r.startY) < 3) return;
    r.moved = true;
    const a = bearing(e,r);
    r.delta += (a-r.last+540)%360-180;
    r.last = a;
    const step = e.altKey || !state().snapping ? .01 : +snap.value;
    const delta = Math.round(r.delta/step)*step;
    turn(r.items,r.index,delta);
    handle.textContent = +(r.items[0].angles[r.index]+delta).toFixed(2)+'°';
  };
  handle.onpointerup = handle.onlostpointercapture = e => {
    if (rotation?.id !== e.pointerId) return;
    const open = !rotation.moved && e.type === 'pointerup';
    rotation = null;
    handle.textContent = '↻';
    finish(e.type !== 'pointerup');
    if (open) button.click();
  };
  function render() {
    const {enabled,names,view} = state();
    if (rotation) return;
    handle.hidden = !enabled || !names.length;
    if (handle.hidden) return;
    const row = rows()[0];
    if (!row) { handle.hidden = true; return; }
    const [x,y] = center(row);
    const stage = $('stage');
    handle.hidden = x<0 || y<0 || x>stage.clientWidth || y>stage.clientHeight;
    handle.style.left = (x+(x>stage.clientWidth-75 ? -54 : 54))+'px';
    handle.style.top = Math.max(16,y-35)+'px';
    handle.title = 'Drag to rotate '+(view==='side'?'pitch':'yaw')+' Alt for fine steps Click for Arrange';
  }
  handle.onclick = e => { if (!e.detail) button.click(); };
  function translate(delta) {
    const items = rows();
    // A selection moves as one. Never drop an item or turn an unfinished
    // position field into a zero while applying a keyboard displacement.
    if (!items.length || items.length !== state().names.length || !state().enabled ||
        items.some(({key,position}) => drafts.get(key)?.position?.includes('') ||
          !position.every((v,i) => Number.isFinite(v+delta[i])))) return false;
    if (!delta.some(Boolean)) return true;
    if (!begin()) return false;
    for (const row of items) {
      patch(row,{position:row.position.map((v,i) => delta[i] ? rounded(v+delta[i]) : v)});
    }
    preview();
    finish(false);
    return true;
  }
  return {render, translate, startGroup() { group = rows(); }, moveGroup(name,delta) {
    for (const row of group) if (row.entry.name !== name) patch(row,{position:row.position.map((n,i) => rounded(n+delta[i]))});
  }};
}
