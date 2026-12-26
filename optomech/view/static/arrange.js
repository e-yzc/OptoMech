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

// Centres are measured in bench coordinates, even in the compressed schematic.
function centroid(items) {
  return [0,1,2].map(i => items.reduce((sum,row) => sum+row.position[i],0)/items.length);
}

// A shared pitch turns the entire selection in XZ, unlike adding the same
// elevation to each axis, which would change the angles between the beams.
function rotateVector(vector,plane,delta) {
  const result = vector.slice(), j = plane === 0 ? 1 : 2;
  const c = Math.cos(delta*rad), s = Math.sin(delta*rad);
  result[0] = vector[0]*c - vector[j]*s;
  result[j] = vector[0]*s + vector[j]*c;
  return result;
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
  const pivot = $('turnPivot'), spacing = $('spacingValue');
  let preferredPivot;
  const rows = () => {
    const {names,data,isLocked,members} = state();
    if (names.some(isLocked)) return [];
    const selected = new Set(names), units = new Map();
    const items = [];
    for (const name of names) {
      if (!units.has(name)) {
        const unit = members ? members(name) : [name];
        if (unit.some(n => !selected.has(n))) return [];
        for (const n of unit) units.set(n,unit);
      }
      const group = data.sources.some(s => s.name === name) ? 'sources' : 'elements';
      const entry = data[group].find(s => s.name === name)?.entry;
      if (!Array.isArray(entry?.position) || !entry.position.every(Number.isFinite)) return [];
      const key = JSON.stringify([group,name]), pending = drafts.get(key);
      if (pending?.position?.some(v => v === '' || !Number.isFinite(+v))) return [];
      const position = pending?.position?.map(Number) || entry.position;
      items.push({entry,key,position,unit:units.get(name),angles:pose(entry,pending),
        originalAxis:pending?.axis?.map(Number) || entry.axis, pending});
    }
    return items;
  };
  function unitsOf(items) {
    const byUnit = new Map();
    for (const item of items) {
      if (!byUnit.has(item.unit)) byUnit.set(item.unit,[]);
      byUnit.get(item.unit).push(item);
    }
    return [...byUnit.values()].map(rows => ({rows,position:centroid(rows)}));
  }
  const grouped = items => items.some(row => row.unit.length > 1);
  const canTurn = items => items.length > 0 && items.every(({entry,pending,originalAxis}) => {
    if (['axis','yaw_deg','pitch_deg'].some(k => pending?.[k]?.includes(''))) return false;
    return originalAxis ? Math.hypot(...originalAxis) > 0 : 'yaw_deg' in entry || 'pitch_deg' in entry;
  });
  function pivotMode(items) {
    if (items.length < 2) return 'each';
    if (preferredPivot === 'first' || preferredPivot === 'centre') return preferredPivot;
    return grouped(items) ? 'centre' : 'each';
  }
  function pivotPoint(items) {
    return pivotMode(items) === 'centre' ? centroid(items) : items[0].position;
  }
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
    const shared = pivotMode(items) !== 'each', origin = pivotPoint(items);
    for (const row of items) {
      // A drag back to the original angle restores the exact prior draft,
      // including non-normalized axis vectors and any unrelated properties.
      if (delta === 0) {
        if (row.pending) drafts.set(row.key,row.pending);
        else drafts.delete(row.key);
        continue;
      }
      if (!shared) {
        const a = row.angles.slice();
        a[i] = rounded(a[i]+delta);
        patch(row,orientation(row.entry,...a));
        continue;
      }
      const relative = row.position.map((v,k) => v-origin[k]);
      const position = rotateVector(relative,i,delta).map((v,k) => rounded(v+origin[k]));
      if (row.originalAxis) {
        patch(row,{position,axis:rotateVector(row.originalAxis,i,delta).map(rounded)});
      } else {
        const [yaw_deg,pitch_deg] = i === 0 ? [rounded(row.angles[0]+delta),row.angles[1]] :
          angles(rotateVector(direction(...row.angles),i,delta)).map(rounded);
        patch(row,{position,yaw_deg,pitch_deg});
      }
    }
  }
  function change(action,valid = items => items.length > 0) {
    const items = rows();
    if (!valid(items) || !state().enabled || !begin()) return;
    action(items);
    preview();
    finish(false);
    menu.hidePopover();
  }
  function arrangeUnits(items,axis,type) {
    const units = unitsOf(items);
    if (type === 'distribute') units.sort((a,b) => a.position[axis]-b.position[axis]);
    const coord = unit => type === 'height' ? unit.rows[0].position[2] : unit.position[axis];
    const start = coord(units[0]), end = coord(units.at(-1));
    units.forEach((unit,i) => {
      if (!i || (type === 'distribute' && i === units.length-1)) return;
      const target = type === 'distribute' ? start+(end-start)*i/(units.length-1) :
        type === 'spacing' ? start+i*spacing.valueAsNumber : start;
      const offset = target-coord(unit);
      for (const row of unit.rows) {
        const position = row.position.slice();
        position[axis] = rounded(position[axis]+offset);
        patch(row,{position});
      }
    });
  }
  $('matchHeight').onclick = () => change(items => arrangeUnits(items,2,'height'));
  for (const type of ['align','distribute','spacing']) {
    for (const [axis,label] of [...'XYZ'].entries()) {
      $(type).append(h('button',{class:'btn',text:label,'aria-label':type+' '+label,onclick:() => {
        if (type === 'spacing' && !spacing.reportValidity()) return;
        change(items => arrangeUnits(items,axis,type));
      }}));
    }
  }
  function setAngle() {
    const items = rows(), shared = pivotMode(items) !== 'each';
    pivot.disabled = items.length < 2;
    pivot.options[0].disabled = grouped(items);
    pivot.value = pivotMode(items);
    plane.options[0].text = shared ? 'Δ yaw (°)' : 'Yaw (°)';
    plane.options[1].text = shared ? 'Δ pitch (°)' : 'Pitch (°)';
    angle.setAttribute('aria-label',shared ? 'Rotation by degrees' : 'Reference angle');
    angle.value = !items.length ? '' : shared ? 0 : +items[0].angles[+plane.value].toFixed(8);
  }
  pivot.onchange = () => { preferredPivot = pivot.value; setAngle(); };
  plane.onchange = setAngle;
  $('turnForm').onsubmit = e => {
    e.preventDefault();
    change(items => turn(items,+plane.value,angle.valueAsNumber-
      (pivotMode(items) === 'each' ? items[0].angles[+plane.value] : 0)),canTurn);
  };
  button.onclick = () => {
    if (menu.matches(':popover-open')) return menu.hidePopover();
    const items = rows(), rect = button.getBoundingClientRect();
    const {names,isLocked,enabled} = state();
    $('arrangeNote').textContent = names.some(isLocked) ? 'Unlock the selection to arrange it.' :
      items.length ? 'Reference '+items[0].entry.name+'  ('+items.length+' selected)' : 'Select a component to move or rotate.';
    $('moveExactly').disabled = !enabled || !items.length || items.length !== names.length;
    $('turnSet').disabled = !enabled || !canTurn(items);
    const count = unitsOf(items).length;
    for (const id of ['align','matchHeight','spacing']) $(id).disabled = count < 2;
    $('distribute').disabled = count < 3;
    plane.value = state().view === 'side' ? '1' : '0';
    setAngle();
    menu.showPopover();
    menu.style.left = Math.max(4,Math.min(rect.left,innerWidth-menu.offsetWidth-4))+'px';
    menu.style.top = Math.max(4,Math.min(rect.bottom+5,innerHeight-menu.offsetHeight-4))+'px';
  };
  const center = items => {
    const {camera,place} = state(), stage = $('stage');
    const point = new THREE.Vector3(...place(pivotPoint(items))).project(camera);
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
    if (!canTurn(items) || !begin()) return;
    const [x,y] = center(items);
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
    preview();
    const shared = pivotMode(r.items) !== 'each';
    const display = shared ? delta : r.items[0].angles[r.index]+delta;
    handle.textContent = (shared ? 'Δ' : '')+String(+display.toFixed(2))+'°';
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
    const items = rows();
    if (!canTurn(items)) { handle.hidden = true; return; }
    const [x,y] = center(items);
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
    if (!items.length || !state().enabled ||
        items.some(({position}) => !position.every((v,i) => Number.isFinite(v+delta[i])))) return false;
    if (!delta.some(Boolean)) return true;
    if (!begin()) return false;
    for (const row of items) {
      patch(row,{position:row.position.map((v,i) => delta[i] ? rounded(v+delta[i]) : v)});
    }
    preview();
    finish(false);
    return true;
  }
  return {render, translate, startGroup() { group = rows(); return group.length > 0; }, moveGroup(name,delta) {
    for (const row of group) if (row.entry.name !== name) patch(row,{position:row.position.map((n,i) => rounded(n+delta[i]))});
  }};
}
