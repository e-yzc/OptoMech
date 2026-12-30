import * as THREE from 'three';

const rad = Math.PI / 180;
const rounded = n => +n.toFixed(12);

export function angles(axis) {
  const [x,y,z] = axis;
  return [Math.atan2(y,x)/rad, Math.atan2(z,Math.hypot(x,y))/rad];
}
function pose(entry, pending) {
  const values = key => pending?.[key]?.every(v => v !== '' && Number.isFinite(+v)) ? pending[key].map(Number) : entry[key];
  return entry.axis ? angles(values('axis')) : [Number(values('yaw_deg') ?? 0),Number(values('pitch_deg') ?? 0)];
}
export function orientation(entry, yaw, pitch) {
  if (!entry.axis) return {yaw_deg:yaw,pitch_deg:pitch};
  return {axis:direction(yaw,pitch)};
}
// The support is vertical. Installation pitch and fine pitch consume the
// same front-plate travel, regardless of how the optical axis is written.
export function pitchBounds(item,pending) {
  const limit = item.stack?.adjust_range_deg;
  if (!Number.isFinite(limit) || !item.entry) return;
  const pitch = pose(item.entry,pending)[1];
  return [-limit-pitch,limit-pitch];
}
export function mountPitchError(item, pending) {
  const bounds = pitchBounds(item,pending);
  if (!bounds) return '';
  const fine = Number(pending?.adjust_pitch_deg?.[0] ?? item.entry.adjust_pitch_deg ?? 0);
  if (fine >= bounds[0]-1e-7 && fine <= bounds[1]+1e-7) return '';
  const limit = item.stack.adjust_range_deg;
  const mount = item.stack.optic_mount || 'installed support';
  return limit ? item.name+' · '+mount+' allows ±'+limit+'° total pitch, including fine adjustment.' :
    item.name+' · '+mount+' has fixed pitch. Choose a tilting mount to change it.';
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
    if (item.livePose) return {...item,...item.livePose};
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

// Only fields that the scene actually permits can represent an axial turn.
function rollField(item) {
  const key = {prism:'roll_deg',lens:'cylinder_deg',grating:'groove_deg',waveplate:'fast_axis_deg',
    polarizer:'transmission_axis_deg',aom:'sound_deg'}[item.type];
  return key && Number.isFinite(item.entry?.[key] ?? item.defaults?.[key]) ? key : null;
}

// Preview every transform from its original frame so repeated redraws don't accumulate errors.
export function previewPose(obj, item, pending, center, shift, schematic) {
  obj.userData.basePosition ??= obj.position.clone();
  obj.position.copy(obj.userData.basePosition).add(shift);
  if (obj.isCSS2DObject || !item.entry) return;
  const base = obj.userData.baseOrientation ??= obj.quaternion.clone();
  obj.quaternion.copy(base);
  if (item.livePose && !schematic && !obj.userData.pick?.role) {
    const [x,,z] = item.livePose.frame.map(v=>new THREE.Vector3(...v));
    obj.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x,z,new THREE.Vector3().crossVectors(x,z)));
    return;
  }
  const field = !schematic && !obj.userData.pick?.role && rollField(item);
  const roll = field && pending?.[field]?.[0] ?
    +pending[field][0] - (item.entry[field] ?? item.defaults[field]) : 0;
  if (!(pending?.axis || pending?.yaw_deg || pending?.pitch_deg || roll)) return;
  const rotation = ([yaw,pitch]) => new THREE.Quaternion().setFromEuler(
    new THREE.Euler(0,schematic ? 0 : -pitch*rad,yaw*rad,'ZYX'));
  const before = pose(item.entry), next = pose(item.entry,pending);
  // Only the engine knows which plate moves. Never tip the post and base
  // as a rigid body during the wait for a fresh hardware drawing.
  if (item.stack && obj.userData.pick?.role) next[1] = before[1];
  const q = rotation(next).multiply(rotation(before).invert());
  if (roll) q.premultiply(new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(...direction(...pose(item.entry,pending))),roll*rad));
  obj.position.copy(obj.userData.basePosition).sub(center).applyQuaternion(q).add(center).add(shift);
  obj.quaternion.premultiply(q);
}

export function arrangement({$,h,state,drafts,begin,finish,preview,startSlide=begin,snappedSlide}) {
  const button = $('arrange'), menu = $('arrangeMenu'), handle = $('turnHandle');
  const distributeButton = $('distributeTools'), distributeMenu = $('distributeMenu');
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
      const item = data[group].find(s => s.name === name);
      const entry = item?.entry;
      if (!Array.isArray(entry?.position) || !entry.position.every(Number.isFinite)) return [];
      const key = JSON.stringify([group,name]), pending = drafts.get(key);
      if (pending?.position?.some(v => v === '' || !Number.isFinite(+v))) return [];
      const position = pending?.position?.map(Number) || entry.position;
      items.push({item,entry,key,position,unit:units.get(name),angles:pose(entry,pending),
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
  function patch({key,entry,item}, changes) {
    const next = {...drafts.get(key)};
    for (const [prop,v] of Object.entries(changes)) {
      const values = [v].flat();
      if (values.some(n => !Number.isFinite(n))) continue;
      const original = [entry[prop] ?? item.defaults?.[prop] ?? 0].flat();
      if (values.every((n,i) => n === original[i])) delete next[prop];
      else next[prop] = values.map(String);
    }
    if (Object.keys(next).length) drafts.set(key,next);
    else drafts.delete(key);
  }
  function turnPlan(items,i,delta) {
    const shared = pivotMode(items) !== 'each', origin = pivotPoint(items);
    return items.map(row => {
      if (!shared) {
        const a = row.angles.slice();
        a[i] = rounded(a[i]+delta);
        return orientation(row.entry,...a);
      }
      const relative = row.position.map((v,k) => v-origin[k]);
      const position = rotateVector(relative,i,delta).map((v,k) => rounded(v+origin[k]));
      if (row.originalAxis) {
        return {position,axis:rotateVector(row.originalAxis,i,delta).map(rounded)};
      } else {
        const [yaw_deg,pitch_deg] = i === 0 ? [rounded(row.angles[0]+delta),row.angles[1]] :
          angles(rotateVector(direction(...row.angles),i,delta)).map(rounded);
        return {position,yaw_deg,pitch_deg};
      }
    });
  }
  function turnError(items,i,delta) {
    if (i !== 1 || !delta) return '';
    const plan = turnPlan(items,i,delta);
    for (const [j,row] of items.entries()) {
      const pending = {...row.pending};
      for (const [key,value] of Object.entries(plan[j])) pending[key] = [value].flat();
      const error = mountPitchError(row.item,pending);
      if (error) return error;
    }
    return '';
  }
  function turn(items,i,delta) {
    const plan = turnPlan(items,i,delta);
    items.forEach((row,j) => {
      if (delta) patch(row,plan[j]);
      // Restore even a non-normalized axis exactly when the drag returns.
      else if (row.pending) drafts.set(row.key,row.pending);
      else drafts.delete(row.key);
    });
  }
  function change(action,valid = items => items.length > 0) {
    const items = rows();
    if (!valid(items) || !state().enabled || !begin()) return;
    action(items);
    preview();
    finish(false);
    menu.hidePopover();
    distributeMenu.hidePopover();
    return true;
  }
  function rotate45(index) {
    if (index !== 2) return change(items => turn(items,index,45),
      items => canTurn(items) && !turnError(items,index,45));
    return change(items => {
      for (const row of items) {
        const field = rollField(row.item);
        const value = row.pending?.[field]?.[0] ?? row.entry[field] ?? row.item.defaults[field];
        patch(row,{[field]:rounded(+value+45)});
      }
    },items => items.length && !grouped(items) && items.every(row => {
      const field = rollField(row.item);
      return field && row.pending?.[field]?.[0] !== '';
    }));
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
        change(items => arrangeUnits(items,axis,type),items => unitsOf(items).length >= (type === 'distribute' ? 3 : 2));
      }}));
    }
  }
  function setAngle() {
    angle.setCustomValidity('');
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
  angle.oninput = () => angle.setCustomValidity('');
  $('turnForm').onsubmit = e => {
    e.preventDefault();
    const items = rows(), index = +plane.value;
    if (!canTurn(items)) return;
    const delta = angle.valueAsNumber-(pivotMode(items) === 'each' ? items[0].angles[index] : 0);
    const issue = turnError(items,index,delta);
    if (issue) {
      angle.setCustomValidity(issue);
      angle.reportValidity();
      return;
    }
    change(rows => turn(rows,index,delta),canTurn);
  };
  function showMenu(panel,anchor) {
    const rect = anchor.getBoundingClientRect();
    panel.showPopover();
    panel.style.left = Math.max(4,Math.min(rect.left,innerWidth-panel.offsetWidth-4))+'px';
    panel.style.top = Math.max(4,Math.min(rect.bottom+5,innerHeight-panel.offsetHeight-4))+'px';
  }
  distributeButton.onclick = () => {
    if (distributeMenu.matches(':popover-open')) return distributeMenu.hidePopover();
    const {names,isLocked,enabled} = state();
    const count = unitsOf(rows()).length;
    $('distribute').disabled = !enabled || count < 3;
    $('spacing').disabled = !enabled || count < 2;
    $('distributeNote').textContent = names.some(isLocked) ? 'Unlock the selection to distribute it.' :
      count < 2 ? 'Ctrl/⌘-click at least two components to set spacing.' :
      count === 2 ? 'Select a third component for even spacing.' : count+' components or groups selected';
    showMenu(distributeMenu,distributeButton);
  };
  button.onclick = () => {
    if (menu.matches(':popover-open')) return menu.hidePopover();
    const items = rows();
    const {names,isLocked,enabled} = state();
    $('arrangeNote').textContent = names.some(isLocked) ? 'Unlock the selection to arrange it.' :
      items.length ? 'Reference '+items[0].entry.name+'  ('+items.length+' selected)' : 'Select a component to move or rotate.';
    $('moveExactly').disabled = !enabled || !items.length || items.length !== names.length;
    $('turnSet').disabled = !enabled || !canTurn(items);
    const count = unitsOf(items).length;
    for (const id of ['align','matchHeight']) $(id).disabled = count < 2;
    plane.value = '0';
    setAngle();
    showMenu(menu,button);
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
    rotation = {items,x,y,id:e.pointerId,startX:e.clientX,startY:e.clientY};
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
    turn(r.items,0,delta);
    preview();
    const shared = pivotMode(r.items) !== 'each';
    const display = shared ? delta : r.items[0].angles[0]+delta;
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
  let axes;
  function render() {
    const {enabled,names,view} = state();
    if (rotation || axes?.active()) return;
    const spatial = view === 'persp' || view === 'iso';
    const move = $('moveHandle');
    const items = enabled && names.length ? rows() : [];
    function hide() { handle.hidden = move.hidden = $('axisHandles').hidden = true; }
    if (!items.length) return hide();
    const [x,y] = center(items);
    const stage = $('stage');
    if (x<0 || y<0 || x>stage.clientWidth || y>stage.clientHeight) return hide();
    handle.hidden = !canTurn(items);
    const roll = !grouped(items) && items.every(row => rollField(row.item));
    const label = spatial ? 'Yaw R · Pitch T'+(roll ? ' · Roll Y' : '') : 'Yaw R';
    const title = label+' 45° per press Drag to rotate yaw Click for Arrange';
    if (handle.title !== title) handle.title = title;
    const half = handle.offsetWidth/2;
    const left = Math.max(half+(spatial ? 36 : 4),Math.min(stage.clientWidth-half-4,x+36));
    handle.style.left = left+'px';
    const expanded = spatial && move.getAttribute('aria-pressed') === 'true';
    const top = expanded ? (y >= 130 ? y-112 : y+112) : y-40;
    handle.style.top = Math.max(16,Math.min(stage.clientHeight-16,top))+'px';
    move.hidden = !spatial;
    if (spatial) {
      axes ??= translationHandles({$,h,rows,begin:startSlide,finish,preview,patch,state,pivotPoint,snappedSlide});
      move.style.left = (left-half-20)+'px';
      move.style.top = handle.style.top;
      axes.render(items,x,y);
    } else $('axisHandles').hidden = true;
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
  return {render, translate, rotate45, pitchWarning:()=> {
    const items = rows();
    return canTurn(items) && turnError(items,1,45);
  },
    startGroup() { group = rows(); return group.length > 0; }, moveGroup(name,delta) {
    for (const row of group) if (row.entry.name !== name) patch(row,{position:row.position.map((n,i) => rounded(n+delta[i]))});
  }};
}

// Project a unit displacement at the pivot. Resolving drag pixels along that
// screen direction keeps the other two world coordinates exactly unchanged.
function translationHandles({$,h,rows,begin,finish,preview,patch,state,pivotPoint,snappedSlide}) {
  const root = $('axisHandles'), move = $('moveHandle'), stage = $('stage');
  let drag, visible = false;
  move.onclick = () => {
    visible = !visible;
    move.setAttribute('aria-pressed',String(visible));
    stage.focus();
  };
  function end(cancel) {
    if (!drag) return;
    drag = null;
    finish(cancel);
    stage.focus();
  }
  window.addEventListener('keydown',e => {
    if (e.key !== 'Escape' || !drag) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    end(true);
  },true);
  const controls = [...'XYZ'].map((letter,i) => {
    const button = h('button',{text:letter,'aria-label':'Drag along '+letter,title:'Drag along world '+letter+' · Esc cancels'});
    const line = h('div',{class:'worldAxis'},button);
    root.append(line);
    const axis = {line,button};
    button.onpointerdown = e => {
      if (drag || e.button || !e.isPrimary || !state().enabled) return;
      const items = rows();
      if (!items.length || !begin(items[0].entry?.name || items[0].item?.name)) return;
      button.setPointerCapture(e.pointerId);
      drag = {id:e.pointerId,x:e.clientX,y:e.clientY,items};
    };
    function update(e) {
      if (drag?.id !== e.pointerId) return;
      // A click on an axis must not pull a nearby focus into alignment.
      if (!drag.moved && Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<2) return;
      drag.moved = true;
      const raw = rounded(((e.clientX-drag.x)*axis.dx+(e.clientY-drag.y)*axis.dy)/axis.scale);
      const step = [0,0,0];
      step[i] = raw;
      const distance = snappedSlide?.(step,-1,i,state().snapping && !e.altKey)?.[i] ?? raw;
      for (const row of drag.items) {
        const position = row.position.slice();
        position[i] = rounded(position[i]+distance);
        patch(row,{position});
      }
      button.textContent = letter+' '+(+distance.toFixed(3))+' mm';
      preview();
    }
    button.onpointermove = update;
    button.onpointerup = e => { if (drag?.id === e.pointerId) { update(e); end(false); } };
    button.onlostpointercapture = e => { if (drag?.id === e.pointerId) end(true); };
    return axis;
  });
  return {active:()=>!!drag,render(items,x,y) {
    root.hidden = !visible;
    if (!visible) return;
    root.style.left = x+'px';
    root.style.top = y+'px';
    const origin = pivotPoint(items);
    controls.forEach((axis,i) => {
      const p = new THREE.Vector3(...origin);
      p.setComponent(i,origin[i]+1).project(state().camera);
      const u = (p.x+1)*stage.clientWidth/2-x, v = (1-p.y)*stage.clientHeight/2-y;
      axis.scale = Math.hypot(u,v);
      axis.line.hidden = axis.scale < 1e-6;
      if (axis.line.hidden) return;
      axis.dx = u/axis.scale;
      axis.dy = v/axis.scale;
      const angle = Math.atan2(v,u);
      axis.line.style.transform = 'rotate('+angle+'rad)';
      axis.button.style.transform = 'translate(-50%,-50%) rotate('+(-angle)+'rad)';
      if (axis.button.textContent !== 'XYZ'[i]) axis.button.textContent = 'XYZ'[i];
    });
  }};
}
