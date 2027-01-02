import * as THREE from 'three';

export function wavelengths(text) {
  const raw = text.trim();
  const tokens = (raw.startsWith('[') && raw.endsWith(']') ? raw.slice(1,-1) : raw).split(',');
  const values = tokens.map(Number);
  if (tokens.some(t => !/^\s*\+?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?\s*$/i.test(t)) ||
      values.some(v => !Number.isFinite(v) || v <= 0) || new Set(values).size !== values.length)
    throw Error('Enter distinct positive wavelengths in nm, e.g. 488, 532, 640.');
  return values.length === 1 ? values[0] : values;
}

// A small axial offset can put a copied splitter in both its own beam and its
// original mount. Search nearby diagonal positions using conservative XY footprints.
export function copyOffset(data,items,index) {
  const side = Math.max(0,...items.map(item => item.cubeSide || 0));
  if (!side) return [0,10*index,0];
  const disks = (data.shapes || []).map(s => ({p:s.center,r:Math.hypot(...s.size)/2,owner:s.owner}));
  for (const e of [...data.elements,...data.sources]) {
    if (e.position) disks.push({p:e.position,r:e.cube_side ? e.cube_side/Math.SQRT2 : (e.diameter || 0)/2,owner:e.name});
  }
  const moving = items.map(({entry,cubeSide}) => {
    const p = entry.position;
    let r = (cubeSide || 0)/Math.SQRT2;
    for (const d of disks) if (d.owner === entry.name)
      r = Math.max(r,d.r+Math.hypot(p[0]-d.p[0],p[1]-d.p[1]));
    return {p,r};
  });
  const step = Math.ceil((side+5)/5)*5;
  for (let i=1; i<=8; ++i) {
    for (const [dx,dy] of [[1,1],[-1,1],[1,-1],[-1,-1]]) {
      const x = dx*i*step, y = dy*i*step;
      if (moving.every(m => disks.every(d => Math.hypot(m.p[0]+x-d.p[0],m.p[1]+y-d.p[1]) > m.r+d.r+2)))
        return [x,y,0];
    }
  }
  return [step*index,step*index,0];
}

// The schematic has a monotone, piecewise linear scale on each axis. Invert the
// current projection, including its compressed gaps, while a drag is in progress.
export function unprojectDiagram(place, origin, delta) {
  return origin.map((value, axis) => {
    if (axis === 2 || !delta[axis]) return value;
    const target = place(origin)[axis] + delta[axis];
    const mapped = x => {
      const point = origin.slice();
      point[axis] = x;
      return place(point)[axis];
    };
    let span = 1;
    while (span < 1e10 && (mapped(value - span) > target || mapped(value + span) < target)) span *= 2;
    let lo = value - span, hi = value + span;
    for (let i = 0; i < 48; i++) {
      const mid = (lo + hi) / 2;
      if (mapped(mid) < target) lo = mid; else hi = mid;
    }
    return (lo + hi) / 2;
  });
}

// One target per component or ray, even when the raycaster intersects many
// triangles, mounting parts, or segments. Keep the nearest hit's hardware role.
export function selectHit(hits, selected, cycle, rayId) {
  if (!cycle || !selected) {
    for (const hit of hits) {
      const kind = hit.object.userData.pick.kind;
      if (kind === 'table') break;
      if (kind !== 'ray') return hit;
    }
    return hits[0];
  }
  const targets = new Map();
  const key = p => p.kind === 'ray' ? 'ray:'+p.id : p.kind+':'+p.name;
  for (const hit of hits) {
    const p = hit.object.userData.pick;
    if (p.kind === 'table') break;
    const id = p.kind === 'ray' ? 'ray:'+rayId(hit) : key(p);
    if (!targets.has(id)) targets.set(id,hit);
  }
  const order = [...targets.keys()].sort((a,b) => Number(a.startsWith('ray:'))-Number(b.startsWith('ray:')));
  const i = order.indexOf(key(selected))+1;
  return order.length ? targets.get(order[i % order.length]) : hits[0];
}

// Freeze optical coordinates at pointer-down. A translation moves every
// selected center and focus by exactly the same world-space displacement.
export function focusDrag(items,names) {
  const guides = [], anchors = [], targets = [];
  for (const item of items) {
    const moving = names.includes(item.name);
    const center = {label:item.name,point:item.position,moving};
    if (moving) anchors.push(center);
    if (!item.focal_offsets) continue;
    const axis = new THREE.Vector3(...item.axis).normalize().toArray();
    item.focal_offsets.forEach((distance,i) => {
      const point = item.position.map((v,k)=>v+distance*axis[k]);
      const focus = {label:item.name+(i ? ' F′' : ' F'),point,moving,focus:true};
      guides.push(focus);
      (moving ? anchors : targets).push(focus);
    });
  }
  const grabbed = items.find(item=>item.name===names[0])?.position;
  let held;
  function snap(delta,fixed,axis,project,enabled) {
    if (!enabled || !grabbed || !targets.length || axis === fixed) return held = null;
    const locked = k => axis < 0 ? k === fixed : k !== axis;
    const trialPoint = point => point.map((v,k)=>v+(locked(k) ? 0 : delta[k]));
    const [cx,cy] = project(trialPoint(grabbed));
    let best = null;
    for (const a of anchors) {
      const [x,y] = project(trialPoint(a.point));
      for (const b of targets) {
        const shift = b.point.map((v,k)=>v-a.point[k]);
        if (shift.some((v,k)=>locked(k) && Math.abs(v)>1e-7)) continue;
        const [tx,ty,depth=0] = project(b.point);
        if (Math.abs(depth)>1) continue;
        const distance = Math.hypot(x-tx,y-ty);
        const same = held?.a === a && held.b === b;
        if (distance > (same ? 13 : 8)) continue;
        // A compressed focal region can cover many millimeters in a pixel.
        // Limit the pull at the grabbed item as well as at its optical focus.
        const [sx,sy] = project(grabbed.map((v,k)=>v+shift[k]));
        const gap = Math.max(distance,Math.hypot(cx-sx,cy-sy));
        if (!Number.isFinite(gap) || gap > (same ? 13 : 8)) continue;
        const match = {a,b,gap,delta:shift.map((v,k)=>locked(k) ? 0 : v)};
        if (same) return held = match;
        if (!best || gap < best.gap || (gap === best.gap && a.focus)) best = match;
      }
    }
    return held = best;
  }
  return {guides,snap,get match() { return held; }};
}

export function installDrag({canvas, state, box, pick, select, click, snapDrag, start, move, end}) {
  let active;
  const ray = new THREE.Raycaster();
  const hint = document.getElementById('modehint');
  function point(event, plane, camera) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(2*(event.clientX-rect.left)/rect.width-1,
      1-2*(event.clientY-rect.top)/rect.height), camera);
    return ray.ray.intersectPlane(plane, new THREE.Vector3());
  }
  // Capture before OrbitControls. Right clicks and tools keep their original actions.
  canvas.addEventListener('pointerdown', event => {
    const {view, camera, data, enabled} = state();
    if (!enabled || active || event.button || !event.isPrimary || event.shiftKey || view === 'persp') return;
    const hit = pick(event, true);
    if (!['source','element'].includes(hit?.kind)) {
      if (event.pointerType !== 'touch') box?.(event,data,view);
      return;
    }
    const item = (hit.kind === 'source' ? data.sources : data.elements).find(e => e.name === hit.name);
    if (!Array.isArray(item?.entry?.position) || !item.entry.position.every(Number.isFinite)) return;
    // OrbitControls can leave a tiny tilt at a pole. Use an exact coordinate
    // plane through the grab point so depth stays fixed even during snapping.
    const normal = camera.getWorldDirection(new THREE.Vector3()).round();
    const fixed = normal.toArray().findIndex(v => v !== 0);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal,hit.point);
    const from = point(event,plane,camera);
    if (!from || Math.abs(ray.ray.direction.dot(normal)) < 0.001) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    active = {id:event.pointerId, x:event.clientX, y:event.clientY, hit, plane, fixed, from, view, data,
      direction:ray.ray.direction.clone(),axis:-1};
  },true);
  canvas.addEventListener('pointermove', event => {
    if (event.pointerId !== active?.id) return;
    event.stopImmediatePropagation();
    const {view,data,names,isLocked,members} = state();
    if (active.blocked || view !== active.view || data !== active.data) return;
    if (!active.inputs) {
      if (Math.hypot(event.clientX-active.x,event.clientY-active.y) <= 4) return;
      const moving = names.includes(active.hit.name) ? names : members(active.hit.name);
      if (moving.some(name => isLocked(name))) {
        active.blocked = true;
        hint.textContent = 'Unlock the selection before moving it.';
        hint.style.display = 'block';
        return;
      }
      select(active.hit,true);
      const inputs = Array.from(document.querySelectorAll('#editor input[data-prop="position"]'));
      if (inputs.length !== 3 || !inputs.every(i => Number.isFinite(i.valueAsNumber))) return;
      active.inputs = inputs;
      active.origin = inputs.map(i => i.valueAsNumber);
      if (start(active.hit.name) === false) { active.inputs = null; active.blocked = true; return; }
    }
    // Keep coordinates independent of the original event's modifier state.
    active.pointer = {clientX:event.clientX,clientY:event.clientY,altKey:event.altKey};
    update(active.pointer);
  },true);
  function update(event) {
    if (!active.inputs[0].isConnected) return;
    const {view,camera,place,snapping} = state();
    const {axis,origin,from,fixed} = active;
    let delta;
    if (axis < 0) {
      const to = point(event,active.plane,camera);
      if (!to) return;
      delta = to.sub(from).toArray();
    } else {
      // Intersect a camera-facing plane containing the constrained world axis.
      // Looking down that axis, upward pointer motion increases the hidden value.
      const normal = active.direction.clone().setComponent(axis,0);
      delta = [0,0,0];
      if (normal.length() < .08) {
        const span = camera.isOrthographicCamera ? (camera.top-camera.bottom)/camera.zoom :
          2*camera.position.distanceTo(from)*Math.tan(camera.fov*Math.PI/360);
        delta[axis] = (active.y-event.clientY)*span/canvas.getBoundingClientRect().height;
      } else {
        const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal.normalize(),from);
        const to = point(event,plane,camera);
        if (!to) return;
        delta[axis] = to.sub(from).getComponent(axis);
      }
    }
    const position = view === 'schematic' && axis !== 2 ? unprojectDiagram(place,origin,delta)
      : origin.map((v,i) => v + delta[i]);
    const snap = snapping && !event.altKey;
    const target = snapDrag(position,fixed,snap,axis,origin);
    position.forEach((v,i) => {
      // Restore the other coordinates when switching axes mid-drag.
      if (axis < 0 ? i === fixed : i !== axis) {
        active.inputs[i].value = origin[i];
        return;
      }
      active.inputs[i].value = target ? +target[i].toFixed(8) : snap
        ? +(active.origin[i]+Math.round(v-active.origin[i])).toFixed(9) : +v.toFixed(6);
    });
    const offset = active.inputs.map((el,i) => el.valueAsNumber-origin[i]);
    hint.style.display = 'block';
    hint.textContent = state().focusHint || (axis < 0 ? 'X / Y / Z to constrain Esc to cancel' :
      'XYZ'[axis]+' axis '+(+offset[axis].toFixed(6))+' mm Esc to cancel');
    move(active.hit.name,offset);
    active.inputs[0].dispatchEvent(new Event('input',{bubbles:true}));
  }
  function refreshDrag() {
    if (active?.pointer) update(active.pointer);
  }
  function bypass(event) {
    if (event.key !== 'Alt' || !active?.pointer || event.repeat) return;
    active.pointer.altKey = event.type === 'keydown';
    refreshDrag();
  }
  window.addEventListener('keyup',bypass);
  window.addEventListener('keydown',event => {
    if (event.key === 'Alt') return bypass(event);
    if (!active || event.ctrlKey || event.metaKey || event.isComposing) return;
    const axis = [...'XYZ'].indexOf(event.key.toUpperCase());
    if (axis < 0 && event.key !== 'Escape') return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (event.repeat) return;
    if (event.key === 'Escape') {
      const {id,inputs} = active;
      active = null;
      canvas.releasePointerCapture(id);
      hint.style.display = 'none';
      if (inputs) end(true);
      return;
    }
    active.axis = active.axis === axis ? -1 : axis;
    refreshDrag();
  },true);
  function finish(event) {
    if (event.pointerId !== active?.id) return;
    event.stopImmediatePropagation();
    const {inputs,hit,data,blocked} = active;
    // The pointer can be released before another pointermove reaches us.
    if (inputs && event.type === 'pointerup') update(event);
    active = null;
    hint.style.display = 'none';
    if (inputs) end(event.type !== 'pointerup');
    else if (!blocked && event.type === 'pointerup' && data === state().data) click(hit,event);
  }
  for (const type of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(type,finish,true);
  return refreshDrag;
}

export function designKeys({state, status, save, saveAll, history, remove, moveExactly, groupSelection,
  ungroupSelection, help, search, add, source}) {
  // The clipboard belongs to this workspace, shared only by its same-origin design tabs.
  const host = window.frameElement ? window.parent : window;
  function copy() {
    const {data,names,drafts,groups} = state();
    if (!names.length) return status('Select a source or component first.',true);
    const items = [], surfaces = [];
    for (const name of names) {
      const source = data.sources.find(s => s.name === name);
      const item = source || data.elements.find(el => el.name === name);
      if (!Array.isArray(item?.entry?.position)) return status('Cannot copy '+name+' directly.',true);
      const group = source ? 'sources' : 'elements';
      const entry = structuredClone(item.entry);
      const fields = drafts.get(JSON.stringify([group,name]));
      for (const [prop,values] of Object.entries(fields || {})) {
        if (prop === 'wavelength_nm') {
          try { entry[prop] = wavelengths(values.join(',')); } catch (e) { return status(e.message,true); }
          continue;
        }
        if (values.some(v => v === '' || !Number.isFinite(+v))) return status('Check '+name+' '+prop+'.',true);
        entry[prop] = values.length === 1 ? Number(values[0]) : values.map(Number);
      }
      if (item.stack) {
        entry.mount = {};
        for (const key of ['optic_mount','post','post_holder','base','adapter']) {
          if (item.stack[key]) entry.mount[key] = item.stack[key];
        }
      }
      // Keep the original ownership on the clipboard. The destination design
      // may not contain these optics, and unrelated names can share a prefix.
      if (!source) {
        for (const face of item.surfaces ?? [item]) surfaces.push([face.name,name]);
      }
      items.push({entry,group,...(item.cube_side ? {cubeSide:item.cube_side} : {})});
    }
    return {items,surfaces,groups:groups.filter(unit => unit.length > 1).map(unit => [...unit])};
  }
  function paste(clip) {
    if (!clip?.items?.length || !clip.surfaces) return status('Copy a component first.',true);
    const {data} = state();
    const names = new Set([...data.sources,...data.elements].map(x => x.name));
    for (const name of Object.keys(data.report?.mechanics?.cages || {})) names.add(name);
    for (const name of data.report?.obstacles || []) names.add(name);
    const occupied = new Set(data.elements.flatMap(item => (item.surfaces ?? [item]).map(face => face.name)));
    // One suffix and one translation keep all parts of the copy together.
    const {items,groups,surfaces} = structuredClone(clip);
    let index = 0, suffix;
    const copiedFace = ([face,owner]) => owner+suffix+face.slice(owner.length);
    do { suffix = ++index === 1 ? '_copy' : '_copy'+index; }
    while (items.some(({entry}) => names.has(entry.name+suffix)) ||
      surfaces.some(pair => occupied.has(copiedFace(pair))));
    const renamed = new Map(items.map(({entry}) => [entry.name,entry.name+suffix]));
    const rename = name => renamed.get(name) ?? name;
    const faces = new Map(surfaces.map(pair => [pair[0],copiedFace(pair)]));
    const renameFace = name => faces.get(name) ?? name;
    const offset = copyOffset(data,items,index);
    for (const item of items) {
      const {entry} = item;
      item.name = rename(entry.name);
      item.position = entry.position.map((v,i) => v+offset[i]);
      if (entry.aim) {
        entry.aim.target = renameFace(entry.aim.target);
        if (entry.aim.via) entry.aim.via = entry.aim.via.map(renameFace);
      }
    }
    return save({op:'paste',items,groups:groups.map(unit => unit.map(rename))},data.version);
  }
  function action(key) {
    const {enabled} = state();
    if (key === '?') { help(); return; }
    if (!enabled) return;
    if (key === 'group') return groupSelection();
    if (key === 'ungroup') return ungroupSelection();
    if (key === 'move') return moveExactly();
    if (key === 'delete') return remove();
    if (key === 's') return saveAll();
    if (key === 'z' || key === 'y') return history(key === 'z' ? 'undo' : 'redo');
    if (key === 'f') return search();
    if (key === 'i') return add();
    if (key === 'j') return source();
    if (!['c','d','v'].includes(key)) return;
    if (key === 'v') return paste(host.optomechClipboard);
    const clip = copy();
    if (!clip) return;
    if (key === 'd') return paste(clip);
    host.optomechClipboard = clip;
    status('Copied ' + (clip.items.length === 1 ? clip.items[0].entry.name : clip.items.length+' components'));
  }
  window.addEventListener('keydown',event => {
    if (document.querySelector('dialog:modal,#partDialog[open]') || event.target.closest?.('#mountPanel')) return;
    const key = event.key.toLowerCase();
    const editing = event.target.closest?.('input,textarea,select,[contenteditable]');
    if (!editing && !event.ctrlKey && !event.metaKey && !event.altKey &&
        (key === 'delete' || key === 'backspace') && !document.querySelector(':popover-open')) {
      event.preventDefault();
      if (!event.repeat) action('delete');
      return;
    }
    if (key === '?' && !editing) { event.preventDefault(); action('?'); return; }
    if (!event.metaKey && !event.ctrlKey) return;
    if (editing && !['s','o','l','n'].includes(key)) return;
    if (key === 'g' && !event.altKey && !event.isComposing) {
      event.preventDefault();
      if (!event.repeat) action(event.shiftKey ? 'ungroup' : 'group');
      return;
    }
    if (['o','l','n'].includes(key)) {
      if (!window.frameElement) return;
      event.preventDefault();
      window.parent.workspaceAction(event.shiftKey && key === 'o' ? 'l' : key);
      return;
    }
    if (!['c','d','v','s','z','y','f','i','j'].includes(key)) return;
    event.preventDefault();
    if (!event.repeat) action(key === 'z' && event.shiftKey ? 'y' : key);
  });
  return action;
}
