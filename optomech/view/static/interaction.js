import * as THREE from 'three';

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

export function installDrag({canvas, state, pick, select, click, snapDrag, start, move, end}) {
  let active;
  const ray = new THREE.Raycaster();
  function point(event, plane, camera) {
    const rect = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(2*(event.clientX-rect.left)/rect.width-1,
      1-2*(event.clientY-rect.top)/rect.height), camera);
    return ray.ray.intersectPlane(plane, new THREE.Vector3());
  }
  // Capture before OrbitControls. Empty space, right clicks and tools keep their original actions.
  canvas.addEventListener('pointerdown', event => {
    const {view, camera, data, enabled} = state();
    if (!enabled || active || event.button || !event.isPrimary || event.shiftKey) return;
    const hit = pick(event, true);
    if (!['source','element'].includes(hit?.kind)) return;
    const item = (hit.kind === 'source' ? data.sources : data.elements).find(e => e.name === hit.name);
    if (!Array.isArray(item?.entry?.position) || !item.entry.position.every(Number.isFinite)) return;
    const normal = view === 'side' ? new THREE.Vector3(0,1,0) : new THREE.Vector3(0,0,1);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal,hit.point);
    const from = point(event,plane,camera);
    if (!from || Math.abs(ray.ray.direction.dot(normal)) < 0.001) return;
    event.stopImmediatePropagation();
    canvas.setPointerCapture(event.pointerId);
    active = {id:event.pointerId, x:event.clientX, y:event.clientY, hit, plane, from, view, data};
  },true);
  canvas.addEventListener('pointermove', event => {
    if (event.pointerId !== active?.id) return;
    event.stopImmediatePropagation();
    const {view,camera,place,data,snapping} = state();
    if (view !== active.view || data !== active.data) return;
    if (!active.inputs) {
      if (Math.hypot(event.clientX-active.x,event.clientY-active.y) <= 4) return;
      select(active.hit,true);
      const inputs = Array.from(document.querySelectorAll('#editor input[data-prop="position"]'));
      if (inputs.length !== 3 || !inputs.every(i => Number.isFinite(i.valueAsNumber))) return;
      active.inputs = inputs;
      active.origin = inputs.map(i => i.valueAsNumber);
      start();
    }
    const to = point(event,active.plane,camera);
    if (!to || !active.inputs[0].isConnected) return;
    const delta = to.sub(active.from).toArray();
    const fixed = view === 'side' ? 1 : 2;
    const position = view === 'schematic' ? unprojectDiagram(place,active.origin,delta)
      : active.origin.map((v,i) => v + delta[i]);
    const snap = snapping && !event.altKey;
    const target = snapDrag(position,fixed,snap && active.hit.kind === 'element');
    position.forEach((v,i) => {
      if (i === fixed) return;
      active.inputs[i].value = target ? +target[i].toFixed(8) : snap
        ? +(active.origin[i]+Math.round(v-active.origin[i])).toFixed(9) : +v.toFixed(6);
    });
    move(active.hit.name, active.inputs.map((el,i) => el.valueAsNumber-active.origin[i]));
    active.inputs[0].dispatchEvent(new Event('input',{bubbles:true}));
  },true);
  function finish(event) {
    if (event.pointerId !== active?.id) return;
    event.stopImmediatePropagation();
    const {inputs,hit,data} = active;
    active = null;
    if (inputs) end(event.type !== 'pointerup');
    else if (event.type === 'pointerup' && data === state().data) click(hit,event);
  }
  for (const type of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(type,finish,true);
}

export function designKeys({state, status, save, saveAll, history, remove, help, search, add, source}) {
  // The clipboard belongs to this workspace, shared only by its same-origin design tabs.
  const host = window.frameElement ? window.parent : window;
  function copy() {
    const {item,group} = state();
    if (!item?.entry?.position) { status('Select a source or component first.',true); return null; }
    const entry = structuredClone(item.entry);
    if (item.stack) {
      entry.mount = {};
      for (const key of ['optic_mount','post','post_holder','base','adapter']) {
        if (item.stack[key]) entry.mount[key] = item.stack[key];
      }
    }
    return {entry,group};
  }
  function paste(clip) {
    if (!clip) { status('Copy a component first.',true); return; }
    const {data, view} = state();
    const names = [...data.sources,...data.elements].map(x => x.name);
    const {entry,group} = clip;
    let i = 1, name;
    do { name = entry.name + '_copy' + (i === 1 ? '' : i); i++; } while (names.includes(name));
    const position = entry.position.slice();
    position[view === 'side' ? 2 : 1] += 10*(i-1);
    save({op:'paste',entry,group,name,position},data.version);
  }
  function action(key) {
    const {enabled,dirty} = state();
    if (key === '?') { help(); return; }
    if (!enabled) return;
    if (key === 'delete') return remove();
    if (key === 's') return saveAll();
    if (key === 'z' || key === 'y') return history(key === 'z' ? 'undo' : 'redo');
    if (key === 'f') return search();
    if (key === 'i') return add();
    if (key === 'j') return source();
    if (!['c','d','v'].includes(key)) return;
    if (dirty) { status('Save or reset pending changes before copying or pasting.',true); return; }
    if (key === 'v') return paste(host.optomechClipboard);
    const clip = copy();
    if (!clip) return;
    if (key === 'd') return paste(clip);
    host.optomechClipboard = clip;
    status('Copied ' + clip.entry.name);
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
