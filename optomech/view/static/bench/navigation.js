import * as THREE from 'three';

// Outward normals and screen-up directions in bench coordinates.
export const planes = {
  top:    [[0,0,1], [0,1,0]],
  bottom: [[0,0,-1],[0,1,0]],
  front:  [[0,-1,0],[0,0,1]],
  back:   [[0,1,0], [0,0,1]],
  right:  [[1,0,0], [0,0,1]],
  left:   [[-1,0,0],[0,0,1]]
};
export function planeSize(size,view) {
  if (!planes[view]) return size;
  const [normal,up] = planes[view];
  const along = v => Math.abs(size.dot(v));
  const vertical = new THREE.Vector3(...up);
  return {x:along(vertical.clone().cross(new THREE.Vector3(...normal))),y:along(vertical)};
}

export function viewCube(root,choose) {
  const faces = Object.entries(planes).map(([name,[normal,up]]) => {
    const n = new THREE.Vector3(...normal), u = new THREE.Vector3(...up);
    const button = document.createElement('button');
    button.type = 'button';
    button.style.setProperty('--axis',n.x ? '#ff9289' : n.y ? '#83e2ac' : '#8acaff');
    button.onclick = () => choose(button.dataset.plane);
    root.append(button);
    const axis = (n.x || n.y || n.z) < 0 ? '−' : '+';
    return {name,n,u,r:u.clone().cross(n),button,axis:axis+(n.x ? 'X' : n.y ? 'Y' : 'Z')};
  });
  const previous = new THREE.Quaternion(0,0,0,0);
  let last;
  return (camera,view) => {
    if (last === view && previous.equals(camera.quaternion)) return;
    last = view;
    const inverse = previous.copy(camera.quaternion).clone().invert();
    const project = v => v.clone().applyQuaternion(inverse);
    const flat = view !== 'persp';
    for (const {name,n,u,r,button,axis} of faces) {
      const dir = project(n), right = project(r), up = project(u);
      const adjacent = flat && Math.abs(dir.z) < .5;
      button.hidden = !adjacent && dir.z < .04;
      if (button.hidden) continue;
      const active = view === name;
      const target = active ? faces.find(f => f.n.dot(n) < 0).name : name;
      button.dataset.plane = target;
      button.setAttribute('aria-label',target+' view');
      button.title = (active ? 'Flip to ' : 'View from ')+target;
      button.className = adjacent ? 'cubeEdge' : active ? 'cubeFace active' : 'cubeFace';
      if (adjacent) {
        button.textContent = axis;
        button.style.transform = 'translate('+dir.x*38+'px,'+(-dir.y*38)+'px)';
      } else {
        button.textContent = view === 'schematic' ? 'XY' : name;
        button.style.transform = 'matrix('+[right.x,-right.y,-up.x,up.y,dir.x*26,-dir.y*26].join(',')+')';
      }
    }
  };
}

// Start only on background. A short press still goes to the normal ray/blank click handler.
export function boxSelection(canvas,box,commit) {
  let start;
  function bounds(e) {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX-rect.left, y = e.clientY-rect.top;
    return {left:Math.min(start.x,x),top:Math.min(start.y,y),
      width:Math.abs(x-start.x),height:Math.abs(y-start.y)};
  }
  function cancel() {
    const id = start.id;
    start = null;
    box.hidden = true;
    if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
  }
  window.addEventListener('keydown',e => {
    if (start && e.key === 'Escape') {
      e.stopImmediatePropagation();
      cancel();
    }
  },true);
  canvas.addEventListener('pointermove',e => {
    if (e.pointerId !== start?.id) return;
    const area = bounds(e);
    if (box.hidden && Math.hypot(area.width,area.height) <= 4) return;
    box.hidden = false;
    for (const [key,value] of Object.entries(area)) box.style[key] = value+'px';
  },true);
  for (const type of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(type,e => {
    if (e.pointerId !== start?.id) return;
    const area = bounds(e), {add,data} = start;
    const moved = !box.hidden || Math.hypot(area.width,area.height) > 4;
    cancel();
    if (type === 'pointerup' && moved) {
      e.stopImmediatePropagation();
      commit(area,add,data);
    }
  },true);
  return (e,data) => {
    e.stopImmediatePropagation();
    const rect = canvas.getBoundingClientRect();
    start = {id:e.pointerId,x:e.clientX-rect.left,y:e.clientY-rect.top,add:e.ctrlKey || e.metaKey,data};
    canvas.setPointerCapture(e.pointerId);
  };
}
