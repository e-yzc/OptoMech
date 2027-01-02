import * as THREE from 'three';

const clamp = (x, limit) => Math.max(4, Math.min(x, limit - 4));
const overlaps = (a,b) => a.left < b.right+4 && b.left < a.right+4 && a.top < b.bottom+4 && b.top < a.bottom+4;

// Positions are CSS pixels relative to the component's projected origin. Never
// change the scene coordinates used for selection, measurements or ray tracing.
export function movableLabels(stage, boxOf) {
  const items = [], projection = new THREE.Matrix4(), previous = new THREE.Matrix4();
  let dirty = true, width, height;
  const svg = tag => document.createElementNS('http://www.w3.org/2000/svg',tag);
  const leaders = svg('svg');
  leaders.setAttribute('aria-hidden','true');
  leaders.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
  stage.querySelector('#labels').prepend(leaders);

  function connect(item,x,y,rect) {
    // Terminate at the nearest label edge, even when it is clamped to the viewport.
    const endX = Math.max(rect.left,Math.min(x,rect.right));
    const endY = Math.max(rect.top,Math.min(y,rect.bottom));
    if ((!item.offset && !item.dimension) || Math.hypot(x-endX,y-endY) < 2) {
      item.leader?.remove();
      return;
    }
    if (!item.leader) {
      const line = svg('line'), dot = svg('circle');
      line.setAttribute('stroke','currentColor');
      dot.setAttribute('fill','currentColor');
      dot.setAttribute('r','2.5');
      item.leader = svg('g');
      if (!item.dimension) item.leader.dataset.component = item.name;
      item.leader.style.cssText = 'color:#a8d6fd;filter:drop-shadow(0 1px 1px #000)';
      item.leader.append(line,dot);
    }
    if (!item.leader.parentNode) leaders.append(item.leader);
    item.leader.setAttribute('transform',`translate(${x} ${y})`);
    const line = item.leader.firstChild;
    line.setAttribute('x2',endX-x);
    line.setAttribute('y2',endY-y);
  }

  function attach(caption, name, file, view) {
    const key = 'optomech:label:' + JSON.stringify([location.pathname,file,view,name]);
    const node = caption.element;
    node.dataset.component = name;
    Object.assign(node.style, {pointerEvents:'auto',touchAction:'none',cursor:'grab',userSelect:'none'});
    node.title = 'Drag label to move Double-click to reset';
    const item = {name,caption, node, point:new THREE.Vector3(), dx:0, dy:0};
    items.push(item);
    dirty = true;
    try {
      const xy = JSON.parse(localStorage.getItem(key));
      if (Array.isArray(xy) && xy.length === 2 && xy.every(Number.isFinite)) item.offset = xy;
    } catch { /* Browser storage may be disabled. */ }
    function persist() {
      try {
        if (item.offset) localStorage.setItem(key,JSON.stringify(item.offset));
        else localStorage.removeItem(key);
      } catch { /* Keep the position for this view. */ }
    }
    let drag;
    node.onpointerdown = e => {
      if (e.button || !e.isPrimary) return;
      node.setPointerCapture(e.pointerId);
      node.style.cursor = 'grabbing';
      drag = {id:e.pointerId,x:e.clientX,y:e.clientY,dx:item.dx,dy:item.dy,original:item.offset};
    };
    node.onpointermove = e => {
      if (drag?.id !== e.pointerId) return;
      const dx = e.clientX-drag.x, dy = e.clientY-drag.y;
      if (!drag.moved && Math.hypot(dx,dy) < 3) return;
      drag.moved = true;
      item.offset = [drag.dx+dx,drag.dy+dy];
      dirty = true;
    };
    node.onpointerup = node.onpointercancel = node.onlostpointercapture = e => {
      if (drag?.id !== e.pointerId) return;
      if (e.type !== 'pointerup') item.offset = drag.original;
      else if (drag.moved) persist();
      drag = null;
      node.style.cursor = 'grab';
      dirty = true;
    };
    node.ondblclick = () => { item.offset = null; persist(); dirty = true; };
  }

  // Rebuild only the transient dimension labels. Their physical anchor and
  // measured value stay fixed as the camera moves and projected points coincide.
  function setDimensions(captions) {
    for (let k=items.length-1; k>=0; k--) {
      if (!items[k].dimension) continue;
      items[k].leader?.remove();
      items.splice(k,1);
    }
    for (const caption of captions) {
      items.push({caption,node:caption.element,dimension:true,point:new THREE.Vector3()});
    }
    dirty = true;
  }

  function layout(camera) {
    if (!items.length) return;
    projection.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    if (!dirty && width === stage.clientWidth && height === stage.clientHeight && previous.equals(projection) &&
        items.every(i => i.point.equals(i.caption.position))) return;
    dirty = false;
    previous.copy(projection);
    width = stage.clientWidth;
    height = stage.clientHeight;
    const occupied = [], visible = [];
    const warning = stage.querySelector('#beamBlock');
    if (warning && !warning.hidden && warning.offsetWidth) {
      occupied.push({left:warning.offsetLeft, top:warning.offsetTop,
        right:warning.offsetLeft+warning.offsetWidth, bottom:warning.offsetTop+warning.offsetHeight});
    }
    for (const i of items) {
      i.point.copy(i.caption.position);
      if (i.caption.visible === false) {
        i.leader?.remove();
        continue;
      }
      const pos = i.point.clone().applyMatrix4(projection);
      const box = i.dimension ? new THREE.Box3(i.point.clone(),i.point.clone()) : boxOf(i.name);
      // A collimated source is drawn as a point. Keep its label beyond the
      // projected beam, without enlarging its hit target or selection box.
      if (i.caption.userData.beamRadius) box.expandByScalar(i.caption.userData.beamRadius);
      box.applyMatrix4(projection);
      const bounds = {left:(1+box.min.x)*width/2, right:(1+box.max.x)*width/2,
        top:(1-box.max.y)*height/2, bottom:(1-box.min.y)*height/2};
      if (!i.dimension && !box.isEmpty()) occupied.push(bounds);
      const x = (1+pos.x)*width/2, y = (1-pos.y)*height/2;
      const hidden = !Number.isFinite(x+y+pos.z) || x < 0 || x > width || y < 0 || y > height || Math.abs(pos.z) > 1;
      i.node.style.visibility = hidden ? 'hidden' : '';
      if (hidden) i.leader?.remove();
      else visible.push({i,bounds,x,y,w:i.node.offsetWidth,h:i.node.offsetHeight});
    }
    // Reserve manually placed labels first. Automatically stack above or below
    // the actual projected geometry, including mounts and the scaled schematic.
    const priority = i => i.dimension ? 2 : i.offset ? 0 : 1;
    visible.sort((a,b) => priority(a.i)-priority(b.i));
    for (const {i,bounds:b,x,y,w,h} of visible) {
      function rect(cx,cy) {
        const left = clamp(cx-w/2,width-w), top = clamp(cy-h/2,height-h);
        return {left,top,right:left+w,bottom:top+h};
      }
      let chosen;
      if (i.offset) chosen = rect(x+i.offset[0],y+i.offset[1]);
      else {
        const above = Math.min(y,b.top)-10-h/2, below = Math.max(y,b.bottom)+10+h/2;
        const candidates = [];
        for (let k=0; k<6; k++) {
          candidates.push(rect(x,above-k*(h+5)),rect(x,below+k*(h+5)));
          if (k===0) candidates.push(rect(b.right+10+w/2,y),rect(b.left-10-w/2,y));
          if (i.dimension) for (const side of [1,-1]) {
            const cx = x+side*(w/2+28+k*12);
            candidates.push(rect(cx,above-k*(h+5)),rect(cx,below+k*(h+5)));
          }
        }
        chosen = candidates.find(r => !occupied.some(other => overlaps(r,other))) || candidates[0];
      }
      occupied.push(chosen);
      connect(i,x,y,chosen);
      i.dx = chosen.left+w/2-x;
      i.dy = chosen.top+h/2-y;
      i.node.style.translate = i.dx+'px '+i.dy+'px';
    }
  }
  return {attach,setDimensions,layout,clear() { items.length = 0; leaders.replaceChildren(); },invalidate() { dirty = true; }};
}
