import * as THREE from 'three';
import { unprojectDiagram } from './interaction.js';

// The placement marker is an approximate envelope. It never enters picking or tracing.
function placementMarker(scene) {
  const marker = new THREE.Group();
  const material = new THREE.MeshBasicMaterial({color:0x68dafa, transparent:true, opacity:.45,
    depthTest:false, depthWrite:false, side:THREE.DoubleSide});
  const round = new THREE.Mesh(new THREE.CylinderGeometry(.5,.5,1,48).rotateX(Math.PI/2),material);
  const box = new THREE.Mesh(new THREE.BoxGeometry(),material);
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(0,0,1),new THREE.Vector3(),1,0x9cecff);
  marker.add(round,box,arrow);
  marker.traverse(obj => {obj.renderOrder = 100;});
  return (pose,width,height,depth,rectangular) => {
    if (!pose) { marker.removeFromParent(); return; }
    if (!marker.parent) scene.add(marker);
    round.visible = !rectangular;
    box.visible = rectangular;
    (rectangular ? box : round).scale.set(height,width,depth);
    marker.position.set(...pose.position);
    marker.rotation.set(0,Math.PI/2-pose.pitch,pose.yaw,'ZYX');
    arrow.setLength(Math.max(depth*.65+4,width*.55,6));
  };
}

// Snap to a visible segment. On the schematic only the chief ray represents
// a traced path. The marginal lines there are illustrative.
function benchPose(api,event,position,fixed = null,axisLock = -1) {
  const {view,camera,place,diagram,rayLines,rayIndex,rays,snapping = true,names = []} = api.bench();
  const rect = api.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(2*(event.clientX-rect.left)/rect.width-1,
    1-2*(event.clientY-rect.top)/rect.height),camera);
  // Looking straight along a constrained axis, every depth projects to
  // the same pixel. Leave that gesture to the drag's numerical step.
  if (axisLock >= 0 && ray.ray.direction.clone().setComponent(axisLock,0).length() < .08) return null;
  const schematic = view === 'schematic', lines = schematic ? diagram : rayLines;
  const origin = new THREE.Vector3(...place(position));
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(
    new THREE.Vector3(0,0,1),origin);
  const free = ray.ray.intersectPlane(plane,new THREE.Vector3());
  if (snapping && !event.altKey) {
    const moving = fixed === null ? [] : names;
    const locked = axisLock >= 0 ? [0,1,2].filter(i => i !== axisLock) : fixed === null ? [] : [fixed];
    const allowed = point => locked.every(i => Math.abs(point[i]-position[i]) <= 1e-5);
    const foci = fixed === null ? api.focusTargets?.() : null;
    const feature = featureSnap(api.data?.(),{ray:ray.ray,camera,place,view,rect,event,moving,locked,allowed,position,foci});
    if (feature?.target === 'centre' || feature?.target === 'focus') return feature;
    const span = camera.isOrthographicCamera ? (camera.top-camera.bottom)/camera.zoom :
      2*camera.position.distanceTo(free || origin)*Math.tan(camera.fov*Math.PI/360);
    // Raycaster sorts by depth. Rank candidates in screen pixels instead,
    // retaining the frontmost segment when projections coincide.
    ray.params.Line.threshold = 10*span/rect.height;
    let best, closest = feature?.target === 'hole' ? feature.distance : 8;
    // Compressing X and Y independently can move a physical crossing away
    // from the straight schematic line. Test those few chief rays directly.
    const direct = schematic && axisLock >= 0;
    const hits = !lines ? [] : direct ? lines.userData.rows : ray.intersectObject(lines);
    for (const hit of hits) {
      const i = direct ? null : hit.index/2;
      const row = direct ? hit : schematic ? lines.userData.rows[i] : rays.segments[rayIndex[i]];
      if (!row || (schematic && row[8] !== 0)) continue;
      if (moving.length) {
        const source = schematic ? row[7] : rays.rays[rays.seg_info[rayIndex[i]][0]]?.[0];
        if (moving.includes(rays.sources[source]?.name)) continue;
      }
      // A ray crossing a fixed coordinate has only one possible contact.
      // Rank the intersection itself by its screen distance.
      // Use the largest change for stability on nearly parallel segments.
      let cross, t;
      for (const j of locked) {
        const change = Math.abs(row[j+3]-row[j]);
        if (change > 1e-8 && (cross === undefined || change > Math.abs(row[cross+3]-row[cross]))) cross = j;
      }
      let candidate;
      if (cross !== undefined || direct) {
        const k = cross ?? axisLock, change = row[k+3]-row[k];
        if (Math.abs(change) < 1e-8) continue;
        t = (position[k]-row[k])/change;
        // Parallel segments allow any point along their shared interval.
        if (cross === undefined) t = Math.max(0,Math.min(1,t));
        else if (t < 0 || t > 1) continue;
        const world = [0,1,2].map(j => row[j]+t*(row[j+3]-row[j]));
        if (!allowed(world)) continue;
        candidate = new THREE.Vector3(...place(world));
      }
      const screen = (candidate || hit.point.clone()).project(camera);
      if (screen.z < -1 || screen.z > 1) continue;
      const x = (screen.x+1)*rect.width/2, y = (1-screen.y)*rect.height/2;
      const distance = Math.hypot(x+rect.left-event.clientX,y+rect.top-event.clientY);
      if (distance >= closest) continue;
      if (candidate) {
        closest = distance;
        best = {segment:row,t,x,y};
        continue;
      }
      const start = row.slice(0,3), end = row.slice(3,6);
      const axis = new THREE.Vector3(...end).sub(new THREE.Vector3(...start));
      if (axis.lengthSq()<1e-12) continue;
      const a = new THREE.Vector3(...place(start)), b = new THREE.Vector3(...place(end));
      if (a.distanceToSquared(b)<1e-12) continue;
      t = new THREE.Line3(a,b).closestPointToPointParameter(hit.point,true);
      if (schematic) {
        // Invert compressed gaps along the dominant displayed axis. Preserve
        // collinearity in world coordinates, even on oblique folded paths.
        const k = diagramAxis(b.x-a.x,b.y-a.y);
        if (Math.abs(end[k]-start[k]) < 1e-10) continue;
        const point = unprojectDiagram(place,start,hit.point.clone().sub(a).toArray());
        t = Math.max(0, Math.min(1,(point[k]-start[k])/(end[k]-start[k])));
      }
      if (fixed !== null && !allowed(start.map((v,j) => v+t*(end[j]-v)))) continue;
      closest = distance;
      best = {segment:row,t,x,y};
      if (schematic && fixed !== null) {
        // Existing optics move in the table projection, not the catalogue's
        // straight-line preview. Keep the cue centred on the moving optic.
        const world = start.map((v,j) => v+t*(end[j]-v));
        const centre = new THREE.Vector3(...place(world)).project(camera);
        best.x = (centre.x+1)*rect.width/2;
        best.y = (1-centre.y)*rect.height/2;
      }
    }
    if (best || feature) return best || feature;
  }
  if (!free) return null;
  return {position:schematic ? unprojectDiagram(place,position,free.sub(origin).toArray()) : free.toArray()};
}

// Evaluate distances in CSS pixels so all zoom levels have the same snap radius.
// Resolve a point before an axis: otherwise an exact centre is nearly impossible
// to acquire when the component sits on a beam.
function featureSnap(data,{ray,camera,place,view,rect,event,moving,locked,allowed,position,foci}) {
  if (!data) return;
  let best;
  function offer(target,point,reference,offset,indicator = point,focus) {
    if (!allowed(point)) return;
    const screen = new THREE.Vector3(...place(indicator)).project(camera);
    if (screen.z < -1 || screen.z > 1) return;
    const x = (screen.x+1)*rect.width/2, y = (1-screen.y)*rect.height/2;
    const distance = Math.hypot(x+rect.left-event.clientX,y+rect.top-event.clientY);
    if (distance < (best?.distance ?? 8)) best = {target,position:point,reference,offset,x,y,distance,focus};
  }
  for (const focus of foci || []) offer('focus',focus.position,null,null,focus.indicator,focus);
  const items = [...data.sources,...data.elements].filter(item => !moving.includes(item.name));
  for (const item of items) offer('centre',item.position,item.name,0);
  if (best) return best;

  // Use only the real board's finite grid. Catalogue clicks land on the plate,
  // while XY drags test the centre above a hole. Both retain the optical height.
  const table = data.table;
  if (table && view !== 'schematic' && (!locked.length || locked.includes(2))) {
    const z = locked.length ? position[2] : table.top_z;
    const foot = ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,0,1),-z),new THREE.Vector3());
    if (foot) {
      const index = table.first_hole.map((v,i) => Math.round((foot.getComponent(i)-v)/table.pitch));
      if (index.every((n,i) => n >= 0 && n < table.holes[i])) {
        const xy = index.map((n,i) => table.first_hole[i]+n*table.pitch);
        offer('hole',[...xy,position[2]],null,null,[...xy,z]);
      }
    }
    if (best) return best;
  }

  // The closest point on the infinite component axis to the camera ray.
  // The schematic is a nonlinear map, so invert it before projecting in XY.
  const cursor = view === 'schematic' && unprojectDiagram(place,position,
    ray.origin.clone().sub(new THREE.Vector3(...place(position))).toArray());
  for (const item of items) {
    const axis = new THREE.Vector3(...item.axis);
    const direction = ray.direction;
    const lateral = axis.clone().addScaledVector(direction,-axis.dot(direction));
    if (lateral.lengthSq() < 1e-12) continue;
    const delta = (cursor ? new THREE.Vector3(...cursor) : ray.origin.clone()).sub(new THREE.Vector3(...item.position));
    let offset = delta.dot(lateral)/lateral.lengthSq();
    // A constrained drag can meet an inclined axis at just one point.
    const cross = locked.find(i => Math.abs(item.axis[i]) > 1e-8);
    if (cross !== undefined) offset = (position[cross]-item.position[cross])/item.axis[cross];
    offer('axis',item.position.map((v,i) => v+offset*item.axis[i]),item.name,offset);
  }
  return best;
}

// Offer each real focus as a placement point. For a new lens also offer
// the center positions that make one of its foci coincide with that point.
function catalogFoci(guides,axis,offsets,anchor) {
  return guides.flatMap(guide => {
    const at = i => {
      const position = guide.point.map((v,k)=>v-offsets[i]*axis[k]);
      return {guide,position,label:(i ? 'Rear focus F′' : 'Front focus F')+' ↔ '+guide.label};
    };
    if (offsets && anchor !== 'center') return [{...at(+anchor),indicator:guide.point}];
    const center = {guide,position:guide.point,label:'Center ↔ '+guide.label};
    return offsets ? [center,at(0),at(1)] : [center];
  });
}

function diagramAxis(dx,dy) {
  return Math.abs(dx)>Math.abs(dy) ? 0 : 1;
}

// Invert the same displayed coordinate as benchPose. The renderer joins the
// projected endpoints with a straight line, whereas independently compressing
// both coordinates at an intermediate point can put it well off that line.
function previewPoint({view,place},point,ray) {
  const projected = place(point);
  if (view !== 'schematic' || !ray) return projected;
  const a = place(ray.position);
  const b = place(ray.position.map((v,i) => v+ray.axis[i]*ray.length));
  const k = diagramAxis(b[0]-a[0],b[1]-a[1]);
  if (Math.abs(b[k]-a[k]) < 1e-10) return projected;
  const u = (projected[k]-a[k])/(b[k]-a[k]);
  return a.map((v,i) => v+u*(b[i]-v));
}

// Use physical distance even when the schematic has compressed the ray.
function rayReference({segment,t}) {
  const position = segment.slice(0,3);
  const delta = position.map((x,i) => segment[i+3]-x);
  const length = Math.hypot(...delta);
  return {position,axis:delta.map(x => x/length),length,distance:t*length};
}

export { benchPose, catalogFoci, placementMarker, previewPoint, rayReference };
