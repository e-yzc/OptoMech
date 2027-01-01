import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { unprojectDiagram } from './interaction.js';
import { catalogPreferences, catalogScope } from './catalog.js';

// Render a single selected catalog solid. A slow response must never replace a newer selection.
function modelPreview({ $, getJSON }) {
  let scene, renderer, camera, controls, mesh, current, generation = 0;
  const panel = $('preview'), canvas = $('model'), note = $('modelStatus');
  function render() { renderer.render(scene, camera); }
  function init() {
    renderer = new THREE.WebGLRenderer({canvas, antialias:true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x0d141e);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(33, 1, .01, 10000);
    camera.up.set(0, 0, 1);
    controls = new OrbitControls(camera, canvas);
    controls.enablePan = false;
    controls.addEventListener('change', render);
    scene.add(new THREE.HemisphereLight(0xd6ebff, 0x4e607b, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2.5);
    light.position.set(4, -3, 5);
    scene.add(light);
    new ResizeObserver(() => {
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
      camera.aspect = canvas.clientWidth / canvas.clientHeight;
      camera.updateProjectionMatrix();
      render();
    }).observe(canvas);
  }
  async function update() {
    const id = ++generation;
    if (mesh) {
      scene.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.dispose();
      mesh = null;
      render();
    }
    note.textContent = '';
    if (!panel.open || !current || !$('partDialog').open) return;
    note.textContent = 'Building ' + current + '…';
    try {
      await new Promise(resolve => setTimeout(resolve, 130));
      if (id !== generation) return;
      const data = await getJSON('./api/model?part=' + encodeURIComponent(current));
      if (id !== generation) return;
      if (!renderer) init();
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.positions, 3));
      geometry.setIndex(data.indices);
      geometry.center();
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color:0x82bce6, side:THREE.DoubleSide, roughness:.45}));
      scene.add(mesh);
      camera.position.set(1, -1.4, 1.1).setLength(geometry.boundingSphere.radius * 4.2);
      controls.update();
      render();
      note.textContent = current + ' Engine model Drag to orbit';
    } catch (error) { if (id === generation) note.textContent = error.message; }
  }
  panel.ontoggle = update;
  $('partDialog').addEventListener('close', () => { current = null; update(); });
  return part => { current = part; update(); };
}

const hardwareKinds = new Set(['mount','post','post_holder','base','adapter','breadboard']);
const sourceField = {collimated:'diameter', gaussian:'waist_diameter', point:'half_angle_deg'};
function size(p) {
  if (p.cube_side) return p.cube_side + ' mm cube';
  if (p.diameter) return 'Ø ' + p.diameter + ' mm';
  if (p.size) return p.size.join(' × ') + ' mm';
  return '';
}
const coating = p => p.coating || 'Unspecified';
const kind = p => p.kind === 'block' ? 'iris / stop' : p.kind.replaceAll('_',' ');

function matchesFocalLength(p,min,max) {
  if (!Number.isFinite(min) && !Number.isFinite(max)) return true;
  return p.kind === 'lens' && Number.isFinite(p.efl) &&
    (!Number.isFinite(min) || p.efl >= min) && (!Number.isFinite(max) || p.efl <= max);
}
function sortParts(rows,sort) {
  if (!sort) return;
  const key = sort.replace(/^-/,'');
  const value = p => key === 'wavelength' ? (p.wavelength_range_nm || p.coating_lines_nm)?.[0] : p[key];
  rows.sort((a,b) => {
    const x=value(a), y=value(b);
    if (x == null || y == null) return Number(x == null)-Number(y == null);
    return (sort.startsWith('-') ? -1 : 1) *
      (typeof x === 'number' ? x-y : String(x).localeCompare(String(y),undefined,{numeric:true}));
  });
}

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

export function picker(api) {
  const { $, h, getJSON, data, save, status } = api;
  const preview = modelPreview(api);
  let parts, optics, version, mode, selected, suggested, references, loading = false, busy = false;
  let replacement;
  const dialog = $('partDialog'), form = $('partForm'), list = $('partChoice');
  const marker = placementMarker(api.scene);
  const option = (value, text) => h('option', {value, text});
  const number = id => $(id).valueAsNumber;
  const position = () => ['X','Y','Z'].map(k => number('part'+k));
  const cue = $('snapCue');
  let guides = [], offsets = null, hoverFocus, placedFocus, requestId = 0;
  const anchor = $('focusAnchor');
  api.focusTargets = () => {
    const yaw = number('partYaw')*Math.PI/180, pitch = number('partPitch')*Math.PI/180;
    if (![yaw,pitch].every(Number.isFinite)) return [];
    const axis = [Math.cos(yaw)*Math.cos(pitch),Math.sin(yaw)*Math.cos(pitch),Math.sin(pitch)];
    return catalogFoci(guides,axis,offsets,anchor.value);
  };
  let hoverFrame;
  function clearCue() {
    cancelAnimationFrame(hoverFrame);
    cue.hidden = true;
    if (hoverFocus) { hoverFocus = null; refresh(); }
  }
  function showCue(hit) {
    if (hit?.focus) {
      hoverFocus = hit.focus;
      refresh();
    }
    cue.hidden = !hit?.segment && !hit?.target;
    if (cue.hidden) return;
    cue.style.left = hit.x+'px';
    cue.style.top = hit.y+'px';
  }
  let pointer, altDown = false;
  function hover() {
    clearCue();
    if (replacement || !dialog.open || !pointer || altDown || busy || !api.bench().snapping) return;
    hoverFrame = requestAnimationFrame(() => {
      const start = position();
      if (start.every(Number.isFinite)) showCue(benchPose(api,pointer,start));
    });
  }
  api.canvas.addEventListener('pointermove',event => {
    if (!dialog.open) return;
    // Retain the location separately from the pointer event's stale modifiers.
    pointer = event.buttons ? null : {clientX:event.clientX,clientY:event.clientY};
    altDown = event.altKey;
    hover();
  });
  for (const type of ['pointerleave','pointerdown','wheel']) api.canvas.addEventListener(type,() => {
    pointer = null;
    clearCue();
  });
  window.addEventListener('keydown',e => {
    if (e.key === 'Alt') { altDown = true; clearCue(); }
  });
  window.addEventListener('keyup',e => {
    if (e.key === 'Alt') { altDown = false; if (dialog.open) hover(); }
  });
  function refresh() {
    const point = position(), yaw = number('partYaw')*Math.PI/180, pitch = number('partPitch')*Math.PI/180;
    if (replacement || !dialog.open || ![...point,yaw,pitch].every(Number.isFinite) || (mode==='optic' && !selected)) return marker(null);
    const p = mode==='optic' ? selected : {};
    const monitor = mode==='monitor', rect = monitor ? $('shape').value==='rect' : !!(p.cube_side || p.size);
    const width = monitor ? number('planeWidth') : p.diameter || p.cube_side || p.size?.[0] || 10;
    const height = monitor && rect ? number('planeHeight') : p.size?.[1] || width;
    if (!(width>0 && height>0)) return marker(null);
    const centre = previewPoint(api.bench(),hoverFocus?.position || point,!hoverFocus && reference.value === 'ray' ? segment : null);
    marker({position:centre,yaw,pitch},width,height,p.cube_side || p.thickness || 2,rect);
  }
  function pose({position,axis},hint) {
    placedFocus = null;
    ['X','Y','Z'].forEach((k,i) => $('part'+k).value = +position[i].toFixed(8));
    if (axis) {
      $('partYaw').value = +(Math.atan2(axis[1],axis[0])*180/Math.PI).toFixed(8);
      $('partPitch').value = +(Math.atan2(axis[2],Math.hypot(axis[0],axis[1]))*180/Math.PI).toFixed(8);
    }
    $('placementHint').textContent = hint;
    refresh();
  }
  const reference = $('partReference'), offset = $('partOffset');
  let segment;
  function offsetRange(ray) {
    $('offsetLabel').textContent = ray ? 'From ray start (mm)' : 'Axial offset (mm)';
    if (ray) {
      offset.min = '0';
      offset.max = String(ray.length);
    } else {
      offset.removeAttribute('min');
      offset.removeAttribute('max');
    }
  }
  function absolute() {
    placedFocus = null;
    reference.value = '';
    offsetRange(null);
    offset.disabled = true;
    const {view,snapping} = api.bench();
    const targets = view === 'schematic' ? 'centres, axes or chief rays'
      : !data().table ? 'centres, axes or rays' : 'centres, axes, rays or table holes';
    $('placementHint').textContent = snapping
      ? (guides.length ? 'Click F or F′ to place at a focus. ' : '')+'Snap to '+targets+'. Alt-click for free placement.'
      : 'Free placement. Enable Snap (S) to align with the bench.';
  }
  function relative() {
    if (!reference.value) return absolute();
    const ray = reference.value === 'ray' ? segment : null;
    const item = ray || references[reference.value];
    offset.disabled = false;
    offsetRange(ray);
    if (!offset.validity.valid) return marker(null);
    pose({position:item.position.map((v,i)=>v+item.axis[i]*offset.valueAsNumber),axis:item.axis},
      ray ? 'Snapped to ray. Range 0 to '+Number(ray.length.toPrecision(8))+' mm. Click another ray to change segment.'
          : 'Along '+item.name+'’s axis. Negative offsets go in the opposite direction.');
  }
  reference.onchange = () => {
    if (reference.value === 'ray') offset.value = Math.min(segment.length,+segment.distance.toFixed(8));
    else if (reference.value) offset.value = references[reference.value].type === 'detector' ? -25 : 25;
    relative();
  };
  function placeOnRay(hit) {
    if (!segment) reference.add(option('ray','Ray segment'));
    segment = rayReference(hit);
    reference.value = 'ray';
    reference.onchange();
  }
  offset.oninput = relative;
  form.addEventListener('input',event => {
    if (['partX','partY','partZ','partYaw','partPitch'].includes(event.target.id)) absolute();
    if (event.target !== offset) refresh();
  });
  const field = (label, id, value, step = 'any') => h('label', {}, label,
    h('input', {id, type:'number', value, step, required:''}));
  function unique(prefix) {
    const scene = data();
    const names = [...scene.elements, ...scene.sources].map(e => e.name)
      .concat(scene.report?.obstacles || [], Object.keys(scene.report?.mechanics?.cages || {}));
    let i = 1;
    while (names.includes(prefix + i)) i++;
    return prefix + i;
  }
  function suggest(prefix) {
    if (!$('partName').value || $('partName').value === suggested) {
      suggested = unique(prefix);
      $('partName').value = suggested;
    }
  }
  const catalog = catalogPreferences(() => {
    if (!dialog.open || mode !== 'optic') return;
    const inList = list.contains(document.activeElement);
    filter(false);
    if (inList) (list.querySelector('[aria-selected=true]') || scopes.querySelector('.on')).focus();
  });
  const filterIds = ['category','size','coat','partBand','partQuery','eflMin','eflMax'];
  let favourites, recent, scope, category;
  const scopes = h('div',{class:'seg',id:'catalogScope',role:'group','aria-label':'Catalog collection'});
  for (const [key,text] of [['all','All'],['favourites','Favourites'],['recent','Recent']]) {
    scopes.append(h('button',{type:'button',text,'data-scope':key,onclick:() => {
      scope = key;
      filter();
    }}));
  }
  const summary = $('partFilters').querySelector('summary');
  $('partFilters').before($('clearFilters'));
  $('partCount').before(scopes);
  $('partCount').setAttribute('role','status');
  const star = h('button',{type:'button',class:'btn',id:'partFavourite'});
  $('partInfo').before(star);
  function showStar() {
    star.hidden = !selected;
    if (!selected) return;
    const name = selected.part_number, saved = favourites.has(name);
    star.setAttribute('aria-pressed',String(saved));
    star.setAttribute('aria-label','Favourite '+name);
    star.title = (saved ? 'Remove '+name+' from' : 'Add '+name+' to')+' favourites (F in list)';
    star.textContent = saved ? '★' : '☆';
  }
  star.onclick = () => {
    if (!selected) return;
    // Use the state the user saw, even if a storage event is still queued.
    favourites = catalog.setFavourite(selected.part_number,!favourites.has(selected.part_number));
    if (scope === 'favourites') {
      const inList = list.contains(document.activeElement);
      filter(false);
      if (!selected) scopes.querySelector('.on').focus();
      else if (inList) list.querySelector('[aria-selected=true]').focus();
    } else {
      list.querySelector('[aria-selected=true]').classList.toggle('favourite',favourites.has(selected.part_number));
      showStar();
    }
  };
  let reviewId = 0, reviewReady = false, reviewTimer;
  function reviewReplacement() {
    const id = ++reviewId, box = $('replacementChanges');
    clearTimeout(reviewTimer);
    box.replaceChildren();
    reviewReady = false;
    if (!replacement || !selected) return;
    $('partSubmit').disabled = true;
    const request = {name:replacement.name,part:selected.part_number};
    const opening = $('specific').querySelector('#opening');
    if (opening) {
      if (!opening.validity.valid) {
        box.textContent = 'Opening must be between '+opening.min+' and '+opening.max+' mm.';
        return;
      }
      request.opening = opening.valueAsNumber;
    }
    box.textContent = 'Checking changes…';
    reviewTimer = setTimeout(async () => {
      try {
        const changes = await getJSON('./api/preview-replacement?version='+encodeURIComponent(version),{
          method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
        if (id !== reviewId) return;
        const value = x => typeof x === 'object' ? JSON.stringify(x) : String(x);
        box.replaceChildren(...changes.map(c => h('div',{text:c.field.replaceAll('_',' ')+': '+
          (c.before == null ? 'unset' : value(c.before))+' → '+(c.after == null ? 'removed' : value(c.after))})));
        const old = parts.find(p => p.part_number === replacement.entry.part);
        if (old) {
          for (const [name,read] of [['EFL (mm)',p=>p.efl],['Size',size],['Coating',coating],
                                    ['Band (nm)',p=>p.wavelength_range_nm?.join('–') || p.coating_lines_nm?.join('/')]]) {
            const a = read(old), b = read(selected);
            if (a !== b) box.append(h('div',{text:name+': '+(a || '—')+' → '+(b || '—')}));
          }
        }
        if (changes.some(c => c.requires_ack)) {
          box.append(h('label',{},h('input',{type:'checkbox',required:''}),' Accept changed or removed settings'));
        }
        reviewReady = true;
        $('partSubmit').disabled = busy;
      } catch (error) {
        if (id === reviewId) box.textContent = error.message;
      }
    },120);
  }
  $('specific').oninput = reviewReplacement;
  function resetFoci() {
    ++requestId;
    offsets = placedFocus = null;
    anchor.value = 'center';
    $('focusAnchorRow').hidden = true;
    clearCue();
  }
  async function loadFoci() {
    resetFoci();
    if (replacement || !guides.length || selected?.kind !== 'lens') return;
    const id = requestId;
    try {
      const result = await getJSON('./api/lens-foci?'+new URLSearchParams({part:selected.part_number,version}));
      if (id !== requestId || !dialog.open) return;
      offsets = result.offsets;
      $('focusAnchorRow').hidden = !offsets;
      hover();
    } catch (error) {
      if (id === requestId && dialog.open) status('Lens focus unavailable. '+error.message,true);
    }
  }
  anchor.onchange = () => {
    if (placedFocus) placeAtFocus(api.focusTargets().find(f=>f.guide===placedFocus.guide));
    hover();
  };
  function choose(row) {
    const previous = list.querySelector('[aria-selected=true]');
    if (previous) { previous.tabIndex = -1; previous.setAttribute('aria-selected','false'); }
    const last = selected;
    selected = row && optics.find(p => p.part_number === row.dataset.part);
    loadFoci();
    if (row) {
      row.tabIndex = 0;
      row.setAttribute('aria-selected','true');
      if (row.offsetTop < list.scrollTop || row.offsetTop+row.offsetHeight > list.scrollTop+list.clientHeight) {
        list.scrollTop = row.offsetTop;
      }
    }
    showStar();
    refresh();
    const p = selected, extra = $('specific');
    $('partInfo').textContent = p ? p.vendor + ' · ' + p.description : ($('analysisMatch').hidden ? 'No matching optics. Clear one or more filters.' : '');
    $('specs').textContent = p ? [size(p),p.coating,p.efl && 'EFL ' + p.efl + ' mm',
      p.lines_per_mm && p.lines_per_mm + ' lines/mm',p.material].filter(Boolean).join(' ') : '';
    preview(p?.part_number);
    if (p) suggest(p.kind);
    // Switching collections should not reset a selected grating's order, etc.
    if (p && p === last) return;
    extra.replaceChildren();
    if (!p) return reviewReplacement();
    if (p.hole_range) {
      const [min,max] = p.hole_range, old = replacement?.entry.opening;
      const value = old >= min && old <= max ? old : max;
      extra.append(h('label',{},'Opening (mm)',h('input',{id:'opening',type:'number',min,max,value,step:'any',required:''})));
    }
    if (replacement) return reviewReplacement();
    if (p.kind === 'grating') extra.append(field('Diffraction order','order',1,1),field('Groove angle (°)','groove_deg',0));
    if (p.kind === 'waveplate') extra.append(field('Fast axis (°)','fast_axis_deg',0));
    if (p.kind === 'polarizer') extra.append(field('Transmission axis (°)','transmission_axis_deg',0));
  }
  function filter(persist = true) {
    favourites = catalog.favourites();
    recent = catalog.recent();
    for (const button of scopes.children) {
      const active = button.dataset.scope === scope;
      button.classList.toggle('on',active);
      button.setAttribute('aria-pressed',String(active));
    }
    const values = Object.fromEntries(filterIds.map(id => [id,$(id).value]));
    if (persist && !replacement) catalog.saveFilters({...values,scope});
    const count = filterIds.filter(id => id !== 'partQuery' && !(replacement && id === 'category') && values[id]).length;
    summary.textContent = count ? 'Filters ('+count+')' : 'Filters';
    $('clearFilters').disabled = !count && !values.partQuery;
    const query = $('partQuery').value.trim().toLowerCase().split(/\s+/);
    const analysis = 'analysis monitor passive plane beam profile throughput power loss interference fringes irradiance intensity';
    $('analysisMatch').hidden = scope !== 'all' || !!$('category').value || !query[0] || !query.every(q => analysis.includes(q));
    const nm = number('partBand'), min = number('eflMin'), max = number('eflMax');
    const collection = catalogScope(optics,scope,favourites,recent);
    const matches = collection.filter(p => {
      const text = [p.part_number,p.vendor,p.description,kind(p),p.coating,p.material,p.efl].join(' ').toLowerCase();
      const range = p.wavelength_range_nm;
      return matchesFocalLength(p,min,max) && query.every(q => text.includes(q)) && (!$('category').value || kind(p) === $('category').value)
        && (!$('size').value || size(p) === $('size').value) && (!$('coat').value || coating(p) === $('coat').value)
        && (!Number.isFinite(nm) || p.coating_lines_nm?.includes(nm) || (range && range[0] <= nm && nm <= range[1]));
    });
    sortParts(matches,$('partSort').value);
    $('partCount').textContent = matches.length + (matches.length === 1 ? ' optic' : ' optics');
    $('partChoice').hidden = matches.length === 0;
    $('partSubmit').disabled = busy || matches.length === 0 || (replacement && !reviewReady);
    list.replaceChildren(...matches.map(p => h('div',{role:'option',tabindex:-1,'aria-selected':'false',
        'data-part':p.part_number,title:p.description,class:favourites.has(p.part_number) ? 'favourite' : ''},
      h('span',{text:p.part_number}), h('span',{text:kind(p)}),
      h('span',{text:p.efl ? 'f '+p.efl+' mm' : size(p)}),
      h('span',{class:'partSpecs',text:[p.efl && size(p),p.coating,
        p.coating_lines_nm && p.coating_lines_nm.join('/')+' nm',
        p.wavelength_range_nm && p.wavelength_range_nm.join('–')+' nm'].filter(Boolean).join(' · ')}))));
    choose(list.children[matches.indexOf(selected)] || list.firstElementChild);
    if (!collection.length && scope !== 'all') {
      $('partInfo').textContent = scope === 'recent' ? 'Recently added optics will appear here.' :
        'Select an optic in All and use the star to save it here.';
    }
  }
  function setFilters(saved = {}) {
    category = $('category').value;
    $('focalFilters').hidden = !!category && category !== 'lens';
    if ($('focalFilters').hidden) $('eflMin').value = $('eflMax').value = '';
    const available = optics.filter(p => !category || kind(p) === category);
    for (const [id, key, all] of [['size',size,'All sizes'],['coat',coating,'All coatings']]) {
      const values = Array.from(new Set(available.map(key).filter(Boolean))).sort((a,b) => a.localeCompare(b,undefined,{numeric:true}));
      $(id).replaceChildren(option('',all), ...values.map(v => option(v,v)));
      if (values.includes(saved[id])) $(id).value = saved[id];
    }
  }
  function restoreFilters() {
    const saved = catalog.filters();
    scope = ['recent','favourites'].includes(saved.scope) ? saved.scope : 'all';
    if (optics.some(p => kind(p) === saved.category)) $('category').value = saved.category;
    for (const id of ['partBand','partQuery','eflMin','eflMax']) {
      if (typeof saved[id] === 'string') $(id).value = saved[id];
    }
    setFilters(saved);
  }
  function openAnalysis() {
    switchMode('monitor');
    $('crossings').focus();
  }
  $('analysisMatch').onclick = openAnalysis;
  $('partQuery').onkeydown = event => {
    if (event.isComposing || !['ArrowDown','Enter'].includes(event.key)) return;
    // A search result is a preview. Only the explicit action should save it.
    event.preventDefault();
    if (selected) list.querySelector('[aria-selected=true]').focus();
    else if (event.key === 'Enter' && !$('analysisMatch').hidden) openAnalysis();
  };
  $('category').onchange = () => {
    if ($('category').value === 'analysis') {
      $('category').value = category;
      openAnalysis();
    } else { setFilters(); filter(); }
  };
  $('clearFilters').onclick = () => {
    if (!replacement) $('category').value = '';
    $('eflMin').value = $('eflMax').value = $('partQuery').value = $('partBand').value = '';
    setFilters();
    filter();
  };
  for (const id of ['partQuery','size','coat','partBand','eflMin','eflMax','partSort']) $(id).oninput = () => filter();
  list.onclick = event => {
    const row = event.target.closest('[role=option]');
    if (row) choose(row);
  };
  list.onkeydown = event => {
    if (event.key.toLowerCase() === 'f' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      event.preventDefault();
      if (!event.repeat) star.click();
      return;
    }
    const row = event.target;
    const next = {ArrowUp:row.previousElementSibling,ArrowDown:row.nextElementSibling,
      Home:list.firstElementChild,End:list.lastElementChild}[event.key];
    if (!next) return;
    event.preventDefault();
    choose(next);
    next.focus();
  };
  $('diffraction').onchange = () => {
    const kind = $('sourceType').value;
    $('sourceRays').min = kind === 'gaussian' || (kind === 'collimated' && $('diffraction').checked) ? 200 : 1;
  };
  $('shape').onchange = () => {
    const round = $('shape').value === 'round';
    $('planeHeight').disabled = $('heightLabel').hidden = round;
    $('widthLabel').textContent = round ? 'Diameter (mm)' : 'Width (mm)';
  };
  $('sourceType').onchange = () => {
    const t = $('sourceType').value;
    $('sourceSize').replaceChildren(field({collimated:'Beam diameter (mm)',gaussian:'Waist diameter (mm)',
      point:'Half-angle (°)'}[t],sourceField[t],t === 'point' ? 5 : 1));
    $('sourceRays').value = t === 'gaussian' ? 1000 : 300;
    $('flatField').hidden = t !== 'collimated';
    $('diffraction').onchange();
    suggest(t);
  };
  function switchMode(next) {
    resetFoci();
    mode = next;
    const source = next === 'source';
    for (const key of ['optic','source','monitor']) {
      $(key+'Fields').hidden = $(key+'Fields').disabled = next !== key;
    }
    $('preview').hidden = source || mode === 'monitor';
    partError('');
    $('partSubmit').disabled = false;
    $('partHeading').textContent = source ? 'Add a source' : 'Parts catalog';
    absolute();
    const hint = $('placementHint').textContent;
    if (mode === 'monitor') {
      const plane = api.plane();
      $('partHeading').textContent = 'Monitor';
      $('shape').onchange();
      if (plane.segment) placeOnRay(plane);
      else pose(plane,plane.note+' '+hint);
      suggest('monitor');
      preview(null);
    } else if (source) {
      const src = data().sources[0];
      pose({position:src.position.map((x,i)=>i===1 ? x+10 : x),axis:src.axis},hint);
      preview(null);
      $('sourceType').onchange();
    } else {
      const selection = api.bench().selected;
      const index = references.findIndex(item => item.name === selection?.name);
      if (index >= 0) {
        reference.value = String(index);
        reference.onchange();
      } else {
        const plane = api.plane();
        if (plane.segment) placeOnRay(plane);
        else pose(plane,hint);
      }
      filter(false);
    }
    for (const [kind,id] of [['optic','add'],['source','addSource'],['monitor','addMonitor']]) {
      $(id).classList.toggle('on',mode === kind);
    }
    $(source ? 'sourceType' : mode === 'monitor' ? 'crossings' : 'partQuery').focus({preventScroll:true});
  }
  $('partCancel').onclick = () => dialog.close();
  $('partDock').onclick = () => {
    const docked = dialog.classList.toggle('docked');
    $('partDock').textContent = docked ? 'Expand' : 'Dock';
    $('partFilters').open = !docked;
  };
  window.addEventListener('keydown', event => {
    if (dialog.open && event.key === 'Escape' && !busy) dialog.close();
  });
  const paused = [];
  dialog.addEventListener('close', () => {
    ++reviewId;
    clearTimeout(reviewTimer);
    reviewReady = false;
    $('replacementChanges').replaceChildren();
    partError('');
    pointer = null;
    clearCue();
    marker(null);
    for (const node of paused.splice(0)) node.inert = false;
    for (const id of ['add','addSource','addMonitor']) $(id).classList.remove('on');
  });
  $('viewCluster').addEventListener('click', () => {
    if (!dialog.open) return;
    clearCue();
    if (!reference.value) absolute();
    refresh();
  });
  function partError(message) {
    $('partError').textContent = message;
    api.setIssues('Catalog',message ? [{text:message,error:true}] : []);
  }
  $('partForm').onsubmit = async event => {
    event.preventDefault();
    if (busy || $('partSubmit').disabled) return;
    if (!replacement && reference.value) {
      const ray = reference.value === 'ray';
      const name = ray ? null : references[reference.value].name;
      if (api.unsavedReference(name)) {
        partError((ray ? 'This ray may depend on unsaved edits.' : name+' has an unsaved position or orientation.')+
          ' Cancel placement, save your edits and try again, or choose Absolute to keep these coordinates.');
        return;
      }
    }
    const request = replacement ? {op:'replace',name:replacement.name,part:selected?.part_number} :
      {op:'add', name:$('partName').value.trim(), position:position(), yaw_deg:number('partYaw'), pitch_deg:number('partPitch')};
    if (replacement) {
      if (!selected || !api.canReplace(replacement)) {
        partError('Check the selection and unlock the component before replacing it.');
        return;
      }
    } else if (mode === 'monitor') {
      Object.assign(request,{type:'monitor',direction:$('crossings').value});
      if ($('shape').value === 'rect') request.size = [number('planeWidth'),number('planeHeight')];
      else request.diameter = number('planeWidth');
    } else if (mode === 'source') {
      const type = $('sourceType').value;
      try { request.wavelength_nm = api.wavelengths($('sourceNm').value); }
      catch (error) { partError(error.message); return; }
      Object.assign(request,{group:'sources',type,diffraction:$('diffraction').checked,rays:number('sourceRays'),
        power:number('sourcePower'),[sourceField[type]]:number(sourceField[type])});
    } else {
      if (!selected) return;
      request.part = selected.part_number;
    }
    if (request.part) {
      for (const input of $('specific').querySelectorAll('input')) request[input.id] = input.valueAsNumber;
    }
    busy = $('partSubmit').disabled = true;
    $('partProgress').textContent = 'Tracing before save…';
    partError('');
    try {
      const more = !replacement && $('repeatAdd').checked;
      if (!await save(request,version,more)) return;
      if (request.part) catalog.added(request.part);
      if (more && dialog.open) nextPlacement(request);
    }
    finally { busy = false; $('partSubmit').disabled = mode === 'optic' && !selected; $('partProgress').textContent = ''; }
  };
  function updateReferences(scene) {
    guides = api.focalGuides();
    segment = null;
    references = [...scene.sources,...scene.elements];
    reference.replaceChildren(option('','Absolute'),...references.map((item,i)=>option(i,item.name)));
  }
  function nextPlacement(request) {
    const scene = data();
    version = scene.version;
    updateReferences(scene);
    const index = references.findIndex(item => item.name === request.name);
    $('partName').value = '';
    suggest(request.type || selected.kind);
    if (mode === 'optic' && scope === 'recent') filter(false);
    if (index >= 0) {
      reference.value = String(index);
      reference.onchange();
    }
    $('partCancel').textContent = 'Done';
    $('placementHint').textContent = 'Added '+request.name+'. '+$('placementHint').textContent;
    if (mode === 'optic') $('partQuery').select();
  }
  async function open(next,item) {
    if (loading || busy) return;
    if (dialog.open) {
      if (!replacement && next !== 'replace' && mode !== next) switchMode(next);
      return;
    }
    replacement = next === 'replace' ? item : null;
    if (replacement && !api.canReplace(item)) return;
    try {
      if (!parts) {
        loading = true;
        status('Loading catalog…');
        parts = await getJSON('./api/optics');
        status('');
      }
      optics = parts.filter(p => !hardwareKinds.has(p.kind));
      const current = replacement && optics.find(p => p.part_number === item.entry.part);
      if (replacement) optics = optics.filter(p => p.kind === item.type && p !== current);
      const categories = [...new Set(optics.map(kind))].sort();
      $('category').replaceChildren(option('','All categories'), option('analysis','Analysis'), ...categories.map(k => option(k,k)));
      version = data().version;
      $('partForm').reset();
      selected = null;
      dialog.classList.toggle('replacing',!!replacement);
      $('placement').disabled = $('category').disabled = !!replacement;
      $('replaceHint').hidden = !replacement;
      $('partCancel').textContent = 'Cancel';
      $('partSubmit').textContent = replacement ? 'Replace & trace' : 'Add & trace';
      if (replacement) {
        scope = 'all';
        $('category').value = kind({kind:item.type});
        setFilters({size:size(current || item.entry),coat:current ? coating(current) : ''});
        $('partFilters').open = true;
        $('replaceHint').textContent = (item.entry.part ? 'Current part  '+item.entry.part+'. ' :
          'The catalog prescription will replace the custom optical properties. ')+
          'Name, pose and mount locks stay in place. Automatic mounts may change.';
      } else restoreFilters();
      updateReferences(data());
      $('sourceNm').value = data().sources[0].wavelength_nm;
      for (const node of document.querySelectorAll('#toolbar .toolGroup,.dock,#turnHandle,#readouts,#labels,#profileDialog')) {
        if (!replacement && node.id === 'addTools') continue;
        if (!node.inert) { paused.push(node); node.inert = true; }
      }
      dialog.show();
      dialog.scrollTop = 0;
      if (replacement) {
        mode = 'optic';
        for (const key of ['optic','source','monitor']) {
          $(key+'Fields').hidden = $(key+'Fields').disabled = key !== 'optic';
        }
        $('preview').hidden = false;
        $('partHeading').textContent = 'Replace '+item.name;
        partError('');
        filter(false);
        $('partQuery').focus({preventScroll:true});
      } else switchMode(next);
    } catch (error) { dialog.close(); status(error.message,true); }
    finally { loading = false; }
  }
  open.updateSnap = () => {
    if (dialog.open && !reference.value) absolute();
    hover();
  };
  open.clearCue = clearCue;
  open.foci = () => dialog.open && !replacement && api.bench().snapping ?
    {guides,match:{b:(hoverFocus || placedFocus)?.guide}} : null;
  function placeAtFocus(focus) {
    if (!focus) return;
    partError('');
    absolute();
    pose(focus,focus.label+' · '+focus.position.map(v=>+v.toFixed(3)).join(', ')+' mm');
    placedFocus = focus;
  }
  open.previewFocus = (guide,event) => {
    if (busy || event.altKey) return;
    hoverFocus = api.focusTargets().find(f=>f.guide===guide);
    refresh();
  };
  open.placeFocus = (guide,event) => {
    if (busy || event.altKey) return;
    placeAtFocus(api.focusTargets().find(f=>f.guide===guide));
  };
  // Target the dragged component's centre, independent of where the user grabbed it.
  open.snapDrag = (position,fixed,enabled,axisLock = -1) => {
    if (!enabled) { clearCue(); return null; }
    const {camera,place} = api.bench();
    const centre = new THREE.Vector3(...place(position)).project(camera);
    const rect = api.canvas.getBoundingClientRect();
    const hit = benchPose(api,{
      clientX:rect.left+(centre.x+1)*rect.width/2,
      clientY:rect.top+(1-centre.y)*rect.height/2
    },position,fixed,axisLock);
    showCue(hit);
    if (hit?.target) return hit.position;
    if (!hit?.segment) return null;
    return position.map((_,i) => hit.segment[i]+hit.t*(hit.segment[i+3]-hit.segment[i]));
  };
  open.place = event => {
    if (busy || replacement) return;
    const start = position();
    if (!start.every(Number.isFinite)) { partError('Enter valid coordinates before placing.'); return; }
    const result = benchPose(api,event,start);
    if (!result) { partError('Switch to Top view to place at this height.'); return; }
    partError('');
    if (result.segment) return placeOnRay(result);
    if (result.reference) {
      reference.value = String(references.findIndex(item => item.name === result.reference));
      offset.value = +result.offset.toFixed(8);
      return relative();
    }
    if (result.focus) return placeAtFocus(result.focus);
    absolute();
    const label = result.target === 'hole' ? 'Above table hole at ' : 'Positioned at ';
    pose(result,label+result.position.map(v=>+v.toFixed(3)).join(', ')+' mm.');
  };
  return open;
}
