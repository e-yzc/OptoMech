import * as THREE from 'three';
import { benchPose, catalogFoci, placementMarker, previewPoint, rayReference } from './projection.js';

// Keep the marker, snap cue and physical reference synchronized while the picker is open.
export function placement(api,open,state,partError) {
  const { $, h, getJSON, data, status } = api;
  const dialog = $('partDialog'), form = $('partForm');
  const references = [];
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
    const {replacement,busy} = state();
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
    const {replacement,mode,selected} = state();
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
  function resetFoci() {
    ++requestId;
    offsets = placedFocus = null;
    anchor.value = 'center';
    $('focusAnchorRow').hidden = true;
    clearCue();
  }
  async function loadFoci() {
    const {replacement,selected,version} = state();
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
  function clearPlacement() {
    pointer = null;
    clearCue();
    marker(null);
  }
  $('viewCluster').addEventListener('click', () => {
    if (!dialog.open) return;
    clearCue();
    if (!reference.value) absolute();
    refresh();
  });
  function updateReferences(scene) {
    guides = api.focalGuides();
    segment = null;
    references.length = 0;
    references.push(...scene.sources,...scene.elements);
    reference.replaceChildren(option('','Absolute'),...references.map((item,i)=>option(i,item.name)));
  }
  open.updateSnap = () => {
    if (dialog.open && !reference.value) absolute();
    hover();
  };
  open.clearCue = clearCue;
  open.foci = () => dialog.open && !state().replacement && api.bench().snapping ?
    {guides,match:{b:(hoverFocus || placedFocus)?.guide}} : null;
  function placeAtFocus(focus) {
    if (!focus) return;
    partError('');
    absolute();
    pose(focus,focus.label+' · '+focus.position.map(v=>+v.toFixed(3)).join(', ')+' mm');
    placedFocus = focus;
  }
  open.previewFocus = (guide,event) => {
    if (state().busy || event.altKey) return;
    hoverFocus = api.focusTargets().find(f=>f.guide===guide);
    refresh();
  };
  open.placeFocus = (guide,event) => {
    if (state().busy || event.altKey) return;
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
    if (state().busy || state().replacement) return;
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
  return {reference,references,number,position,option,loadFoci,resetFoci,refresh,absolute,pose,
    placeOnRay,updateReferences,clearPlacement};
}
