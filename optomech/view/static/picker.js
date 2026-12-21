import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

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
      note.textContent = current + ' · Engine model · Drag to orbit';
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

export function picker(api) {
  const { $, h, getJSON, data, save, status } = api;
  const preview = modelPreview(api);
  let parts, optics, target, version, mode, selected, suggested;
  const option = (value, text) => h('option', {value, text});
  const number = id => $(id).valueAsNumber;
  const field = (label, id, value, step = 'any') => h('label', {}, label,
    h('input', {id, type:'number', value, step, required:''}));
  function unique(prefix) {
    const names = [...data().elements, ...data().sources].map(e => e.name);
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
  function choose() {
    selected = optics.find(p => p.part_number === $('partChoice').value);
    const p = selected, extra = $('specific');
    extra.replaceChildren();
    $('partInfo').textContent = p?.description || ($('analysisMatch').hidden ? 'No matching optics. Clear one or more filters.' : '');
    $('specs').textContent = p ? [size(p),p.coating,p.efl && 'EFL ' + p.efl + ' mm',
      p.lines_per_mm && p.lines_per_mm + ' lines/mm',p.material].filter(Boolean).join(' · ') : '';
    preview(p?.part_number);
    if (!p) return;
    suggest(p.kind);
    if (p.kind === 'grating') extra.append(field('Diffraction order','order',1,1),field('Groove angle (°)','groove_deg',0));
    if (p.kind === 'waveplate') extra.append(field('Fast axis (°)','fast_axis_deg',0));
    if (p.kind === 'polarizer') extra.append(field('Transmission axis (°)','transmission_axis_deg',0));
    if (p.hole_range) extra.append(field('Opening (mm)','opening',p.hole_range[1]));
  }
  function filter() {
    const query = $('partQuery').value.trim().toLowerCase().split(/\s+/);
    const analysis = 'analysis monitor passive plane beam profile throughput power loss interference fringes irradiance intensity';
    $('analysisMatch').hidden = !!$('category').value || !query[0] || !query.every(q => analysis.includes(q));
    const nm = number('partBand');
    const matches = optics.filter(p => {
      const text = [p.part_number,p.description,kind(p),p.coating,p.material].join(' ').toLowerCase();
      const range = p.wavelength_range_nm;
      return query.every(q => text.includes(q)) && (!$('category').value || kind(p) === $('category').value)
        && (!$('size').value || size(p) === $('size').value) && (!$('coat').value || coating(p) === $('coat').value)
        && (!Number.isFinite(nm) || (range && range[0] <= nm && nm <= range[1]));
    });
    $('partCount').textContent = matches.length + (matches.length === 1 ? ' optic' : ' optics');
    $('partChoice').hidden = matches.length === 0;
    $('partSubmit').disabled = matches.length === 0;
    $('partChoice').replaceChildren(...matches.map(p => option(p.part_number,
      [p.part_number,kind(p),size(p),p.efl && 'f ' + p.efl + ' mm'].filter(Boolean).join('  ·  '))));
    if (matches.some(p => p === selected)) $('partChoice').value = selected.part_number;
    else $('partChoice').selectedIndex = 0;
    choose();
  }
  function setFilters() {
    const category = $('category').value;
    const available = optics.filter(p => !category || kind(p) === category);
    for (const [id, key, all] of [['size',size,'All sizes'],['coat',coating,'All coatings']]) {
      const values = Array.from(new Set(available.map(key).filter(Boolean))).sort((a,b) => a.localeCompare(b,undefined,{numeric:true}));
      $(id).replaceChildren(option('',all), ...values.map(v => option(v,v)));
    }
    filter();
  }
  function openAnalysis() {
    switchMode('monitor');
    $('crossings').focus();
  }
  $('analysisMatch').onclick = openAnalysis;
  $('partQuery').onkeydown = event => {
    if (event.key === 'Enter' && !$('analysisMatch').hidden && !selected) {
      event.preventDefault();
      openAnalysis();
    }
  };
  $('category').onchange = () => {
    if ($('category').value === 'analysis') {
      $('category').value = '';
      openAnalysis();
    } else setFilters();
  };
  $('clearFilters').onclick = () => {
    $('category').value = $('partQuery').value = $('partBand').value = '';
    setFilters();
  };
  for (const id of ['partQuery','size','coat','partBand']) $(id).oninput = filter;
  $('partChoice').onchange = choose;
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
    if (mode === 'monitor' && next !== mode) {
      $('partY').value = data().sources[0].position[1];
      $('partZ').value = data().sources[0].position[2];
      $('partYaw').value = 0;
    }
    mode = next;
    const source = next === 'source';
    for (const key of ['optic','source','monitor']) {
      $(key+'Fields').hidden = $(key+'Fields').disabled = next !== key;
      $(key+'Tab').classList.toggle('on',next === key);
    }
    $('preview').hidden = source || mode === 'monitor';
    $('partError').textContent = '';
    $('partSubmit').disabled = false;
    $('partHeading').textContent = source ? 'Add a source' : 'Thorlabs catalog';
    $('partX').value = source ? data().sources[0].position[0] : Math.max(data().sources[0].position[0],...data().elements.map(e => e.position[0])) + 50;
    if (mode === 'monitor') {
      const {position,axis,note} = api.plane();
      $('partHeading').textContent = 'Monitor';
      $('planeHint').textContent = note;
      $('shape').onchange();
      ['X','Y','Z'].forEach((k,i) => $('part'+k).value = +position[i].toFixed(9));
      $('partYaw').value = +(Math.atan2(axis[1],axis[0])*180/Math.PI).toFixed(8);
      $('planePitch').value = +(Math.atan2(axis[2],Math.hypot(axis[0],axis[1]))*180/Math.PI).toFixed(8);
      suggest('monitor');
      preview(null);
    }
    else if (source) { preview(null); $('sourceType').onchange(); }
    else { setFilters(); $('partQuery').focus(); }
  }
  for (const key of ['optic','source','monitor']) {
    $(key+'Tab').onclick = () => { if (mode !== key) switchMode(key); };
  }
  $('hardwareTab').onclick = () => {
    $('partDialog').close();
    api.mounts(target);
  };
  $('partCancel').onclick = () => $('partDialog').close();
  $('partForm').onsubmit = async event => {
    event.preventDefault();
    const request = {op:'add', name:$('partName').value.trim(), position:['X','Y','Z'].map(k => number('part'+k)), yaw_deg:number('partYaw')};
    if (mode === 'monitor') {
      Object.assign(request,{type:'monitor',pitch_deg:number('planePitch'),direction:$('crossings').value});
      if ($('shape').value === 'rect') request.size = [number('planeWidth'),number('planeHeight')];
      else request.diameter = number('planeWidth');
    } else if (mode === 'source') {
      const type = $('sourceType').value;
      Object.assign(request,{group:'sources',type,diffraction:$('diffraction').checked,wavelength_nm:number('sourceNm'),rays:number('sourceRays'),
        power:number('sourcePower'),pitch_deg:number('sourcePitch'),[sourceField[type]]:number(sourceField[type])});
    } else {
      if (!selected) return;
      request.part = selected.part_number;
      for (const input of $('specific').querySelectorAll('input')) request[input.id] = input.valueAsNumber;
    }
    $('partSubmit').disabled = true;
    try { await save(request,version); }
    finally { $('partSubmit').disabled = false; }
  };
  return async (next, item) => {
    try {
      if (next === 'hardware') { api.mounts(item); return; }
      parts ??= await getJSON('./api/optics');
      optics = parts.filter(p => !hardwareKinds.has(p.kind));
      const categories = [...new Set(optics.map(kind))].sort();
      $('category').replaceChildren(option('','All categories'), option('analysis','Analysis'), ...categories.map(k => option(k,k)));
      version = data().version;
      $('partForm').reset();
      const cages = Object.values(data().report.mechanics?.cages || {});
      const caged = cages.some(cage => cage.members.includes(item?.name));
      target = item?.entry && item.type !== 'monitor' && !caged ? item : null;
      $('partY').value = data().sources[0].position[1];
      $('partZ').value = data().sources[0].position[2];
      $('sourceNm').value = data().sources[0].wavelength_nm;
      $('partDialog').showModal();
      switchMode(next);
    } catch (error) { status(error.message,true); }
  };
}
