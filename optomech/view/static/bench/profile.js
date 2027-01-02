import { floatingProfile } from './floating.js';

// A monitor is a passive plane. Its normal is the direction of forward travel.
export function planeAt(data, selection) {
  if (selection?.kind === 'ray') {
    const i = data.seg_info.findIndex(([id,,bounce],j) => id === selection.id && bounce === selection.bounce &&
      data.seg_branch[j] === selection.branch);
    if (i >= 0) {
      const seg = data.segments[i], delta = seg.slice(0,3).map((v,j) => seg[j+3]-v);
      const t = Math.max(.001, Math.min(.999, selection.t ?? .5));
      if (Math.hypot(...delta) > 1e-6) return {segment:seg,t};
    }
  }
  const sensor = data.elements.find(el => el.name === selection?.name && el.type === 'detector');
  if (sensor) return {position:sensor.position.map((v,i) => v-sensor.axis[i]), axis:sensor.axis,
    note:'Starting 1 mm before ' + sensor.name + ', along its axis.'};
  const src = data.sources.find(s => s.name === selection?.name) || data.sources[0];
  const first = data.seg_info.findIndex(([id,,bounce]) => id === src.first_ray && bounce === 0);
  const distance = first < 0 ? 50 : Math.hypot(...src.position.map((v,i) => data.segments[first][i+3]-v))/2;
  return {position:src.position.map((v,i) => v + distance*src.axis[i]), axis:src.axis,
    note:'Starting along ' + src.name + '. Select a ray or camera before adding a monitor to set the plane from it.'};
}

const palette = [[8,10,23],[47,22,94],[115,31,128],[185,55,119],[238,104,84],[254,175,92],[252,250,174]];
// A small halo should not force the main beam into a few pixels.
const threshold = .01;
export function beamWindow(values) {
  const n = values.length;
  let left=n, right=-1, bottom=n, top=-1, peak=-1, px=0, py=0;
  values.forEach((row,y) => row.forEach((v,x) => {
    if (v>peak) { peak=v; px=x; py=y; }
    if (v<threshold) return;
    left=Math.min(left,x); right=Math.max(right,x);
    bottom=Math.min(bottom,y); top=Math.max(top,y);
  }));
  const size = right < 0 ? n : Math.min(n,Math.max(5,Math.ceil(1.2*Math.max(right-left+1,top-bottom+1))));
  const offset = mid => Math.min(n-size,Math.max(0,Math.round(mid-(size-1)/2)));
  return {x:offset((left+right)/2),y:offset((top+bottom)/2),size,px,py};
}

export function lineRange(values) {
  const peak = Math.max(...values);
  const limit = peak*threshold;
  const first = values.findIndex(v => v>=limit);
  let last = values.length-1;
  while (last>first && values[last]<limit) last--;
  const pad = Math.max(2,Math.ceil((last-first)*.1));
  return {start:Math.max(0,first-pad),end:Math.min(values.length-1,last+pad),peak};
}

function heatmap(canvas, result) {
  const values = result.image, n = values.length;
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d'), image = ctx.createImageData(n,n);
  for (let y=0; y<n; y++) for (let x=0; x<n; x++) {
    const v = Math.min(.999999,Math.max(0,values[n-1-y][x]))*(palette.length-1);
    const k = Math.floor(v), index = 4*(y*n+x);
    for (let c=0; c<3; c++) image.data[index+c] = palette[k][c]+(v-k)*(palette[k+1][c]-palette[k][c]);
    image.data[index+3] = 255;
  }
  ctx.putImageData(image,0,0);
}

function graph(canvas, values, color, start, end) {
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height, top = 10, height = h-46;
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle = '#344052'; ctx.lineWidth = 1;
  for (const y of [top,top+height/2,top+height]) {
    ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(w,y); ctx.stroke();
  }
  ctx.beginPath();
  values.forEach((v,i) => ctx.lineTo(i*(w-2)/(values.length-1)+1, top+(1-v)*height));
  ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke();
  ctx.font = '27px ui-monospace, monospace'; ctx.fillStyle = '#afc1d5';
  ctx.textAlign = 'left'; ctx.fillText(+start.toPrecision(4),0,h-7);
  ctx.textAlign = 'right'; ctx.fillText(+end.toPrecision(4)+' mm',w,h-7);
}

export function profiles({$,h,isTrial=()=>false,num,refresh,data,switchTab,setIssues,powerSettings,syncPower,useAsGoal}) {
  const dialog = $('profileDialog'), source = $('profileSource'), mode = $('profileModel'), direction = $('profileDirection');
  const opt = (value,text) => h('option',{value,text});
  const restore = floatingProfile(dialog);
  let current, cursor, latest, fit = false;
  const quality = $('fieldQuality'), state = $('profileQualityState'), refine = $('refineProfile');
  const qualityKey = 'optomech.fieldQuality';
  const valid = value => ['progressive','fast','full'].includes(value);
  const search = globalThis.browserWorkspace ? parent.location.search : globalThis.location?.search;
  const override = new URLSearchParams(search).get('field_quality');
  let saved;
  try { saved = localStorage.getItem(qualityKey); } catch {}
  quality.value = valid(override) ? override : valid(saved) ? saved : 'progressive';
  quality.onchange = () => {
    try { localStorage.setItem(qualityKey,quality.value); } catch {}
    refresh();
  };
  const tab = $('tab-monitors'), body = $('profileBody'), target = $('profileTarget');
  const visible = () => dialog.open || tab.classList.contains('on');
  const isPlane = el => el.type === 'monitor' || el.type === 'detector';
  const pinButton = $('pinProfile'), settings = $('profileSettings');
  let pinned = false, selectedPlane;
  function pin(value) {
    pinned = value;
    pinButton.setAttribute('aria-pressed',String(pinned));
    pinButton.title = pinned ? 'Unpin to follow detector and monitor selections' : 'Pin this profile while selecting other detectors';
    if (!pinned && selectedPlane) follow({kind:'element',name:selectedPlane});
  }
  pinButton.onclick = () => pin(!pinned);
  // Following selection must neither activate the tab nor restore a minimized window.
  function follow(hit) {
    const el = hit?.kind === 'element' && data()?.elements.find(item => item.name === hit.name && isPlane(item));
    selectedPlane = el?.name;
    if (!el || !current || pinned || current.name === el.name) return;
    open(el,selection(),true);
  }
  $('profileGoal').onclick = () => useAsGoal(current.name);
  settings.onbeforetoggle = event => {
    if (event.newState !== 'open') return;
    const rect = $('profileSettingsButton').getBoundingClientRect();
    settings.style.right = Math.max(6,Math.min(innerWidth-270,innerWidth-rect.right))+'px';
    settings.style.top = Math.max(6,Math.min(innerHeight-320,rect.bottom+5))+'px';
  };
  settings.onkeydown = e => { if (e.key === 'Escape') e.stopPropagation(); };
  function dock() {
    tab.append(body);
    $('floatProfile').hidden = false;
    $('monitorEmpty').hidden = !!current;
    $('monitorEmpty').textContent = 'Add a monitor or detector to view its beam profile.';
    refresh();
  }
  dialog.onclose = dock;
  $('dockProfile').onclick = () => { dialog.close(); switchTab('monitors'); };
  $('floatProfile').onclick = () => {
    dialog.append(body);
    $('floatProfile').hidden = true;
    $('monitorEmpty').hidden = false;
    $('monitorEmpty').textContent = 'Profile is floating. Choose Dock in its window to return it here.';
    dialog.show();
    restore();
  };
  target.onchange = () => open(data().elements.find(e=>e.name===target.value),selection());
  $('exportProfile').onclick = () => {
    if (!latest) return;
    const link = document.createElement('a');
    link.download = current.name+'-'+latest.model+(fit ? '-fit' : '')+'.png';
    link.href = $('profileMap').toDataURL('image/png');
    link.click();
  };
  $('fitProfile').onclick = () => {
    fit = !fit;
    $('fitProfile').setAttribute('aria-pressed',String(fit));
    $('fitProfile').textContent = fit ? 'Full map' : 'Fit beam';
    cursor = null;
    if (latest) draw(latest);
  };
  function draw(result) {
    latest = result;
    const map = $('profileMap'), values = result.image, n = values.length;
    const beam = beamWindow(values);
    const {x:x0,y:y0,size} = fit ? beam : {x:0,y:0,size:n};
    heatmap(map,{image:values.slice(y0,y0+size).map(row => row.slice(x0,x0+size))});
    const bin = result.model === 'field' ? 0 : .5;
    const coord = (i,axis) => result.center_mm[axis]+result.size_mm[axis]*((i+bin)/(n-1+2*bin)-.5);
    function slice(axis,points,color) {
      const {start,end,peak} = lineRange(points);
      $(axis ? 'yRange' : 'xRange').textContent = peak ? '0–'+num(100*peak,4)+'% of peak' : 'No signal';
      graph($(axis ? 'profileY' : 'profileX'),points.slice(start,end+1).map(v=>v/(peak || 1)),color,
        coord(start,axis),coord(end,axis));
    }
    const section = (i,j) => {
      const x = x0+i, y = y0+j;
      cursor = [i/(size-1),j/(size-1)];
      $('crossX').style.left = 100*(i+.5)/size+'%';
      $('crossY').style.bottom = 100*(j+.5)/size+'%';
      $('profilePoint').textContent = 'X ' + num(coord(x,0),4)+' mm Y '+num(coord(y,1),4)+' mm '+(100*values[y][x]).toFixed(1)+'% of peak';
      slice(0,values[y],'#ff935f');
      slice(1,values.map(row => row[x]),'#70ceff');
    };
    map.onpointermove = map.onclick = event => {
      const rect = map.getBoundingClientRect();
      const pixel = f => Math.max(0,Math.min(size-1,Math.floor(f*size)));
      section(pixel((event.clientX-rect.left)/rect.width),pixel(1-(event.clientY-rect.top)/rect.height));
    };
    map.ondblclick = () => section(size>>1,size>>1);
    if (cursor) section(...cursor.map(f => Math.round(f*(size-1))));
    else if (!fit && values[n>>1][n>>1] >= threshold) section(n>>1,n>>1);
    else section(beam.px-x0,beam.py-y0);
  }
  function physicalSources() {
    return data().sources.filter(s => ['gaussian','collimated'].includes(s.type) && !Array.isArray(s.wavelength_nm));
  }
  function update(event) {
    // A different plane or filter must never inherit the previous plot while
    // waiting for a measurement, even if the dock is currently hidden.
    clearProfile();
    const field = mode.value !== 'rays', physical = mode.value === 'physical';
    direction.disabled = physical;
    if (physical) direction.value = 'forward';
    $('profileCrossings').hidden = physical || direction.options.length < 2;
    $('fieldQualityControls').hidden = !field;
    const sources = physical ? physicalSources() : (data().channels || data().sources).filter(s => !field || s.wave);
    const selected = source.value;
    source.replaceChildren(...(field ? [] : [opt('','All sources')]),...sources.map(s => opt(s.name,(s.label || s.name)+' '+s.wavelength_nm+' nm')));
    if (sources.some(s => s.name === selected)) source.value = selected;
    const scope = $('profileScope');
    const model = {rays:'Rays',field:'Field',physical:'Physical optics'}[mode.value];
    scope.textContent = scope.title = [model,source.value || 'All sources',
      current?.type === 'monitor' && direction.value].filter(Boolean).join(' · ');
    if (event && event.target !== direction) syncPower?.(selection());
    refresh();
  }
  const info = $('profileInfo'), metrics = $('profileMetrics'), plane = $('profilePlane');
  const extra = $('profileExtraMetrics'), method = $('profileMethod'), position = $('profilePosition');
  function clearProfile() {
    latest = cursor = null;
    $('profilePlots').hidden = true;
    metrics.replaceChildren();
    extra.replaceChildren();
    position.textContent = method.textContent = '';
    $('profileDetails').hidden = true;
    plane.textContent = '';
    state.textContent = '';
    refine.hidden = true;
    info.textContent = current ? 'Computing profile…' : '';
    setIssues('Profiler',[]);
  }
  function pending(refining = false) {
    refine.hidden = true;
    $('exportProfile').disabled = true;
    state.className = 'meta';
    if (mode.value !== 'rays') {
      const previous = latest || metrics.children.length;
      const label = refining ? 'Provisional' : 'Previous';
      state.textContent = (previous ? label+' image and values · ' : '') +
        (refining ? 'Calculating full profile…' : 'Updating field…');
    }
    if (mode.value === 'rays' && metrics.children.length) state.textContent = 'Previous image and values';
    if (!refining) plane.textContent = 'Updating…';
  }
  function receive(result,draft,waiting,calculateFull) {
    if (!visible() || !current) return;
    const issues = (result.diagnostics || []).map(text=>({text}));
    const message = result.error || result.message;
    if (message) {
      const dark = result.dark || result.wave?.port_power != null && result.wave.port_power <= result.ray_power*1e-12;
      issues.push({text:current.name+' — '+message,error:!!result.error || !dark,target:{element:current.name}});
    }
    setIssues('Profiler',issues);
    const field = mode.value !== 'rays';
    refine.hidden = !calculateFull;
    refine.onclick = calculateFull;
    state.className = 'meta';
    if (field && result.error && latest) {
      plane.textContent = 'Update failed';
      state.textContent = (latest.provisional ? 'Previous provisional' : 'Previous') + ' image and values · ' + result.error;
      return;
    }
    state.textContent = '';
    if (field && !result.error) {
      const n = result.samples || result.image?.length;
      const labels = [result.provisional ? 'Provisional' : 'Full profile'];
      if (n) labels.push(n+' × '+n);
      if (result.ray_limit) labels.push('Ray limit '+result.ray_limit);
      if (result.provisional && result.field_quality === 'fast' && quality.value === 'progressive')
        labels.push('Full profile next');
      state.textContent = labels.join(' · ');
      if (!result.provisional) state.className = 'meta full';
    }
    metrics.replaceChildren();
    extra.replaceChildren();
    method.textContent = '';
    $('profileDetails').hidden = !!result.error;
    position.textContent = result.position ? 'Position ['+result.position.map(v => num(v)).join(', ')+'] mm' : '';
    plane.textContent = (isTrial() ? 'Optimizer trial' : draft ? 'Live draft' : 'Saved') + (waiting ? ' · Updating…' : '');
    if (result.error) {
      latest = null;
      $('profilePlots').hidden = true;
      info.textContent = result.error;
      return;
    }
    const wave = result.wave || {};
    const metric = (title,value,parent = extra) => parent.append(h('div',{},h('small',{text:title}),h('strong',{text:value})));
    const port = field && wave.port_power != null;
    metric(port ? 'Port power' : field && result.ray_power == null ? 'Field power' : 'Geometric power',
      num(port ? wave.port_power : result.power ?? result.ray_power,6) ?? '—',metrics);
    if (result.power != null && result.launched_power > 0) metric('Throughput · launch',num(100*result.power/result.launched_power,5)+'%',metrics);
    if (port && result.ray_power != null) metric('Geometric power',num(result.ray_power,6));
    if (result.peak_per_mm2 != null) metric('Peak power / mm²',num(result.peak_per_mm2,5));
    if (wave.paths != null) metric('Paths',wave.paths);
    if (wave.coupling != null) metric('Fibre coupling',num(100*wave.coupling,5)+'%');
    if (wave.coupled_power != null) metric('Coupled power',num(wave.coupled_power,6));
    if (wave.visibility != null) metric('Visibility',num(wave.visibility,4));
    if (wave.beam_diameter_mm) metric('D4σ diameter',wave.beam_diameter_mm.map(x => num(x,4)).join(' × ')+' mm');
    if (!result.image || !result.power) {
      latest = null;
      $('profilePlots').hidden = true;
      info.textContent = result.message || 'No signal for this source and direction. Check the plane position and normal.';
      return;
    }
    const notes = [result.solver === 'mesh' ? 'Physical optics (mesh). Coordinates follow the detector axes.' :
      result.model === 'physical' ?
      'Physical optics ('+result.solver.replaceAll('_',' ')+'). Coordinates follow the beam through each fold.' :
      field ? 'Traced field. Paths of this source interfere. Different sources are independent.' :
      'Geometric irradiance from weighted ray hits. This view omits diffraction and interference.'];
    if (result.samples > result.image.length) notes.push('The display averages pixels. Metrics use the full calculation grid.');
    if (!field && !data().sources.some(s => s.wave)) notes.push('For fringes, choose a Gaussian source or enable diffraction on a collimated source.');
    if (wave.visibility != null) notes.push('Visibility measures integrated path overlap. Local fringes can be sharp even when this value is low.');
    notes.push(...(result.diagnostics || []));
    method.textContent = notes.join(' ');
    info.textContent = '';
    $('exportProfile').disabled = !!waiting;
    $('profilePlots').hidden = false;
    draw(result);
  }
  mode.onchange = direction.onchange = source.onchange = update;
  function open(el, settings, reload=false) {
    if (settings?.model !== 'physical' && powerSettings) settings = {...settings,...powerSettings()};
    current = el;
    target.value = el.name;
    target.title = el.name;
    $('profileGoal').hidden = !useAsGoal || !data().editor;
    body.hidden = false;
    if (!dialog.open) $('monitorEmpty').hidden = true;

    const d = data().report.detectors[el.name];
    const recorded = el.type === 'monitor' ? el.entry?.direction || 'both' : 'forward';
    $('profileTitle').textContent = el.name + ' Beam profile';
    direction.replaceChildren(...(recorded === 'both' ? [opt('both','Both'),opt('forward','Forward'),opt('backward','Backward')] : [opt(recorded,recorded === 'forward' ? 'Forward' : 'Backward')]));
    const hasWave = data().sources.some(s => s.wave);
    mode.options[0].disabled = !hasWave;
    $('physicalOption').disabled = recorded === 'backward' || !physicalSources().length;
    mode.value = hasWave && d?.wave ? 'field' : 'rays';
    if (recorded === 'both' && mode.value === 'field' && d.wave?.skipped?.includes('both directions')) direction.value = 'forward';
    source.replaceChildren();
    if (settings) {
      if (settings.model === 'physical') {
        if (!$('physicalOption').disabled) mode.value = 'physical';
      } else mode.value = hasWave ? settings.model : 'rays';
      if (recorded === 'both' && settings.direction) direction.value = settings.direction;
      if (settings.source) source.append(opt(settings.source,settings.source));
    }
    if (!reload) {
      if (dialog.open) restore();
      else switchTab('monitors');
    }
    update();
  }
  function selection() {
    return {detector:current.name,source:source.value,direction:direction.value,model:mode.value,
      ...(mode.value !== 'rays' && {field_quality:quality.value})};
  }
  function query() {
    return current && visible() ? selection() : null;
  }
  function load(scene) {
    const items = (scene?.elements || []).filter(isPlane);
    const prior = current && selection();
    target.replaceChildren(...items.map(el=>opt(el.name,el.name)));
    const el = items.find(e => e.name === current?.name);
    if (pinned && !el) {
      selectedPlane = null;
      pin(false);
    }
    if (!dialog.open) tab.append(body);
    body.hidden = !items.length;
    $('monitorEmpty').hidden = !!items.length && !dialog.open;
    if (items.length) open(el || items.find(e=>e.type==='monitor') || items[0],el && prior,true);
    else {
      current = null;
      clearProfile();
      if (dialog.open) dialog.close();
    }
  }
  function selectPower(settings) {
    if (!current) return;
    mode.value = settings.model;
    source.replaceChildren(opt(settings.source,settings.source));
    update();
  }
  return {open,load,query,receive,pending,selectPower,follow,pin,pinned:()=>pinned,snapshot:()=>current && selection()};
}
