import { floatingProfile } from './floating.js';

// A monitor is a passive plane. Its normal is the direction of forward travel.
export function planeAt(data, selection) {
  if (selection?.kind === 'ray') {
    const i = data.seg_info.findIndex(([id,,bounce],j) => id === selection.id && bounce === selection.bounce &&
      data.seg_branch[j] === selection.branch);
    if (i >= 0) {
      const seg = data.segments[i], delta = seg.slice(0,3).map((v,j) => seg[j+3]-v);
      const t = Math.max(.001, Math.min(.999, selection.t ?? .5));
      return {position:delta.map((v,j) => seg[j]+v*t), axis:delta, note:'Normal aligned with the selected ray.'};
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

export function profiles({$,h,num,refresh,data}) {
  const dialog = $('profileDialog'), source = $('profileSource'), mode = $('profileModel'), direction = $('profileDirection');
  const opt = (value,text) => h('option',{value,text});
  const restore = floatingProfile(dialog);
  let current, cursor;
  dialog.onclose = refresh;
  function draw(result) {
    const map = $('profileMap'), values = result.image, n = values.length;
    heatmap(map,result);
    const bin = result.model === 'rays' ? .5 : 0;
    const coord = (i,axis) => result.center_mm[axis]+result.size_mm[axis]*((i+bin)/(n-1+2*bin)-.5);
    const section = (x,y) => {
      cursor = [x/(n-1),y/(n-1)];
      $('crossX').style.left = 100*(x+.5)/n+'%';
      $('crossY').style.bottom = 100*(y+.5)/n+'%';
      $('profilePoint').textContent = 'X ' + num(coord(x,0),4)+' mm   ·   Y '+num(coord(y,1),4)+' mm   ·   '+(100*values[y][x]).toFixed(1)+'% of peak';
      graph($('profileX'),values[y],'#ff935f',coord(0,0),coord(n-1,0));
      graph($('profileY'),values.map(row => row[x]),'#70ceff',coord(0,1),coord(n-1,1));
    };
    map.onpointermove = map.onclick = event => {
      const rect = map.getBoundingClientRect();
      const pixel = f => Math.max(0,Math.min(n-1,Math.floor(f*n)));
      section(pixel((event.clientX-rect.left)/rect.width),pixel(1-(event.clientY-rect.top)/rect.height));
    };
    map.ondblclick = () => section(n>>1,n>>1);
    section(...(cursor || [.5,.5]).map(f => Math.round(f*(n-1))));
  }
  function update() {
    const field = mode.value === 'field';
    const sources = data().sources.filter(s => !field || s.wave);
    const selected = source.value;
    source.replaceChildren(...(field ? [] : [opt('','All sources')]),...sources.map(s => opt(s.name,s.name+' · '+s.wavelength_nm+' nm')));
    if (sources.some(s => s.name === selected)) source.value = selected;
    refresh();
  }
  const info = $('profileInfo'), metrics = $('profileMetrics'), plane = $('profilePlane');
  function receive(result,draft,waiting) {
    if (!dialog.open) return;
    const field = mode.value === 'field';
    metrics.replaceChildren();
    plane.textContent = (draft ? 'Live draft' : 'Saved') + (result.position ? ' · ['+result.position.map(v => num(v)).join(', ')+'] mm' : '') + (waiting ? ' · Updating…' : '');
    if (result.error) {
      $('profilePlots').hidden = true;
      info.textContent = result.error;
      return;
    }
    const wave = result.wave || {};
    const metric = (title,value) => metrics.append(h('div',{},h('small',{text:title}),h('strong',{text:value})));
    if (field && wave.port_power != null) metric('Port power',num(wave.port_power,6));
    metric(field && result.ray_power == null ? 'Power' : 'Ray power',num(result.ray_power ?? result.power,6));
    if (result.power != null && result.launched_power > 0) metric('Throughput · launch',num(100*result.power/result.launched_power,5)+'%');
    if (field && result.image?.length === 65) metric('Preview','65 × 65');
    if (wave.paths != null) metric('Paths',wave.paths);
    if (wave.visibility != null) metric('Visibility',num(wave.visibility,4));
    if (wave.beam_diameter_mm) metric('D4σ diameter',wave.beam_diameter_mm.map(x => num(x,4)).join(' × ')+' mm');
    if (!result.image || !result.power) {
      $('profilePlots').hidden = true;
      info.textContent = result.message || 'No signal for this source and direction. Check the plane position and normal.';
      return;
    }
    const notes = [field ? 'Traced field. Paths of this source interfere. Different sources are independent.' :
      'Geometric irradiance from weighted ray hits. This view omits diffraction and interference.'];
    if (!field && !data().sources.some(s => s.wave)) notes.push('For fringes, choose a Gaussian source or enable diffraction on a collimated source.');
    if (wave.paths) notes.push('Visibility measures integrated path overlap. Local fringes can be sharp even when this value is low.');
    notes.push(...(result.diagnostics || []));
    info.textContent = notes.join(' ');
    $('profilePlots').hidden = false;
    draw(result);
  }
  mode.onchange = direction.onchange = source.onchange = update;
  function open(el, settings, reload=false) {
    current = el;

    const d = data().report.detectors[el.name];
    const recorded = el.type === 'monitor' ? el.entry?.direction || 'both' : 'forward';
    $('profileTitle').textContent = el.name + ' · Beam profile';
    if (!reload) {
      cursor = null;
      $('profilePlots').hidden = true;
      metrics.replaceChildren();
      info.textContent = 'Computing profile…';
    }
    direction.replaceChildren(...(recorded === 'both' ? [opt('both','Both'),opt('forward','Forward'),opt('backward','Backward')] : [opt(recorded,recorded === 'forward' ? 'Forward' : 'Backward')]));
    const hasWave = data().sources.some(s => s.wave);
    mode.options[0].disabled = !hasWave;
    mode.value = hasWave && d?.wave ? 'field' : 'rays';
    if (recorded === 'both' && mode.value === 'field' && d.wave?.skipped?.includes('both directions')) direction.value = 'forward';
    source.replaceChildren();
    if (settings) {
      mode.value = hasWave ? settings.model : 'rays';
      if (recorded === 'both') direction.value = settings.direction;
      if (settings.source) source.append(opt(settings.source,settings.source));
    }
    if (!reload) {
      if (!dialog.open) dialog.show();
      restore();
    }
    update();
  }
  function query() {
    if (!dialog.open) return null;
    return {detector:current.name,source:source.value,direction:direction.value,model:mode.value};
  }
  function load(scene) {
    if (!dialog.open) return;
    const el = scene?.elements.find(e => e.name === current.name && ['monitor','detector'].includes(e.type));
    if (el) open(el,query(),true);
    else dialog.close();
  }
  return {open,load,query,receive,pending() { plane.textContent = 'Updating…'; }};
}
