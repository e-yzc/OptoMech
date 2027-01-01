import { modelPreview } from './model-preview.js';
import { placement } from './placement.js';
import { catalogPreferences, catalogScope } from './catalog.js';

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

export function picker(api) {
  const { $, h, getJSON, data, save, status } = api;
  const preview = modelPreview(api);
  let parts, optics, version, mode, selected, suggested, loading = false, busy = false;
  let replacement;
  const dialog = $('partDialog'), list = $('partChoice');
  const {reference,references,number,position,option,loadFoci,resetFoci,refresh,absolute,pose,
    placeOnRay,updateReferences,clearPlacement} =
    placement(api,open,() => ({replacement,busy,mode,selected,version}),partError);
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
    clearPlacement();
    for (const node of paused.splice(0)) node.inert = false;
    for (const id of ['add','addSource','addMonitor']) $(id).classList.remove('on');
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
  return open;
}
