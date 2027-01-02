function preview(points) {
  const canvas = element('canvas','preview','');
  canvas.width = 156; canvas.height = 80;
  canvas.setAttribute('aria-hidden','true');
  canvas.title = 'Top view of saved component positions';
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;
  ctx.scale(2,2);
  if (!points.length) {
    ctx.fillStyle = '#a8d7ff';
    ctx.fillText('YAML',25,23);
    return canvas;
  }
  const xs = points.map(p=>p[0]), ys = points.map(p=>p[1]);
  const left = Math.min(...xs), top = Math.max(...ys);
  const w = Math.max(...xs)-left, h = top-Math.min(...ys);
  const scale = Math.min(60/w,24/h,100);
  for (const [x,y,angle,source] of points) {
    ctx.save();
    ctx.translate(39+(x-left-w/2)*scale,20+(top-y-h/2)*scale);
    ctx.rotate(-angle);
    if (source) {
      ctx.fillStyle = '#ff895a';
      ctx.fillRect(-4,-3,6,6); ctx.fillRect(2,-.7,6,1.4);
    } else {
      ctx.fillStyle = '#a8d7ff';
      ctx.beginPath(); ctx.ellipse(0,0,1.6,5,0,0,2*Math.PI); ctx.fill();
    }
    ctx.restore();
  }
  return canvas;
}
function relativeTime(modified) {
  const age = Math.max(0,Date.now()/1000-modified);
  if (age < 60) return 'Just now';
  const [unit,seconds] = [['year',31536000],['month',2592000],['day',86400],['hour',3600],['minute',60]]
    .find(([,seconds])=>age >= seconds);
  return new Intl.RelativeTimeFormat('en').format(-Math.floor(age/seconds),unit);
}
const editor = file => opened.get(file)?.frame.contentWindow?.__viewer;
function updateTabs() {
  for (const [file,item] of opened) {
    const dirty = !!editor(file)?.dirty();
    if (item.dirty === dirty) continue;
    item.dirty = dirty;
    const name = item.tab.firstChild;
    name.classList.toggle('dirty',dirty);
    name.title = file + (dirty ? ' Unsaved changes' : '');
    name.setAttribute('aria-label',name.title);
    if (item.tag) {
      item.tag.classList.toggle('dirty',dirty);
      item.tag.textContent = dirty ? 'Unsaved' : 'Open';
    }
  }
}
setInterval(updateTabs,350);
window.addEventListener('lens-dirty',updateTabs);
function lensPreview() {
  const icon = $('lens').querySelector('svg').cloneNode(true);
  icon.classList.add('preview');
  return icon;
}
function render() {
  const query = $('filter').value.toLowerCase().trim();
  $('manage').hidePopover();
  $('list').replaceChildren();
  for (const design of designs) {
    const {file,modified,points} = design;
    if (!file.toLowerCase().includes(query)) continue;
    const row = element('button','design','');
    if (design.editor === 'lens') {
      row.append(lensPreview(),element('span','name',file),element('span','tag lens','Lens'));
    } else row.append(preview(points),element('span','name',file));
    const item = opened.get(file);
    if (item) {
      item.tag = element('span','tag','Open');
      item.dirty = undefined;
      row.append(item.tag);
    } else if (storedDraft(file)) row.append(element('span','tag dirty','Unsaved'));
    const date = element('time','date',relativeTime(modified));
    date.title = new Date(modified*1000).toLocaleString();
    date.dateTime = new Date(modified*1000).toISOString();
    row.append(date);
    row.onclick = () => openDesign(file);
    const more = element('button','more','⋯');
    more.title = 'Actions for '+file;
    more.setAttribute('aria-label',more.title);
    more.popoverTargetElement = $('manage');
    more.onclick = () => {
      target = design;
      const menu = $('manage'), rect = more.getBoundingClientRect();
      menu.style.left = Math.max(6,rect.right-168)+'px';
      menu.style.top = (rect.bottom+172 > innerHeight ? Math.max(6,rect.top-164) : rect.bottom+4)+'px';
    };
    const entry = element('div','entry','');
    entry.append(row,more);
    $('list').append(entry);
  }
  updateTabs();
  $('message').textContent = $('list').childElementCount ? '' : query ? 'No matching designs.' :
    'Choose an editor above or drop a YAML file here.';
}
setInterval(() => {
  for (const date of document.querySelectorAll('.date')) date.textContent = relativeTime(Date.parse(date.dateTime)/1000);
},60000);
function examples(items) {
  const lens = template === 'lens';
  $('examples').replaceChildren();
  for (const sample of items) {
    if ((sample.points === null) !== lens) continue;
    const button = element('button','',''), text = element('span','','');
    text.append(element('strong','',sample.title),element('small','',sample.hint));
    button.append(lens ? lensPreview() : preview(sample.points),text);
    button.onclick = () => {
      $('gallery').close();
      begin('example',sample);
    };
    $('examples').append(button);
  }
}
$('browse').disabled = true;
$('closeGallery').onclick = () => $('gallery').close();
async function refresh() {
  const id = ++generation;
  try {
    const result = await (await fetch('/api/designs')).json();
    if (id !== generation) return;
    if (result.error) throw Error(result.error);
    if (!Array.isArray(result.examples)) {
      $('setHome').disabled = true;
      $('browse').disabled = true;
      throw Error('An older OptoMech server is running. Save your work, quit OptoMech and reopen the app.');
    }
    $('setHome').disabled = $('browse').disabled = false;
    $('folder').textContent = $('folder').title = result.folder;
    recoveryKey('');
    designs = result.designs;
    $('browse').onclick = () => {
      examples(result.examples);
      // Cancelling the gallery returns to the current design form.
      $('gallery').showModal();
    };
    render();
  } catch (error) { $('message').textContent = 'Could not load workspace. ' + error.message; }
}
$('filter').oninput = render;
for (const id of ['blank','lens','import']) $(id).onclick = () => begin(id);
const benchTemplates = $('benchTemplates');
$('start').onchange = () => {
  template = $('start').value;
  $('description').textContent = template === 'focus' ? 'Start with a laser, a catalog lens and a camera.' :
    'Start with a 2 mm collimated beam along +X, 75 mm above the table plane.';
};
function begin(id, design) {
  template = id;
  target = design;
  const importing = id === 'import';
  const laser = id === 'blank';
  $('starters').hidden = !laser && id !== 'lens';
  // In macOS WebKit a hidden select can hide the rest of the form from
  // accessibility clients. Only attach the template selector for benches.
  if (laser) $('starters').prepend(benchTemplates);
  else benchTemplates.remove();
  const deleting = id === 'delete';
  $('create').reset();
  $('error').textContent = '';
  const file = design?.file, stem = file?.replace(/\.ya?ml$/i,'');
  const operation = {
    rename:['Rename design','Rename the YAML file and its notes. The scene contents stay unchanged.','Rename',stem],
    duplicate:['Duplicate design','Copy '+file+' with its saved notes, groups and measurements.','Create copy',stem+' copy'],
    delete:['Delete design?','Permanently delete '+file+' and its saved notes. This cannot be undone.','Delete'],
    example:[design?.title,design?.hint,'Create copy',design?.id],
    lens:['Lens Design','Add surfaces individually or paste prescription rows from a spreadsheet.','Create lens'],
    import:['Import YAML','A copy will be saved in your workspace. The original stays unchanged.','Import copy']
  }[id] || ['Bench Builder',
    'Start with a 2 mm collimated beam along +X, 75 mm above the table plane.','Create design'];
  $('heading').textContent = operation[0];
  $('description').textContent = operation[1];
  if (deleting && storedDraft(file)) $('description').textContent += ' This also discards unsaved edits.';
  $('submit').textContent = operation[2];
  $('submit').classList.toggle('delete',deleting);
  $('naming').hidden = $('name').disabled = deleting;
  $('name').value = operation[3] || '';
  $('name').placeholder = id === 'lens' ? 'Untitled lens' : 'Design name';
  $('upload').hidden = !importing;
  $('file').required = importing;
  $('laser').hidden = $('wavelength').disabled = !laser;
  if (!$('dialog').open) $('dialog').showModal();
  if (deleting) $('cancel').focus();
  else if (importing) $('file').focus();
  else { $('name').focus(); $('name').select(); }
}
for (const button of $('manage').querySelectorAll('button')) button.onclick = async () => {
  $('manage').hidePopover();
  const action = button.dataset.operation;
  const {file} = target, state = editor(file);
  if (state?.saving()) return alert('Wait for '+file+' to finish saving.');
  if (action === 'export') {
    if (state?.sceneDirty()) return alert('Save your edits before exporting.');
    try {
      const response = await fetch('/api/export?file='+encodeURIComponent(file));
      if (!response.ok) throw Error((await response.json()).error);
      const link = element('a','','');
      link.download = file;
      link.href = URL.createObjectURL(await response.blob());
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),10000);
    } catch (error) { alert('Could not export '+file+'. '+error.message); }
    return;
  }
  if (state?.dirty()) return alert('Save or discard your edits to '+file+' first.');
  begin(action,target);
};
$('home').ondragover = event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  $('home').classList.add('dropping');
};
$('home').ondragleave = event => {
  if (!$('home').contains(event.relatedTarget)) $('home').classList.remove('dropping');
};
$('home').ondrop = event => {
  event.preventDefault();
  $('home').classList.remove('dropping');
  const files = event.dataTransfer.files;
  if (files.length !== 1 || !/\.ya?ml$/i.test(files[0].name)) return alert('Drop one YAML scene file.');
  begin('import');
  $('file').files = files;
  $('file').onchange();
  $('name').focus();
};
$('file').onchange = () => { $('name').value = $('file').files[0]?.name.replace(/\.ya?ml$/i,'') || ''; };
$('plus').onclick = () => {
  const active = [...opened.values()].find(item => !item.frame.inert);
  if (active?.type === 'lens') return begin('lens');
  show();
  $('home').scrollTop = 0;
  $('blank').focus();
};
$('cancel').onclick = () => $('dialog').close();
$('create').onsubmit = async event => {
  event.preventDefault();
  $('submit').disabled = $('cancel').disabled = true;
  try {
    const request = {name:$('name').value,template};
    if (target?.file) {
      const state = editor(target.file);
      if (state?.dirty() || state?.saving()) throw Error('Save or discard your edits first.');
      Object.assign(request,{action:template,file:target.file,version:target.version});
    } else if (template === 'example') request.example = target.id;
    else if (template === 'import') request.yaml = await $('file').files[0].text();
    else if (template === 'blank' || template === 'focus') {
      const value = $('wavelength').value.trim();
      const lines = (value.startsWith('[') && value.endsWith(']') ? value.slice(1,-1) : value).split(',').map(Number);
      if (lines.some(v => !Number.isFinite(v) || v <= 0) || new Set(lines).size !== lines.length)
        throw Error('Enter distinct positive wavelengths in nm, e.g. 488, 532, 640.');
      request.wavelength = lines.length === 1 ? lines[0] : lines;
    }
    const response = await fetch('/api/designs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
    const result = await response.json();
    if (result.error) throw Error(result.error);
    updateRecovery(request,result);
    $('dialog').close();
    $('filter').value = '';
    if (template === 'rename' || template === 'delete') {
      const item = opened.get(target.file);
      if (item) {
        item.tab.remove(); item.frame.remove(); opened.delete(target.file);
      }
      if (item && template === 'rename') openDesign(result.file, target.editor);
      else refresh();
    } else openDesign(result.file, result.editor || target?.editor);
  } catch (error) { $('error').textContent = error.message; }
  finally { $('submit').disabled = $('cancel').disabled = false; }
};
$('dialog').oncancel = e => { if ($('submit').disabled) e.preventDefault(); };
window.workspaceAction = key => {
  if (key === 'n') $('plus').click();
  else if (key === 'lens') $('lens').click();
  else if (key === 'l') $('import').click();
  else if (key === 'o') { show(); $('filter').focus(); $('filter').select(); }
};
window.addEventListener('keydown', event => {
  if (document.querySelector('dialog[open]') || !(event.metaKey || event.ctrlKey)) return;
  const key = event.key.toLowerCase();
  if (['o','l','n'].includes(key)) {
    event.preventDefault();
    window.workspaceAction(key === 'o' && event.shiftKey ? 'l' : key);
  } else if (!$('home').hidden && key === 'f') {
    event.preventDefault(); $('filter').focus();
  } else if ($('home').hidden && ['c','v','d','s','z','y','i','j','f','g'].includes(key)) {
    event.preventDefault();
    const action = key === 'g' ? (event.shiftKey ? 'ungroup' : 'group') : key === 'z' && event.shiftKey ? 'y' : key;
    if (!event.repeat) document.querySelector('iframe:not([inert])')?.contentWindow.__viewer?.editAction(action);
  }
});
window.addEventListener('focus', () => { if ($('home')?.hidden === false) refresh(); });
// The workspace owns the tab list. Each frame owns its drafts and view.
const reloadKey = 'optomech.workspace.reload';
let originalHTML, previousHTML, checking = false;
async function checkHome() {
  if (checking || document.hidden || document.querySelector('dialog[open]')) return;
  checking = true;
  try {
    const r = await fetch('./',{cache:'no-store'});
    if (!r.ok) return;
    const html = await r.text();
    originalHTML ??= html;
    const changed = html !== originalHTML && html === previousHTML;
    previousHTML = html;
    if (!changed || document.querySelector('dialog[open]') || document.activeElement === $('filter')) return;
    const tabs = [...opened.values()].map(({frame}) => frame.contentWindow?.__viewer);
    if (!tabs.every(tab => tab?.canReload?.())) return;
    const active = [...opened].find(([,item]) => !item.frame.inert)?.[0];
    sessionStorage.setItem(reloadKey, JSON.stringify({files:[...opened.keys()],active,filter:$('filter').value}));
    if (!tabs.every(tab => tab.prepareReload())) {
      tabs.forEach(tab => tab.cancelReload());
      sessionStorage.removeItem(reloadKey);
      return;
    }
    location.reload();
  } catch { /* A temporary server outage should leave the workspace open. */ }
  finally { checking = false; }
}
if ($('quit').hidden && !window.bench) {
  checkHome();
  setInterval(checkHome,2000);
} else if (!$('quit').hidden) {
  async function checkUpdate() {
    if (!$('update')) return;
    try {
      if (!document.hidden && (await (await fetch('/api/update',{cache:'no-store'})).json()).ready) {
        $('update').hidden = false;
        return;
      }
    } catch { /* The workspace may be shutting down. */ }
    setTimeout(checkUpdate,15000);
  }
  checkUpdate();
}
refresh().then(() => {
  let state;
  try { state = JSON.parse(sessionStorage.getItem(reloadKey)); } catch { return; }
  if (!state) return;
  sessionStorage.removeItem(reloadKey);
  $('filter').value = state.filter;
  for (const file of state.files) if (designs.some(d => d.file === file)) openDesign(file);
  show(opened.has(state.active) ? state.active : null);
});
