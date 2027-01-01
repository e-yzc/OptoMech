const $ = id => document.getElementById(id);
const opened = new Map();
let designs = [], template, generation = 0, target;
function element(tag, cls, text) {
  const node = document.createElement(tag);
  node.className = cls;
  node.textContent = text;
  return node;
}
const switches = {bench:$('benchBuilder'),lens:$('lensDesign')};
let visit = 0;
for (const [type,button] of Object.entries(switches)) {
  button.onclick = () => {
    const last = [...opened.values()].filter(item => item.type === type)
      .sort((a,b) => b.visit - a.visit)[0];
    if (last) show(last.frame.title);
    else begin(type === 'lens' ? 'lens' : 'blank');
  };
}
function show(file) {
  const current = opened.get(file);
  $('switches').hidden = !current;
  $('plus').hidden = !current;
  $('plus').title = current?.type === 'lens' ? 'New lens' : 'New design';
  $('plus').setAttribute('aria-label', $('plus').title);
  if (current) current.visit = ++visit;
  for (const [type,button] of Object.entries(switches)) {
    button.setAttribute('aria-pressed', String(type === current?.type));
  }
  $('library').classList.toggle('active', !file);
  $('home').hidden = !!file;
  document.title = (file || 'Designs') + ' OptoMech';
  window.bench?.select(file);
  for (const [key, {frame, tab}] of opened) {
    frame.inert = key !== file;
    tab.classList.toggle('active', key === file);
    if (key === file) frame.focus();
    if (key === file) tab.scrollIntoView({block:'nearest',inline:'nearest'});
  }
  if (!file) refresh();
}
const designBase = file => '/design/' + encodeURIComponent(file) + '/';
// Preserve existing recovery keys in the initial workspace, and isolate same-named
// designs in any other folder opened in this browser session.
function recoveryKey(file) {
  const key = 'optomech.fields.1:' + (window.bench ? 'srcdoc' : '') + designBase(file);
  const folder = $('folder').textContent;
  try {
    const first = sessionStorage.getItem('optomech.initialFolder');
    if (!first) sessionStorage.setItem('optomech.initialFolder',folder);
    if (!first || first === folder) return key;
  } catch { /* Private browsing can disable session storage. */ }
  return key + encodeURIComponent(folder);
}
const lockKey = file => 'optomech.locks.1:' + JSON.stringify([$('folder').textContent,file]);
const groupKey = file => 'optomech.groups.1:' + JSON.stringify([$('folder').textContent,file]);
const measureKey = file => 'optomech.measures.1:' + JSON.stringify([$('folder').textContent,file]);
function storedDraft(file) {
  try { return sessionStorage.getItem(recoveryKey(file)); } catch { return null; }
}
function updateRecovery(request, result) {
  // Copies inherit assemblies and dimensions. Locks stay with the original.
  try {
    for (const key of [lockKey,groupKey,measureKey]) {
      const old = key(request.file);
      const carry = request.action === 'rename' || (key !== lockKey && request.action === 'duplicate');
      const value = carry && localStorage.getItem(old);
      if (result.file) {
        if (value) localStorage.setItem(key(result.file),value);
        else localStorage.removeItem(key(result.file));
      }
      if (request.action === 'delete' || (request.action === 'rename' && request.file !== result.file)) {
        localStorage.removeItem(old);
      }
    }
  } catch {} // Private browsing may disable local storage.
  // Only a successful rename carries edits. A new file must never inherit an old draft.
  const draft = request.action === 'rename' && storedDraft(request.file);
  try {
    if (request.action === 'rename' || request.action === 'delete') {
      sessionStorage.removeItem(recoveryKey(request.file));
    }
    if (result.file) {
      if (draft) sessionStorage.setItem(recoveryKey(result.file),draft);
      else sessionStorage.removeItem(recoveryKey(result.file));
    }
  } catch {
    if (draft) alert('The design was renamed, but the browser could not store its unsaved edits.');
  }
}
function openDesign(file, type = designs.find(d => d.file === file)?.editor) {
  if (!opened.has(file)) {
    const tab = element('div','tab','');
    const name = element('button','',file);
    const lens = type === 'lens';
    name.dataset.editor = lens ? 'Lens' : 'Bench';
    tab.classList.toggle('lens',lens);
    const close = element('button','','×');
    close.title = 'Close ' + file;
    close.setAttribute('aria-label',close.title);
    const frame = document.createElement('iframe');
    frame.title = file;
    const base = designBase(file);
    frame.dataset.recoveryKey = recoveryKey(file);
    frame.dataset.lockKey = lockKey(file);
    frame.dataset.groupKey = groupKey(file);
    frame.dataset.measureKey = measureKey(file);
    if (lens) {
      frame.dataset.file = file;
      if (window.bench) {
        fetch('/lens.html').then(response => response.text()).then(html => frame.srcdoc = html)
          .catch(error => alert(error.message));
      } else frame.src = '/lens.html';
    } else if (window.bench) {
      frame.dataset.base = base;
      frame.srcdoc = window.bench.editor;
    } else {
      const quality = new URLSearchParams(location.search).get('field_quality');
      frame.src = quality ? base + '?field_quality=' + encodeURIComponent(quality) : base;
    }
    name.onclick = () => show(file);
    function removeTab() {
      const active = !frame.inert;
      tab.remove(); frame.remove(); opened.delete(file);
      if (active) show(Array.from(opened.keys()).at(-1));
      else render();
    }
    close.onclick = () => {
      const state = editor(file);
      if (state?.saving()) return;
      if (!state?.dirty()) return removeTab();
      const prompt = $('closeDesign'), save = $('saveExit');
      $('closeFile').textContent = file;
      $('closeError').textContent = '';
      $('cancelExit').onclick = () => prompt.close();
      prompt.onclose = () => {
        $('discardExit').onclick = save.onclick = null;
        if (!frame.inert && frame.isConnected) frame.focus();
      };
      prompt.oncancel = event => { if (save.disabled) event.preventDefault(); };
      $('discardExit').onclick = () => {
        state.discardRecovery();
        prompt.close();
        removeTab();
      };
      save.onclick = async () => {
        const buttons = prompt.querySelectorAll('button');
        for (const button of buttons) button.disabled = true;
        save.textContent = 'Saving…';
        $('closeError').textContent = '';
        try {
          await state.saveForClose();
          if (editor(file) !== state || state.dirty()) throw Error('Review the remaining edits before closing.');
          prompt.close();
          removeTab();
        } catch (error) {
          $('closeError').textContent = error.message;
        } finally {
          for (const button of buttons) button.disabled = false;
          save.textContent = 'Save & Exit';
          if (prompt.open) $('cancelExit').focus();
        }
      };
      prompt.showModal();
    };
    tab.append(name,close);
    $('tabs').append(tab);
    $('surface').append(frame);
    opened.set(file,{frame,tab,type:lens?'lens':'bench'});
  }
  show(file);
}
$('library').onclick = () => show();
$('setHome').hidden = !!window.bench;
$('setHome').onclick = () => {
  $('homePath').value = $('folder').textContent;
  $('homeError').textContent = '';
  $('homeDialog').showModal();
  $('homePath').select();
};
$('homeCancel').onclick = () => $('homeDialog').close();
$('homeForm').onsubmit = async event => {
  event.preventDefault();
  if ([...opened.keys()].some(file => !editor(file) || editor(file).dirty() || editor(file).saving())) {
    $('homeError').textContent = 'Finish loading and save or close edited designs first.';
    return;
  }
  $('homeApply').disabled = true;
  try {
    const response = await fetch('/api/home',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({folder:$('homePath').value})});
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    for (const {frame,tab} of opened.values()) { frame.remove(); tab.remove(); }
    opened.clear();
    $('filter').value = '';
    $('homeDialog').close();
    show();
  } catch (error) { $('homeError').textContent = error.message; }
  finally { $('homeApply').disabled = false; }
};
$('quit').onclick = async () => {
  const editors = [...opened.values()].map(({frame}) => frame.contentWindow?.__viewer);
  if (editors.some(editor => editor?.saving() || editor?.dirty())) {
    return alert('Save or close your edited designs before quitting.');
  }
  if (!confirm('Stop OptoMech for all browser windows? Save any changes in other windows first.')) return;
  try {
    const response = await fetch('/api/quit',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    if (!response.ok) throw new Error();
    document.body.replaceChildren(element('main','','OptoMech has stopped. You can close this tab.'));
  } catch {
    alert('Could not confirm that OptoMech stopped.');
  }
};
