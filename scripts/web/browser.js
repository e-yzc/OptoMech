// Run the regular workspace UI against a local worker, including all design frames.
window.bench = (() => {
  const $ = id => document.getElementById(id);
  const {editor: compressed, runtime, project, worker, notices} = JSON.parse($('bundle').textContent);
  $('bundle').remove();
  const key = 'optomech.browser.files.v1';
  let files = {}, persistent = true;
  try {
    files = JSON.parse(localStorage.getItem(key) || '{}');
    localStorage.setItem(key, JSON.stringify(files));
  } catch { persistent = false; }

  const bar = document.querySelector('nav');
  const status = document.createElement('small');
  status.style.marginLeft = 'auto';
  status.style.whiteSpace = 'nowrap';
  status.textContent = 'Loading optics engine…';
  const save = document.createElement('button');
  save.textContent = 'Export YAML';
  save.hidden = true;
  const about = document.createElement('button');
  function download(name, content) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([content], {type:'text/plain;charset=utf-8'}));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }
  about.onclick = () => download('OptoMech-licenses.txt', notices);
  about.textContent = 'Licenses';
  bar.append(status,save,about);
  function showState() {
    status.textContent = persistent ? 'Browser workspace' : 'Temporary export before closing';
    status.style.color = persistent ? 'var(--accent)' : 'var(--warn)';
  }
  function select(file) {
    save.hidden = !file;
    save.onclick = () => {
      const viewer = document.querySelector('iframe:not([inert])')?.contentWindow.__viewer;
      if (viewer?.sceneDirty() || viewer?.saving()) return alert('Save your edits before exporting.');
      if (typeof files[file] === 'string') download(file, files[file]);
    };
  }
  addEventListener('beforeunload', event => {
    if (persistent || !Object.keys(files).length) return;
    event.preventDefault();
    event.returnValue = true;
  });
  const pending = new Map();
  let next = 0;
  const url = 'data:text/javascript;charset=utf-8,' + encodeURIComponent(worker);
  const engine = new Worker(url,{type:'module'});
  let editor;
  const ready = new Promise((resolve,reject) => {
    function fail(error) {
      status.textContent = 'Engine unavailable';
      for (const task of pending.values()) task.reject(error);
      pending.clear();
      reject(error);
    }
    engine.onerror = event => fail(Error(event.message || 'Worker could not start'));
    engine.onmessage = ({data}) => {
      if (data.error) return fail(Error(data.error));
      if (data.ready) {
        editor = data.editor;
        showState();
        return resolve();
      }
      if (data.files) {
        files = data.files;
        try { localStorage.setItem(key, JSON.stringify(files)); }
        catch { persistent = false; showState(); }
      }
      pending.get(data.id)?.resolve(data);
      pending.delete(data.id);
    };
    engine.postMessage({runtime, project, files, compressed});
  });
  async function request(url, {method = 'GET',body} = {}) {
    await ready;
    const id = ++next;
    const result = await new Promise((resolve,reject) => {
      pending.set(id, {resolve,reject});
      engine.postMessage({id,url,method,body});
    });
    if (url === '/api/designs' && method === 'GET' && result.status === 200) {
      const list = JSON.parse(result.body);
      list.folder = (persistent ? 'Stored in this browser' : 'Temporary session') +
        ' Export YAML to keep a separate copy. Native CAD is unavailable.';
      result.body = JSON.stringify(list);
    }
    return new Response(result.body,{status:result.status, headers:{'Content-Type':'application/json','X-OptoMech-UI':'offline'}});
  }
  window.fetch = request;
  return {get editor() { return editor; }, request, select};
})();
