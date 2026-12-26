// A centre is bound to the named component. Unsnapped picks, including ray
// hits, are fixed world points since the trace can change on every edit.
export const pointCount = {distance:2, angle:3, height:1};

export function positionOf(anchor, data, preview) {
  if (anchor.point) return anchor.point;
  const item = data[anchor.group].find(item => item.name === anchor.name);
  return item && preview(anchor.group,item);
}

function validAnchor(a) {
  if (a?.point) return Array.isArray(a.point) && a.point.length === 3 &&
    a.point.every(Number.isFinite) && typeof a.what === 'string';
  return ['sources','elements'].includes(a?.group) && typeof a.name === 'string';
}

function parse(value) {
  let entries;
  try { entries = JSON.parse(value); } catch {}
  if (!Array.isArray(entries)) return [];
  const seen = new Set();
  return entries.filter(m => {
    if (typeof m?.id !== 'string' || seen.has(m.id) || !Array.isArray(m.anchors) ||
        m.anchors.length !== pointCount[m.kind] || !m.anchors.every(validAnchor)) return false;
    seen.add(m.id);
    return true;
  });
}

// Persist only anchors. Values and projected geometry always come from the
// current bench. Read-only traces and recording steps keep transient rulers.
export function dimensions({remember,refresh,status}) {
  let key, temporary = false, items = [];
  function read() {
    if (!key || temporary) return;
    try { items = parse(localStorage.getItem(key)); }
    catch { temporary = true; }
  }
  function write() {
    if (!key) return;
    if (!temporary) {
      try {
        if (items.length) localStorage.setItem(key,JSON.stringify(items));
        else localStorage.removeItem(key);
      } catch { temporary = true; }
    }
    if (temporary) status('Measurements are available only until this editor closes.',true);
  }
  window.addEventListener('storage',event => {
    if (!key || temporary || (event.key !== key && event.key !== null)) return;
    read();
    refresh();
  });
  function load(data) {
    const next = data.editor ? window.frameElement?.dataset.measureKey ??
      (data.editor.design_id ? 'optomech.measures.1:' + data.editor.design_id : null) : null;
    if (!next || key !== next) items = [];
    key = next;
    read();
    if (!key) return;
    // The server keeps saved undo history across editor closes. Retain linked
    // anchors only while that specific deletion can still be undone. Reusing
    // a name or opening a copy without the history must never revive them.
    const {deletions = [], restored = []} = data.editor;
    let changed = false;
    items = items.filter(m => {
      if (m.deletedBy) {
        if (deletions.some(d => d.id === m.deletedBy)) return true;
        changed = true;
        if (!restored.includes(m.deletedBy)) return false;
        delete m.deletedBy;
      }
      const missing = m.anchors.find(a => !a.point && !data[a.group].some(item => item.name === a.name));
      if (!missing) return true;
      changed = true;
      const deletion = deletions.findLast(d => d.names.includes(missing.name));
      if (!deletion) return false;
      m.deletedBy = deletion.id;
      return true;
    });
    if (changed) write();
  }
  function remove(predicate) {
    const removed = [];
    items = items.filter((item,index) => {
      if (item.deletedBy || !predicate(item)) return true;
      removed.push({item,index});
      return false;
    });
    if (!removed.length) return;
    write();
    return {restore:removed};
  }
  // Inverses touch only the affected IDs, preserving other tabs' additions.
  function apply(change) {
    read();
    if (change.remove) {
      return remove(item => change.remove.includes(item.id)) || {restore:[]};
    }
    const added = [];
    for (const {item,index} of change.restore) {
      if (items.some(m => m.id === item.id)) continue;
      items.splice(index,0,item);
      added.push(item.id);
    }
    if (added.length) write();
    return {remove:added};
  }
  function add(kind,anchors) {
    read();
    const id = Date.now()+'-'+Math.random();
    items.push({id,kind,anchors});
    write();
    if (key) remember({measureChange:{remove:[id]}});
    refresh();
  }
  function clear(id) {
    read();
    const change = remove(m => id === undefined || m.id === id);
    if (key && change) remember({measureChange:change});
    refresh();
  }
  const list = () => items.filter(m => !m.deletedBy);
  return {load,add,clear,apply,list,
    countAttached:names => list().filter(m => m.anchors.some(a => !a.point && names.includes(a.name))).length,
    handoff:() => !key || temporary ? items : undefined,
    resume(saved) { if (saved && (!key || temporary)) items = parse(JSON.stringify(saved)); }};
}
