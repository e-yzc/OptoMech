// Store just the affected numeric fields. Keeping the original values lets us
// merge individual axes without overwriting unrelated edits to the YAML.
export function captureFields(data, drafts) {
  const rows = [];
  for (const [key, props] of drafts) {
    const [group,name] = JSON.parse(key);
    const item = data[group].find(item => item.name === name);
    const entry = item?.entry;
    if (!entry) continue;
    for (const [prop,values] of Object.entries(props)) {
      const original = prop === 'wavelength_nm' ? [String(entry[prop])] : [entry[prop] ?? item.defaults?.[prop] ?? 0].flat();
      values.forEach((value,i) => {
        if (String(original[i]) !== String(value)) rows.push({group,name,prop,i,value,original:original[i]});
      });
    }
  }
  return rows;
}

export function compareFields(data, rows) {
  return rows.flatMap(row => {
    const {group,name,prop,i,value,original} = row;
    const item = data[group]?.find(item => item.name === name);
    const entry = item?.entry;
    const angle = ['yaw_deg','pitch_deg'].includes(prop) && entry && !entry.axis &&
      ('yaw_deg' in entry || 'pitch_deg' in entry);
    const values = prop === 'wavelength_nm' && entry?.[prop] != null ? [String(entry[prop])] :
      [entry?.[prop] ?? item?.defaults?.[prop] ?? (angle ? 0 : null)].flat();
    if (String(values[i]) === String(value)) return [];
    return [{...row, values, available:prop === 'wavelength_nm' ? values[i] != null : Number.isFinite(values[i]), conflict:values[i] !== original}];
  });
}

export function mergeFields(rows) {
  const result = new Map();
  for (const {group,name,prop,i,value,values,available} of rows) {
    if (!available) continue;
    const key = JSON.stringify([group,name]);
    if (!result.has(key)) result.set(key,{});
    const changes = result.get(key);
    changes[prop] ??= values.map(String);
    changes[prop][i] = value;
  }
  return result;
}

export function fieldRecovery({$,h,restore}) {
  const dialog = $('recoverFields');
  // Home also manages the key when the file is renamed or deleted between editor sessions.
  const key = window.frameElement?.dataset.recoveryKey ?? 'optomech.fields.1:' + location.pathname;
  let initialized = false;
  function discard() {
    try { sessionStorage.removeItem(key); } catch {}
  }
  function save(data,drafts) {
    if (!initialized || dialog.open || !data?.editor) return;
    if (!drafts.size) return discard();
    try { sessionStorage.setItem(key,JSON.stringify(captureFields(data,drafts))); } catch {}
  }
  function review(data, external, resumed) {
    if (!data.editor || (initialized && !external)) return;
    initialized = true;
    if (resumed) return;
    let rows = external;
    if (!rows) {
      try { rows = JSON.parse(sessionStorage.getItem(key)); } catch { return; }
    }
    if (!rows?.length) return;
    const changes = compareFields(data,rows);
    if (!changes.length) return discard();
    const keep = $('keepFields');
    $('recoveryTitle').textContent = external ? 'Design changed on disk' : 'Recover unsaved edits';
    const selected = new Set();
    const refresh = () => { keep.disabled = !selected.size; };
    $('recoveryRows').replaceChildren(...changes.map(row => {
      const {name,prop,values,i,value,available,conflict} = row;
      const label = name+' '+prop+(values.length > 1 ? ' '+'XYZ'[i] : '');
      const check = h('input',{type:'checkbox','aria-label':'Keep '+label});
      check.disabled = !available;
      check.checked = available && !conflict;
      if (check.checked) selected.add(row);
      check.onchange = () => {
        if (check.checked) selected.add(row); else selected.delete(row);
        refresh();
      };
      return h('tr',{},h('td',{},check),h('td',{text:label}),h('td',{text:available ? values[i] : 'Unavailable'}),
        h('td',{text:value === '' ? '(empty)' : value}));
    }));
    refresh();
    dialog.oncancel = event => event.preventDefault();
    $('discardFields').onclick = () => { discard(); dialog.close(); };
    keep.onclick = () => {
      dialog.close();
      restore(mergeFields(selected));
    };
    dialog.showModal();
  }
  return {save,review,discard};
}
