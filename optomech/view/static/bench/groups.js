// Grouping is an editor preference. The first member stays the reference even
// when the user picks a different part of the assembly.
export function componentGroups({state,remember,refresh,status}) {
  let key, temporary = false, stored = [], indexed, visible;
  const byName = new Map();

  function load(force = false) {
    if (temporary || (key && !force)) return;
    key ??= window.frameElement?.dataset.groupKey ??
      'optomech.groups.1:' + JSON.stringify([location.pathname,state().data?.file]);
    let raw;
    try { raw = localStorage.getItem(key); }
    catch { temporary = true; return; }
    let groups;
    try { groups = JSON.parse(raw); } catch {}
    const seen = new Set();
    stored = [];
    for (const group of Array.isArray(groups) ? groups : []) {
      if (!Array.isArray(group) || group.length < 2 || new Set(group).size !== group.length ||
          group.some(name => typeof name !== 'string' || seen.has(name))) continue;
      stored.push(group);
      for (const name of group) seen.add(name);
    }
    visible = null;
  }
  window.addEventListener('storage',event => {
    if (!key || temporary || (event.key !== key && event.key !== null)) return;
    load(true);
    refresh();
  });

  // During a server undo, the old component list can still be on screen.
  // Filter only when reading, so restored components recover their groups.
  function list() {
    load();
    const {data} = state();
    if (visible && indexed === data) return visible;
    indexed = data;
    byName.clear();
    const names = new Set([...(data?.elements || []),...(data?.sources || [])].map(item => item.name));
    visible = stored.map(group => group.filter(name => names.has(name))).filter(group => group.length > 1);
    for (const group of visible) for (const name of group) byName.set(name,group);
    return visible;
  }
  function members(name) {
    list();
    return byName.get(name) || [name];
  }
  function units(names) {
    const seen = new Set(), result = [];
    for (const name of names) {
      if (seen.has(name)) continue;
      const group = members(name);
      result.push(group);
      for (const member of group) seen.add(member);
    }
    return result;
  }
  const expand = names => units(names).flat();
  // A storage event may still be queued when a modal or drag finishes.
  // Check only the affected assemblies, including their reference order.
  function unchanged(names,expected) {
    load(true);
    const current = units(names);
    return current.flat().length === names.length && JSON.stringify(current) === JSON.stringify(expected);
  }
  function toggle(names,hitName) {
    const current = expand(names), group = members(hitName);
    return current.includes(hitName) ? current.filter(name => !group.includes(name)) : current.concat(group);
  }
  const canGroup = names => units(names).length > 1;
  const canUngroup = names => names.some(name => members(name).length > 1);

  // Undo changes only the touched assemblies. Never restore an entire stale
  // collection over unrelated changes from another window.
  function replace(before,after,positions) {
    const removed = new Set(before);
    const previous = before.map(group => stored.indexOf(group));
    stored = stored.filter(group => !removed.has(group));
    // Put the numbered groups back in their old slots on undo.
    after.forEach((group,i) => stored.splice(positions?.[i] ?? stored.length,0,group));
    visible = null;
    if (!temporary) {
      try {
        if (stored.length) localStorage.setItem(key,JSON.stringify(stored));
        else localStorage.removeItem(key);
      } catch { temporary = true; }
    }
    if (temporary) status('Groups are available only until this editor closes.',true);
    return {before:after,after:before,positions:previous};
  }
  function touching(names) {
    const targets = new Set(names);
    return stored.filter(group => group.some(name => targets.has(name)));
  }
  function apply({before,after,positions}) {
    load(true);
    const current = touching([...before,...after].flat());
    if (current.length !== before.length || before.some(group =>
      !current.some(other => group.length === other.length && group.every((name,i) => name === other[i])))) {
      status('Grouping changed in another window. Kept the newer groups.',true);
      return {before:[],after:[]};
    }
    return replace(current,after,positions);
  }
  function change(grouping) {
    const {names,enabled,data} = state();
    if (!enabled) return;
    load(true);
    if (grouping ? !canGroup(names) : !canUngroup(names)) {
      return status(grouping ? 'Select at least two components or groups.' : 'Select a group first.');
    }
    const selected = expand(names);
    const editable = new Set([...data.sources,...data.elements].filter(item => item.entry).map(item => item.name));
    if (selected.some(name => !editable.has(name))) return status('Select editable components to group.');
    const before = touching(selected);
    status(grouping ? 'Grouped '+selected.length+' components' : 'Ungrouped '+before.flat().length+' components');
    remember({groupChange:replace(before,grouping ? [selected] : [])});
    refresh();
  }
  function remove(names) {
    load(true);
    const before = touching(names);
    if (!before.length) return;
    return replace(before,before.map(group => group.filter(name => !names.includes(name))).filter(group => group.length > 1));
  }
  function add(units) {
    const groups = units.filter(group => group.length > 1);
    if (!groups.length) return;
    load(true);
    return replace(touching(groups.flat()),groups);
  }
  return {list,members,units,unchanged,expand,toggle,canGroup,canUngroup,
    group:() => change(true),ungroup:() => change(false),apply,remove,add};
}
