// A versioned dependency check is advisory. The actual edit rechecks the file
// and traces the entire candidate before writing anything.
export async function confirmRemoval({$,h,getJSON,data,names,notes,drafts,save,locks,groups,measurementCount}) {
  const dialog = $('deleteDialog'), confirm = $('deleteConfirm'), cancel = $('deleteCancel');
  const check = $('deleteCheck'), warnings = $('deleteWarning');
  const items = [...data.sources,...data.elements].filter(item => names.includes(item.name));
  if (items.length !== names.length) return;
  $('deleteTitle').textContent = names.length === 1 ? 'Delete component?' : 'Delete '+names.length+' components?';
  $('deleteItems').replaceChildren(...items.map(item => h('li',{},h('b',{text:item.name}),
    h('span',{text:item.part || item.type}))));
  warnings.replaceChildren();
  function warn(text) { warnings.append(h('p',{text})); }
  for (const item of items) {
    const hardware = Object.values(item.stack?.parts || {}).map(p => p?.part_number).filter(Boolean);
    if (item.stack || item.entry?.mount || item.entry?.body) {
      warn(item.name+' will also lose its attached hardware'+(hardware.length ? ' ('+hardware.join(', ')+')' : '')+'.');
    }
  }
  const pinned = notes.filter(note => names.includes(note.anchor?.element)).length;
  if (pinned) warn('Pinned notes will remain in Notes without their component ('+pinned+').');
  if (measurementCount) warn('This also removes '+measurementCount+
    (measurementCount === 1 ? ' linked measurement.' : ' linked measurements.')+' Undo restores the full selection and its measurements.');
  if ([...drafts.keys()].some(k => names.includes(JSON.parse(k)[1]))) {
    warn('Unsaved edits to these components will be discarded. Undo restores their saved values.');
  }
  const version = data.version;
  const units = groups.units(names);
  cancel.disabled = false;
  confirm.disabled = true;
  check.textContent = 'Checking scene references…';
  cancel.onclick = () => dialog.close();
  dialog.oncancel = e => { if (cancel.disabled) e.preventDefault(); };
  dialog.showModal();
  const controller = new AbortController();
  dialog.addEventListener('close',() => controller.abort(),{once:true});
  try {
    await getJSON('./api/check-delete?version='+encodeURIComponent(version),{
      method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({names}),signal:controller.signal});
    if (controller.signal.aborted || !dialog.open) return;
    check.textContent = 'This saves the deletion and retraces the scene. You can undo it.';
    confirm.disabled = false;
  } catch (error) {
    if (!controller.signal.aborted) check.textContent = 'Cannot delete. '+error.message;
    return;
  }
  confirm.onclick = async () => {
    if (!groups.unchanged(names,units)) {
      confirm.disabled = true;
      check.textContent = 'Grouping changed in another window. Cancel and review the selection before deleting.';
      return;
    }
    // The confirmation may have stayed open while another window locked an item.
    if (locks.blocked(names)) {
      confirm.disabled = true;
      check.textContent = 'The selection is now locked. Cancel and unlock it before deleting.';
      return;
    }
    confirm.disabled = cancel.disabled = true;
    check.textContent = 'Retracing…';
    try {
      await save({op:'delete',names},version);
      dialog.close();
    } catch (error) {
      check.textContent = 'Could not delete. '+error.message;
      cancel.disabled = false;
    }
  };
}

// A lock protects the pose in this editor. Keep it local to the design so a
// lock change never rewrites a scene or invalidates its optical results.
export function componentLocks({h,state,remember,refresh,status}) {
  let locked = new Set(), key, temporary = false;
  function load(force = false) {
    if (temporary || (key && !force)) return;
    key ??= window.frameElement?.dataset.lockKey ??
      'optomech.locks.1:' + JSON.stringify([location.pathname,state().data?.file]);
    try {
      const names = JSON.parse(localStorage.getItem(key));
      locked = new Set(Array.isArray(names) ? names.filter(name => typeof name === 'string') : []);
    } catch { temporary = true; }
  }
  window.addEventListener('storage',event => {
    if (!key || temporary || (event.key !== key && event.key !== null)) return;
    // Read the current value. A queued event can predate a subsequent local edit.
    const before = locked;
    load(true);
    refresh(state().names.some(name => before.has(name) !== locked.has(name)));
  });
  function isLocked(name) {
    load();
    return locked.has(name);
  }
  // History only owns the names actually changed by this toggle. Undoing an
  // unrelated movement or cancelling a drag must never replay old window state.
  function apply({names,lock}) {
    load(true);
    for (const name of names) {
      if (lock) locked.add(name);
      else locked.delete(name);
    }
    try {
      if (locked.size) localStorage.setItem(key,JSON.stringify([...locked].sort()));
      else localStorage.removeItem(key);
    } catch {
      temporary = true;
      status('Locks are available only until this editor closes.',true);
    }
    refresh(true);
  }
  function blocked(names) {
    load(true);
    const name = names.find(isLocked);
    if (name === undefined) return false;
    status(name+' is locked. Unlock it before moving or deleting it.',true);
    return true;
  }
  function toggle() {
    toggleNames(state().names);
  }
  function toggleNames(names) {
    const {data,enabled} = state();
    if (!enabled) return;
    const items = [...data.sources,...data.elements];
    if (!names.length || names.some(name => !items.some(item => item.name === name && item.entry))) {
      return status('Select a source or component to lock.');
    }
    load(true);
    const unlock = names.every(isLocked);
    const changed = names.filter(name => isLocked(name) === unlock);
    remember({lockChange:{names:changed,lock:unlock}});
    status((unlock ? 'Unlocked ' : 'Locked ')+(names.length === 1 ? names[0] : names.length+' components'));
    apply({names:changed,lock:!unlock});
  }
  function label(names) {
    return (names.every(isLocked) ? 'Unlock ' : 'Lock ')+(names.length === 1 ? 'component' : 'selection');
  }
  function actionButton() {
    const {names} = state();
    return h('button',{id:'lockComponent',class:'btn',type:'button',text:label(names),onclick:toggle,
      title:'Toggle protection against moving and deleting (L)', 'aria-keyshortcuts':'L'});
  }
  return {isLocked,apply,blocked,toggle,toggleNames,label,actionButton};
}

export function componentMenu({$,h,stage,canvas,pick,select,inspectSelection,editAction,state,frame,mount,profile,note,fit,locks,groups,moveExactly,replaceAction}) {
  const menu = $('componentMenu');
  const command = navigator.platform.includes('Mac') ? '⌘ ' : 'Ctrl+';
  function action(label,run,key='',danger=false) {
    menu.append(h('button',{role:'menuitem',class:danger ? 'danger' : '',onclick:() => {
      menu.hidePopover();
      run();
    }},label,key ? h('kbd',{text:key}) : null));
  }
  function show(event,hit) {
    const {enabled,data,names} = state();
    if (!enabled) return;
    event.preventDefault();
    menu.replaceChildren();
    const item = [...data.sources,...data.elements].find(i => i.name === hit?.name);
    if (item) {
      const kind = data.sources.includes(item) ? 'source' : 'element';
      const group = names.includes(item.name) ? names : groups.members(item.name);
      const single = group.length === 1;
      const target = {kind,name:item.name,role:hit.role};
      select(target,group);
      menu.append(h('strong',{text:single ? item.name : group.length+' selected'}));
      if (single) action('Properties',() => inspectSelection(target));
      action('Frame selection',() => frame(group));
      const locked = group.some(locks.isLocked);
      if (!locked) action('Move exactly…',moveExactly,'M');
      const replace = kind === 'element' && !locks.isLocked(item.name) && replaceAction(item);
      if (replace) action(single ? 'Replace component…' : 'Replace '+item.name+'…',replace);
      if (groups.canGroup(group)) action('Group selection',() => editAction('group'),command+'G');
      if (groups.canUngroup(group)) action('Ungroup',() => editAction('ungroup'),command+'Shift+G');
      action(locks.label(group),locks.toggle,'L');
      if (single && ['monitor','detector'].includes(item.type)) action('Beam profile',() => profile(item));
      if (group.every(name => data.elements.some(el => el.name === name && el.type !== 'monitor')) &&
          !Object.values(data.report.mechanics?.cages || {}).some(c => c.members.some(n => group.includes(n)))) {
        action(single ? 'Edit mount' : 'Edit mounts',mount);
      }
      if (single) {
        action('Pin a note',() => note(item));
        action('Add relative to this',() => editAction('i'));
      }
      menu.append(h('hr'));
      action('Copy',() => editAction('c'),command+'C');
      action('Duplicate',() => editAction('d'),command+'D');
      if (!locked) {
        menu.append(h('hr'));
        action(single ? 'Delete component' : 'Delete selection',() => editAction('delete'),'Del',true);
      }
    } else if (hit?.kind === 'ray') {
      select(hit);
      action('Inspect ray',() => inspectSelection(hit));
      action('Add component on ray',() => editAction('i'));
      action('Add monitor on ray',() => $('addMonitor').click());
    } else {
      action('Fit bench',fit);
      action('Add component',() => editAction('i'),command+'I');
      action('Add source',() => editAction('j'),command+'J');
      action('Add monitor',() => $('addMonitor').click());
      action('Paste',() => editAction('v'),command+'V');
      action('Find component',() => editAction('f'),command+'F');
    }
    menu.showPopover();
    menu.style.left = Math.max(4,Math.min(event.clientX,innerWidth-menu.offsetWidth-5))+'px';
    menu.style.top = Math.max(4,Math.min(event.clientY,innerHeight-menu.offsetHeight-5))+'px';
    menu.querySelector('button').focus({preventScroll:true});
  }
  menu.onkeydown = e => {
    if (!['ArrowDown','ArrowUp','Home','End'].includes(e.key)) return;
    e.preventDefault();
    const buttons = [...menu.querySelectorAll('button')];
    const next = buttons.indexOf(document.activeElement)+(e.key === 'ArrowDown' ? 1 : -1);
    buttons[e.key === 'Home' ? 0 : e.key === 'End' ? buttons.length-1 : (next+buttons.length)%buttons.length].focus();
  };
  $('tree').oncontextmenu = e => {
    const row = e.target.closest('.tree-i,[data-component]');
    if (row) show(e,{name:row.dataset.name || row.dataset.component});
  };
  // OrbitControls pans on right-drag. Some platforms fire contextmenu on
  // press, others on release, so decide on pointerup and suppress the native menu.
  let down;
  canvas.addEventListener('pointerdown',e => {
    down = e.button === 2 ? {x:e.clientX,y:e.clientY} : null;
  });
  canvas.addEventListener('pointercancel',() => down = null);
  canvas.addEventListener('pointerup',e => {
    if (e.button === 2 && down && Math.hypot(e.clientX-down.x,e.clientY-down.y)<4 && state().enabled) {
      show(e,pick(e,true));
    }
    down = null;
  });
  stage.addEventListener('contextmenu',e => {
    const label = e.target.closest('.label[data-component]');
    if (label) show(e,{name:label.dataset.component});
    else if (e.target === canvas) e.preventDefault();
  });
}
