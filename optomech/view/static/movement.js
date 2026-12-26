// Relative offsets are bench coordinates in mm, independent of zoom and
// schematic compression. Both shortcuts and Move Exactly use the same draft.
function nudgeDelta(key,view,step) {
  const delta = [0,0,0];
  switch (key) {
    case 'ArrowRight': delta[0] = step; break;
    case 'ArrowLeft': delta[0] = -step; break;
    case 'ArrowUp': delta[view === 'side' ? 2 : 1] = step; break;
    case 'ArrowDown': delta[view === 'side' ? 2 : 1] = -step; break;
    case 'PageUp': delta[2] = step; break;
    case 'PageDown': delta[2] = -step; break;
    default: return null;
  }
  return delta;
}

export function installMovement({$,h,state,arrange,status}) {
  const preference = 'optomech.nudgeStep';
  const validStep = value => Number.isFinite(+value) && +value >= 1e-6 ? +value : 1;
  let step = 1;
  try { step = validStep(localStorage.getItem(preference)); } catch {}
  window.addEventListener('storage',e => {
    if (e.key === preference) step = validStep(e.newValue);
  });

  const offsets = [...'XYZ'].map(axis =>
    h('input',{id:'move'+axis,type:'number',required:'',value:0,step:'any'}));
  const nudge = h('input',{id:'nudgeStep',type:'number',required:'',min:1e-6,step:'any'});
  const subject = h('p',{class:'meta',id:'moveSubject'});
  const error = h('p',{class:'miss',id:'moveError',role:'alert'});
  const form = h('form',{id:'moveForm'},
    h('h1',{id:'moveTitle',text:'Move exactly'}),subject,
    h('div',{class:'row'},offsets.map((input,i) => h('label',{},'Δ'+'XYZ'[i]+' (mm)',input))),
    h('div',{class:'row'},h('label',{},'Nudge step (mm)',nudge),
      h('span',{class:'meta',text:'Arrows to nudge, Page Up/Down for Z. Hold Shift or Ctrl for 10×.'})),
    error,
    h('div',{class:'row'},
      h('button',{id:'moveCancel',type:'button',class:'btn',text:'Cancel',onclick:() => dialog.close()}),
      h('button',{id:'moveApply',type:'submit',class:'btn primary',text:'Apply'})));
  const dialog = h('dialog',{id:'moveDialog','aria-labelledby':'moveTitle'},form);
  document.body.append(dialog);

  const invalid = 'Check that every selected component has a valid, editable position.';
  function blocked({names,isLocked}) {
    if (!names.length) return 'Select a component to move.';
    if (names.some(name => isLocked(name))) return 'Unlock the selection before moving it.';
  }
  let selection, version;
  function open() {
    const current = state();
    if (!current.enabled || dialog.open) return;
    $('arrangeMenu').hidePopover();
    const warning = blocked(current);
    if (warning) return status(warning,true);
    selection = [...current.names];
    version = current.data.version;
    subject.textContent = selection.length === 1 ? 'Offset '+selection[0]+' from its current position.' :
      'Apply the same offset to all '+selection.length+' selected components.';
    form.reset();
    nudge.value = step;
    error.hidden = true;
    dialog.showModal();
    offsets[0].select();
  }
  form.onsubmit = event => {
    event.preventDefault();
    const current = state();
    const changed = !current.enabled || current.data.version !== version || selection.length !== current.names.length ||
      selection.some((name,i) => name !== current.names[i]);
    const warning = changed ? 'The selection or design changed. Reopen Move exactly.' : blocked(current);
    if (warning || !arrange.translate(offsets.map(input => input.valueAsNumber))) {
      error.textContent = warning || invalid;
      error.hidden = false;
      return;
    }
    step = nudge.valueAsNumber;
    try { localStorage.setItem(preference,String(step)); } catch {}
    dialog.close();
    status('');
  };
  window.addEventListener('keydown',event => {
    if (event.defaultPrevented || event.isComposing || event.altKey || event.metaKey ||
        event.target.closest?.('input,textarea,select,[contenteditable],#profileDialog,#mountPanel') ||
        document.querySelector('dialog:modal,#partDialog[open],:popover-open')) return;
    const current = state();
    if (!current.enabled) return;
    if (event.shiftKey && !event.ctrlKey && event.key.toLowerCase() === 'm') {
      event.preventDefault();
      if (!event.repeat) open();
      return;
    }
    if (!current.names.length) return;
    const delta = nudgeDelta(event.key,current.view,step*(event.shiftKey || event.ctrlKey ? 10 : 1));
    if (!delta) return;
    event.preventDefault();
    const warning = blocked(current);
    if (warning || !arrange.translate(delta)) status(warning || invalid,true);
    else status('');
  });
  return open;
}
