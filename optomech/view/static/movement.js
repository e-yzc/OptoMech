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

export function installMovement({$,h,state,arrange,status,directions=()=>[],showPitch}) {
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
  const basis = h('select',{id:'moveBasis','aria-label':'Movement direction'});
  const distance = h('input',{id:'moveDistance',type:'number',required:'',value:0,step:'any'});
  const world = h('div',{class:'row'},offsets.map((input,i) => h('label',{},'Δ'+'XYZ'[i]+' (mm)',input)));
  const along = h('label',{},'Distance (mm)',distance);
  const title = h('h1',{id:'moveTitle',text:'Move exactly',title:'Drag to reposition'});
  basis.onchange = () => {
    world.hidden = !!+basis.value;
    along.hidden = distance.disabled = !world.hidden;
    for (const input of offsets) input.disabled = world.hidden;
  };
  const form = h('form',{id:'moveForm'},
    title,subject,
    h('div',{class:'row'},h('label',{},'Direction',basis),along),
    world,
    h('p',{class:'meta',text:'For beam motion, select a ray segment first, then the component. Shift-click cycles overlapping targets.'}),
    h('div',{class:'row'},h('label',{},'Nudge step (mm)',nudge),
      h('span',{class:'meta',text:'Arrows to nudge, Page Up/Down for Z. Hold Shift or Ctrl for 10×.'})),
    error,
    h('div',{class:'row'},
      h('button',{id:'moveCancel',type:'button',class:'btn',text:'Cancel',onclick:() => dialog.close()}),
      h('button',{id:'moveApply',type:'submit',class:'btn primary',text:'Apply'})));
  const dialog = h('dialog',{id:'moveDialog','aria-labelledby':'moveTitle'},form);
  document.body.append(dialog);
  let drag;
  function place(x,y) {
    dialog.style.left = Math.max(4,Math.min(x,innerWidth-dialog.offsetWidth-4))+'px';
    dialog.style.top = Math.max(4,Math.min(y,innerHeight-dialog.offsetHeight-4))+'px';
  }
  title.onpointerdown = e => {
    if (e.button || !e.isPrimary) return;
    title.setPointerCapture(e.pointerId);
    drag = {id:e.pointerId,x:e.clientX-dialog.offsetLeft,y:e.clientY-dialog.offsetTop};
  };
  title.onpointermove = e => {
    if (drag?.id === e.pointerId) place(e.clientX-drag.x,e.clientY-drag.y);
  };
  title.onlostpointercapture = () => { drag = null; };
  window.addEventListener('resize',() => { if (dialog.open) place(dialog.offsetLeft,dialog.offsetTop); });
  dialog.onkeydown = e => {
    if (e.key === 'Escape') { e.stopPropagation(); dialog.close(); }
  };

  const invalid = 'Check that every selected component has a valid, editable position.';
  function blocked({names,isLocked}) {
    if (!names.length) return 'Select a component to move.';
    if (names.some(name => isLocked(name))) return 'Unlock the selection before moving it.';
  }
  let selection, version, vectors;
  function open() {
    const current = state();
    if (!current.enabled) return;
    $('arrangeMenu').hidePopover();
    const warning = blocked(current);
    if (warning) return status(warning,true);
    selection = [...current.names];
    version = current.data.version;
    vectors = directions();
    basis.replaceChildren(h('option',{value:0,text:'World XYZ'}),
      ...vectors.map(({label},i) => h('option',{value:i+1,text:label})));
    subject.textContent = selection.length === 1 ? 'Offset '+selection[0]+' from its current position.' :
      'Apply the same offset to all '+selection.length+' selected components.';
    form.reset();
    nudge.value = step;
    error.hidden = true;
    basis.onchange();
    if (!dialog.open) {
      dialog.show();
      const stage = $('stage').getBoundingClientRect();
      place(stage.right-dialog.offsetWidth-12,stage.top+12);
    }
    offsets[0].select();
  }
  form.onsubmit = event => {
    event.preventDefault();
    const current = state();
    const changed = !current.enabled || current.data.version !== version || selection.length !== current.names.length ||
      selection.some((name,i) => name !== current.names[i]);
    const warning = changed ? 'The selection or design changed. Reopen Move exactly.' : blocked(current);
    const basisIndex = +basis.value-1;
    const vector = vectors[basisIndex];
    const now = vector && directions().find(d => d.label === vector.label);
    if (vector && (!now || vector.axis.some((v,i) => v !== now.axis[i]))) {
      error.textContent = 'The direction changed. Reopen Move exactly.';
      error.hidden = false;
      return;
    }
    const delta = vector ? vector.axis.map(v => v*distance.valueAsNumber) : offsets.map(input => input.valueAsNumber);
    if (warning || !arrange.translate(delta)) {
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
    if (!event.ctrlKey && event.key.toLowerCase() === 'm') {
      event.preventDefault();
      if (!event.repeat) open();
      return;
    }
    if (!current.names.length) return;
    const spatial = current.view === 'persp' || current.view === 'iso';
    const key = event.key.toLowerCase();
    if (!event.shiftKey && !event.ctrlKey && !event.repeat && event.target.closest?.('#stage') &&
        (key === 'r' || (spatial && ['t','y'].includes(key)))) {
      event.preventDefault();
      const index = key === 'y' ? 2 : (key === 't' || current.view === 'side') ? 1 : 0;
      const warning = blocked(current);
      const pitch = !warning && index === 1 && arrange.pitchWarning?.();
      if (pitch) {
        if (current.names.length === 1) showPitch?.();
        status(pitch);
        return;
      }
      if (warning || !arrange.rotate45(index)) status(warning || (index === 2 ?
        'Roll requires an ungrouped optic with an editable axial angle.' : 'Check the selected orientations.'),true);
      else status('');
      return;
    }
    const delta = nudgeDelta(event.key,current.view,step*(event.shiftKey || event.ctrlKey ? 10 : 1));
    if (!delta) return;
    event.preventDefault();
    const warning = blocked(current);
    if (warning || !arrange.translate(delta)) status(warning || invalid,true);
    else status('');
  });
  return open;
}
