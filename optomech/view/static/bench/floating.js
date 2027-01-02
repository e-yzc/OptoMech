let topWindow = 8;
export function raiseWindow(host) {
  host.style.zIndex = ++topWindow;
}

// Prefer an unoccupied strip when opening a new window beside an existing one.
export function windowLeft(width,ignore) {
  const windows = [...document.querySelectorAll('.floatDock, #profileDialog[open]')]
    .filter(el => el !== ignore).map(el => el.getBoundingClientRect()).sort((a,b) => a.left-b.left);
  let x = 10;
  for (const r of windows) {
    if (x+width+8 <= r.left) break;
    x = Math.max(x,r.right+10);
  }
  return x+width <= innerWidth ? x : Math.max(10,innerWidth-width-10);
}

// Keep this window independent of the stage's pointer capture and camera controls.
export function floatingProfile(dialog) {
  dialog.addEventListener('pointerdown',() => raiseWindow(dialog));
  const bar = dialog.querySelector('#profileBar'), toggle = dialog.querySelector('#profileToggle');
  const title = dialog.querySelector('#profileTitle');
  let drag, placed = false;
  const clamp = (x,limit) => Math.max(6, Math.min(x,limit-6));
  function move(left,top) {
    dialog.style.left = clamp(left,innerWidth-dialog.offsetWidth)+'px';
    dialog.style.top = clamp(top,innerHeight-dialog.offsetHeight)+'px';
  }
  function fit() {
    if (dialog.open && dialog.offsetWidth) move(dialog.offsetLeft,dialog.offsetTop);
  }
  new ResizeObserver(fit).observe(dialog);
  window.addEventListener('resize',fit);
  function minimize(value) {
    dialog.classList.toggle('minimized',value);
    toggle.textContent = value ? 'Restore' : 'Minimize';
    toggle.setAttribute('aria-expanded',String(!value));
    fit();
  }
  toggle.onclick = () => minimize(!dialog.classList.contains('minimized'));
  bar.onpointerdown = e => {
    if (!e.isPrimary || e.button || e.target.closest('button,form')) return;
    bar.setPointerCapture(e.pointerId);
    drag = {id:e.pointerId,x:e.clientX-dialog.offsetLeft,y:e.clientY-dialog.offsetTop};
  };
  bar.onpointermove = e => {
    if (drag?.id === e.pointerId) move(e.clientX-drag.x,e.clientY-drag.y);
  };
  bar.onlostpointercapture = () => { drag = null; };
  dialog.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      dialog.close();
      return;
    }
    if (e.target !== title) return;
    const dx = 16*((e.key === 'ArrowRight')-(e.key === 'ArrowLeft'));
    const dy = 16*((e.key === 'ArrowDown')-(e.key === 'ArrowUp'));
    if (!dx && !dy) return;
    e.preventDefault();
    e.stopPropagation();
    if (e.shiftKey && !dialog.classList.contains('minimized')) {
      if (dx) dialog.style.width = dialog.offsetWidth+dx+'px';
      if (dy) dialog.style.height = dialog.offsetHeight+dy+'px';
    } else move(dialog.offsetLeft+dx,dialog.offsetTop+dy);
  });
  return function restore() {
    raiseWindow(dialog);
    minimize(false);
    if (!placed) {
      const top = innerWidth <= 900 ? innerHeight*.55 : document.getElementById('stage').getBoundingClientRect().top+8;
      move(windowLeft(dialog.offsetWidth,dialog),top);
      placed = true;
    }
  };
}

// The mount editor stays within the stage until the first manual drag.
export function floatingMount(panel,bar) {
  let moved = false;
  let drag;
  function place(left,top) {
    panel.style.left = Math.max(6,Math.min(left,innerWidth-panel.offsetWidth-6))+'px';
    panel.style.top = Math.max(6,Math.min(top,innerHeight-panel.offsetHeight-6))+'px';
  }
  panel.addEventListener('pointerdown',() => raiseWindow(panel));
  bar.onpointerdown = event => {
    if (!event.isPrimary || event.button || event.target.closest('button')) return;
    bar.setPointerCapture(event.pointerId);
    drag = {x:event.clientX-panel.offsetLeft,y:event.clientY-panel.offsetTop};
  };
  bar.onpointermove = event => {
    if (!drag) return;
    moved = true;
    panel.style.removeProperty('--mount-room');
    place(event.clientX-drag.x,event.clientY-drag.y);
  };
  bar.onlostpointercapture = () => { drag = null; };
  function fit() {
    if (panel.hidden) return;
    if (moved) { place(panel.offsetLeft,panel.offsetTop); return; }
    const top = Math.max(6,document.getElementById('stage').getBoundingClientRect().top+8);
    panel.style.setProperty('--mount-room',Math.max(130,innerHeight-top-8)+'px');
    place(innerWidth-panel.offsetWidth-8,top);
  }
  new ResizeObserver(fit).observe(panel);
  window.addEventListener('resize',fit);
  return fit;
}
