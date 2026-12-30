// Local 20-unit stroke icons keep the editor available in offline workspaces.
const paths = {
  moreTools:'M4 10h.5M9.75 10h.5M15.5 10h.5',
  snapBtn:'M10 2v16M3.07 6l13.86 8M3.07 14l13.86-8',
  add:'M6 2Q-1 10 6 18Q13 10 6 2ZM12 10h7m-3.5-3.5v7',
  addSource:'M2 6h9v8H2zM11 10h7m-3-3 3 3-3 3',
  addMonitor:'M2 3h16v11H2zM6 17h8m-4-3v3M5 9h2l2-3 2 5 2-3h2',
  distributeTools:'M2 3v14M18 3v14M8 5h4v10H8zM4 10h2m8 0h2',
  select:'M3 2l14 8-6 1-3 6z',
  measureTools:'M2 13L13 2l5 5L7 18zM6 9l2 2m1-5 2 2m1-5 2 2',
  arrange:'M3 2v16M6 4h11v4H6zM6 12h7v4H6z',
  mountTools:'M10 2a5 5 0 1 0 0 10 5 5 0 1 0 0-10ZM8 12v4h4v-4M4 18h12',
  persp:'M10 1.8 18 6v8l-8 4.2L2 14V6zM2 6l8 4 8-4m-8 4v8',
  schematic:'M2 10h16M8 2c-4 5-4 11 0 16 4-5 4-11 0-16ZM2 5h6l9 5-9 5H2',
  fit:'M2 7V2h5m6 0h5v5m0 6v5h-5m-6 0H2v-5M7 10h6m-3-3v6',
  undo:'M7 4 2 9l5 5M2 9h10a5 5 0 0 1 5 5v2',
  redo:'M13 4l5 5-5 5m5-5H8a5 5 0 0 0-5 5v2',
  saveAll:'M3 2h11l3 3v13H3zM6 2v6h7V2M6 18v-6h8v6',
  search:'M14 8.5a5.5 5.5 0 1 1-11 0 5.5 5.5 0 1 1 11 0ZM13 13l5 5',
};
export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg'), path = document.createElementNS(ns,'path');
  for (const [key,value] of Object.entries({viewBox:'0 0 20 20',width:17,height:17,fill:'none',
    stroke:'currentColor','stroke-width':1.65,'stroke-linejoin':'round','stroke-linecap':'round','aria-hidden':true})) {
    svg.setAttribute(key,value);
  }
  path.setAttribute('d',paths[name]);
  svg.append(path);
  return svg;
}

function viewControls($) {
  const menu = $('views'), toggle = $('viewTools');
  const items = [...$('viewGroup').querySelectorAll('[data-view]'),
    ...menu.querySelectorAll('button')];
  const keys = new Map(items.map(b => [b.getAttribute('aria-keyshortcuts'), b.dataset.view]));
  function show(view) {
    const active = items.find(b => b.dataset.view === view);
    for (const item of items) {
      item.classList.toggle('on',item === active);
      item.setAttribute('aria-pressed',String(item === active));
    }
    const label = active.getAttribute('aria-label');
    const inMenu = menu.contains(active);
    toggle.querySelector('span').textContent = inMenu ? label : '';
    toggle.classList.toggle('on',inMenu);
    toggle.setAttribute('aria-label',inMenu ? 'Other 3D views, current view '+label : 'Other 3D views');
  }
  return {keys,show,has:view => items.some(b => b.dataset.view === view)};
}

export function toolbar($) {
  const tip = document.createElement('div');
  tip.id = 'toolTip';
  tip.hidden = true;
  document.body.append(tip);
  let timer;
  function hide() { clearTimeout(timer); tip.hidden = true; }
  for (const button of document.querySelectorAll('#toolbar button, #viewGroup button, #views button')) {
    const name = button.id || button.dataset.mode || button.dataset.view;
    const caption = button.getAttribute('aria-label') || button.textContent;
    button.setAttribute('aria-label',caption);
    const label = document.createElement('span');
    label.textContent = button.closest('#addTools') ? button.textContent : caption;
    button.replaceChildren(label);
    if (paths[name]) button.prepend(icon(name));
    const key = button.getAttribute('aria-keyshortcuts');
    if (key && button.closest('#views')) {
      const kbd = document.createElement('kbd');
      kbd.textContent = key;
      button.append(kbd);
    }
    const hint = (button.title || caption) + (key && button.dataset.view ? ' ('+key+')' : '');
    button.removeAttribute('title');
    button.onfocus = button.onpointerenter = () => {
      hide();
      timer = setTimeout(() => {
        if (button.title || button.closest('[popover]') || document.querySelector(':popover-open,dialog:modal')) return;
        const rect = button.getBoundingClientRect();
        tip.textContent = button.dataset.hint || hint;
        tip.hidden = false;
        tip.style.left = Math.max(4,Math.min(innerWidth-tip.offsetWidth-4,rect.left))+'px';
        tip.style.top = rect.bottom+7+'px';
      },300);
    };
    button.onblur = button.onpointerleave = button.onpointerdown = hide;
    const menu = button.popoverTargetElement;
    if (!menu) continue;
    menu.addEventListener('beforetoggle', event => {
      if (event.newState !== 'open') return;
      const box = button.getBoundingClientRect();
      menu.style.left = Math.max(4,Math.min(innerWidth-184,box.left))+'px';
      menu.style.top = box.bottom+6+'px';
    });
    menu.addEventListener('click', e => {
      if (e.target.closest('button') && menu.matches(':popover-open')) menu.hidePopover();
    });
  }
  window.addEventListener('blur',hide);
  window.addEventListener('keydown',hide);
  return viewControls($);
}

export function commandPalette($, run, extra = []) {
  const dialog = $('commands'), search = $('commandSearch'), list = $('commandList');
  const commands = [...list.querySelectorAll('[data-command]')];
  const enabled = new Map();
  for (const item of document.querySelectorAll('button[data-view], button[data-mode], #addMonitor, #arrange, #distributeTools, #designStudio')) {
    const button = document.createElement('button');
    const prefix = item.dataset.view ? 'View ' : item.dataset.mode ? 'Tool ' : '';
    button.textContent = prefix + (item.getAttribute('aria-label') || item.firstChild.textContent.trim());
    const key = item.getAttribute('aria-keyshortcuts');
    if (key) {
      const hint = document.createElement('kbd');
      hint.textContent = key;
      button.append(hint);
    }
    button.dataset.command = item.id || item.dataset.mode || item.dataset.view;
    button.onclick = () => { dialog.close(); item.click(); };
    list.append(button);
    commands.push(button);
  }
  for (const {label,aliases,run:activate,enabled:available} of extra) {
    const button = document.createElement('button');
    button.textContent = label;
    button.dataset.command = label;
    button.dataset.aliases = aliases || '';
    if (available) enabled.set(button,available);
    button.onclick = () => {
      dialog.close();
      if (!available || available()) activate();
    };
    list.append(button);
    commands.push(button);
  }
  for (const button of commands) {
    if (button.onclick) continue;
    button.onclick = () => { dialog.close(); run(button.dataset.command); };
  }
  let visible, index;
  function highlight(next) {
    visible[index]?.classList.remove('chosen');
    index = next;
    visible[index]?.classList.add('chosen');
    visible[index]?.scrollIntoView({block:'nearest'});
  }
  search.oninput = () => {
    const query = search.value.trim().toLowerCase();
    visible = commands.filter(button => {
      button.classList.remove('chosen');
      const text = button.textContent+' '+(button.dataset.aliases || '');
      button.hidden = !text.toLowerCase().includes(query) || enabled.get(button)?.() === false;
      return !button.hidden && !button.parentElement.hidden;
    });
    $('noCommands').hidden = !!visible.length;
    highlight(0);
  };
  search.onkeydown = event => {
    if (!visible.length) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      visible[index].click();
    }
    else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      highlight((index + (event.key === 'ArrowDown' ? 1 : -1) + visible.length) % visible.length);
    }
  };
  return () => {
    search.value = '';
    dialog.showModal();
    search.oninput();
    search.focus();
  };
}
