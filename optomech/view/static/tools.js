// Local 20-unit stroke icons keep the editor available in offline workspaces.
const paths = {
  designStudio:'M10 2a8 8 0 1 0 0 16c4 0-2-6 4-6 6 0 4-10-4-10ZM5.5 9h.2M8 6h.2M12 6h.2M14.5 9h.2',
  snapBtn:'M10 2v16M3.07 6l13.86 8M3.07 14l13.86-8',
  addTools:'M10 3v14M3 10h14',
  select:'M3 2l14 8-6 1-3 6z',
  measureTools:'M2 13L13 2l5 5L7 18zM6 9l2 2m1-5 2 2m1-5 2 2',
  note:'M3 3h14v10l-4 4H3zM13 17v-4h4M6 7h8M6 10h4',
  arrange:'M3 2v16M6 4h11v4H6zM6 12h7v4H6z',
  mountTools:'M10 2a5 5 0 1 0 0 10 5 5 0 1 0 0-10ZM8 12v4h4v-4M4 18h12',
  persp:'M10 1.8 18 6v8l-8 4.2L2 14V6zM2 6l8 4 8-4m-8 4v8',
  schematic:'M2 10h16M8 2c-4 5-4 11 0 16 4-5 4-11 0-16ZM2 5h6l9 5-9 5H2',
  fit:'M2 7V2h5m6 0h5v5m0 6v5h-5m-6 0H2v-5M7 10h6m-3-3v6',
  undo:'M7 4 2 9l5 5M2 9h10a5 5 0 0 1 5 5v2',
  redo:'M13 4l5 5-5 5m5-5H8a5 5 0 0 0-5 5v2',
  saveAll:'M3 2h11l3 3v13H3zM6 2v6h7V2M6 18v-6h8v6',
  keys:'M2 4h16v12H2zM5 8h.2m3 0h.2m3 0h.2m3 0h.2M6 12h8',
  search:'M14 8.5a5.5 5.5 0 1 1-11 0 5.5 5.5 0 1 1 11 0ZM13 13l5 5',
  viewTools:'M2 10q8-13 16 0-8 13-16 0ZM13 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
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

export function toolbar($) {
  const compact = matchMedia('(max-width: 1020px)');
  function layout() {
    $('views').popover = compact.matches ? 'auto' : null;
    $('viewTools').hidden = !compact.matches;
  }
  compact.onchange = layout;
  layout();
  const tip = document.createElement('div');
  tip.id = 'toolTip';
  tip.hidden = true;
  document.body.append(tip);
  let timer;
  function hide() { clearTimeout(timer); tip.hidden = true; }
  for (const button of $('toolbar').querySelectorAll('button')) {
    const name = button.id || button.dataset.mode || button.dataset.view;
    const caption = button.getAttribute('aria-label') || button.textContent;
    button.setAttribute('aria-label',caption);
    const label = document.createElement('span');
    label.textContent = caption;
    button.replaceChildren(label);
    if (paths[name]) button.prepend(icon(name));
    const key = {persp:'1',top:'2',side:'3',schematic:'4',iso:'5',fit:'F'}[button.dataset.view];
    if (key) {
      const kbd = document.createElement('kbd');
      kbd.textContent = key;
      button.append(kbd);
      button.setAttribute('aria-keyshortcuts',key);
    }
    const hint = button.title || caption;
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
    if (button.dataset.view) {
      const updateTitle = () => compact.matches ? button.title = hint : button.removeAttribute('title');
      compact.addEventListener('change',updateTitle);
      updateTitle();
    }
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
}

export function commandPalette($, run) {
  const dialog = $('commands'), search = $('commandSearch'), list = $('commandList');
  const commands = [...list.querySelectorAll('[data-command]')];
  for (const item of document.querySelectorAll('#views button, button[data-mode], #addMonitor, #arrange, #designStudio')) {
    const button = document.createElement('button');
    const prefix = item.dataset.view ? 'View ' : item.dataset.mode ? 'Tool ' : '';
    button.textContent = prefix + (item.getAttribute('aria-label') || item.firstChild.textContent.trim());
    button.dataset.command = item.id || item.dataset.mode || item.dataset.view;
    button.onclick = () => { dialog.close(); item.click(); };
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
      button.hidden = !button.textContent.toLowerCase().includes(query);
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
