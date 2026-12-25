import { raiseWindow, windowLeft } from './floating.js';

// Each tab owns one DOM subtree, even when moved between dock groups and windows.
export function docks({$, h, changed}) {
  const app = $('app'), storage = 'optomech.panels.1:' + location.pathname;
  const buttons = [...$('tabs').querySelectorAll('[data-tab]')];
  const id = b => b.dataset.tab, panel = b => $('tab-' + id(b));
  const names = ['left','right','bottom'];
  const narrow = matchMedia('(max-width: 900px)');
  const hosts = {}, widths = {};
  const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
  const menu = h('div',{class:'dockMenu',popover:'auto'});
  const ghost = h('div',{id:'dockGhost',hidden:''});
  document.body.append(menu, ghost);

  function save() {
    const layout = [...app.querySelectorAll('[data-tab]')].map(b => {
      const host = b.closest('.dock');
      const row = {tab:id(b),side:host.dataset.side};
      if (row.side === 'float') {
        const {left,top,width,height} = host.getBoundingClientRect();
        Object.assign(row,{left,top,width,height});
      }
      return row;
    });
    try { localStorage.setItem(storage,JSON.stringify({layout,widths})); } catch {}
  }
  function fit(host, left, top) {
    host.style.left = clamp(left,4,innerWidth-host.offsetWidth-4)+'px';
    host.style.top = clamp(top,4,innerHeight-host.offsetHeight-4)+'px';
  }
  function activate(b) {
    const host = b.closest('.dock');
    for (const item of host.querySelectorAll('[data-tab]')) {
      item.classList.toggle('on',item === b);
      item.setAttribute('aria-pressed',String(item === b));
      panel(item).classList.toggle('on',item === b);
    }
    if (host.dataset.side === 'float') raiseWindow(host);
  }
  function size() {
    for (const side of names) {
      const host = hosts[side], bottom = side === 'bottom';
      const visible = [...host.querySelectorAll('[data-tab]')].some(b => b.style.display !== 'none');
      host.hidden = !visible;
      const extent = bottom ? clamp(widths.bottom || app.clientHeight*.36,110,app.clientHeight*.54)
        : clamp(widths[side] || innerWidth*.27,Math.min(350,innerWidth*.34),innerWidth*.38);
      app.style.setProperty('--'+side,(visible ? extent : 0)+'px');
    }
    for (const win of app.querySelectorAll('.floatDock')) fit(win,win.offsetLeft,win.offsetTop);
  }
  function make(side, host = h('aside'), bar = h('div')) {
    host.className = 'dock '+(side === 'float' ? 'floatDock' : side+'Dock');
    host.dataset.side = side;
    bar.className = 'dockTabs';
    host.prepend(bar);
    if (!host.isConnected) app.append(host);
    const more = h('button',{class:'dockMore',text:'⋯',title:'Move or float panel', 'aria-label':'Panel options',
      onclick:e => showMenu(host.querySelector('[data-tab].on'),e.currentTarget)});
    bar.append(more);
    if (side === 'float') {
      host.onpointerdown = () => raiseWindow(host);
      host.addEventListener('pointerup',save);
    } else {
      const handle = h('div',{class:'splitter',title:'Resize panels'});
      host.append(handle);
      handle.onpointerdown = e => {
        handle.setPointerCapture(e.pointerId);
        const {width,height} = host.getBoundingClientRect();
        handle.onpointermove = p => {
          widths[side] = side === 'bottom' ? height + e.clientY-p.clientY
            : width + (side === 'left' ? 1 : -1)*(p.clientX-e.clientX);
          size();
        };
      };
      handle.onlostpointercapture = () => { handle.onpointermove = null; save(); };
    }
    return host;
  }
  function place(b,side,pos={},before=null) {
    const old = b.closest('.dock');
    const host = hosts[side] || make('float');
    const bar = host.querySelector('.dockTabs');
    bar.insertBefore(b, before || bar.querySelector('.dockMore'));
    if (old !== host) {
      host.append(panel(b));
      const remaining = [...old.querySelectorAll('[data-tab]')].filter(btn => btn.style.display !== 'none');
      if (remaining.length && !remaining.some(btn => btn.classList.contains('on'))) activate(remaining[0]);
      if (old.dataset.side === 'float') old.remove();
    }
    activate(b);
    if (side === 'float') {
      host.style.width = (pos.width || 355)+'px';
      host.style.height = (pos.height || Math.min(innerHeight*.76,590))+'px';
      fit(host,pos.left ?? 16,pos.top ?? 65);
    }
  }
  function move(b,side,pos,before) {
    place(b,side,pos,before);
    size(); save(); changed();
  }
  function showMenu(b,anchor) {
    if (!b) return;
    const action = (text,fn) => h('button',{text,onclick:() => {menu.hidePopover(); fn();}});
    menu.replaceChildren(h('strong',{text:b.firstChild.textContent}),
      action('Float panel',() => move(b,'float',{left:windowLeft(355)})),
      ...names.filter(side => !narrow.matches || side === 'bottom').map(side =>
        action('Dock '+side,() => move(b,side))),
      action('Reset layout',() => { layout(); save(); changed(); }));
    const r = anchor.getBoundingClientRect();
    menu.showPopover();
    menu.style.left = clamp(r.right-menu.offsetWidth,4,innerWidth-menu.offsetWidth-4)+'px';
    menu.style.top = clamp(r.bottom,4,innerHeight-menu.offsetHeight-4)+'px';
  }
  function layout(state={}) {
    Object.keys(widths).forEach(k => delete widths[k]);
    Object.assign(widths,state.widths);
    const seen = new Set();
    for (const row of state.layout || []) {
      const b = buttons.find(btn => id(btn) === row.tab);
      if (!b || seen.has(b) || id(b) === 'session' || ![...names,'float'].includes(row.side)) continue;
      seen.add(b);
      place(b,narrow.matches && row.side !== 'float' ? 'bottom' : row.side,row);
    }
    for (const b of buttons) if (!seen.has(b)) place(b,narrow.matches ? 'bottom' : 'right');
    for (const host of Object.values(hosts)) {
      const first = host.querySelector('[data-tab]');
      if (first) activate(first);
    }
    activate(buttons.find(b => id(b) === 'scene'));
    size();
  }
  for (const side of names) hosts[side] = side === 'right' ? make(side,$('rightDock'),$('tabs')) : make(side);
  function restore() {
    try { layout(JSON.parse(localStorage.getItem(storage)) || {}); } catch { layout(); }
  }
  restore();
  narrow.addEventListener('change',() => {
    const active = buttons.filter(b => b.classList.contains('on'));
    restore();
    for (const b of active) activate(b);
    changed();
  });
  window.addEventListener('resize',size);
  for (const b of buttons) {
    b.title = 'Drag to float or dock Right-click for layout options';
    b.oncontextmenu = e => { e.preventDefault(); showMenu(b,b); };
    b.onclick = () => { activate(b); changed(); };
    b.onpointerdown = e => {
      if (e.button || !e.isPrimary) return;
      const rect = b.getBoundingClientRect(), host = b.closest('.dock');
      const floating = host.dataset.side === 'float';
      const width = floating ? host.offsetWidth : 355, height = floating ? host.offsetHeight : Math.min(innerHeight*.76,590);
      let target;
      b.setPointerCapture(e.pointerId);
      b.onpointermove = p => {
        if (!target && Math.hypot(p.clientX-e.clientX,p.clientY-e.clientY)<6) return;
        const x = p.clientX, y = p.clientY;
        const under = document.elementFromPoint(x,y), dock = under?.closest('.dock:not(.floatDock)');
        const r = app.getBoundingClientRect();
        const side = dock?.dataset.side || (y > r.bottom-50 ? 'bottom' : !narrow.matches && x<55 ? 'left'
          : !narrow.matches && x>r.right-55 ? 'right' : 'float');
        const pos = {left:clamp(x-e.clientX+rect.left,4,innerWidth-width-4),top:clamp(y-e.clientY+rect.top,4,innerHeight-height-4),width,height};
        const before = dock && under.closest('[data-tab]');
        target = {side,pos,before};
        let box = pos;
        if (dock) box = dock.getBoundingClientRect();
        else if (side === 'bottom') box = {left:0,top:r.bottom-r.height*.36,width:r.width,height:r.height*.36};
        else if (side !== 'float') box = {left:side==='left'?0:r.width-350,top:r.top,width:350,height:r.height};
        for (const k of ['left','top','width','height']) ghost.style[k] = box[k]+'px';
        ghost.textContent = (side === 'float' ? 'Float' : 'Dock '+side)+' '+b.firstChild.textContent;
        ghost.hidden = false;
      };
      b.onlostpointercapture = () => { ghost.hidden = true; b.onpointermove = null; };
      b.onpointerup = () => {
        ghost.hidden = true;
        b.onpointermove = null;
        if (target) move(b,target.side,target.pos,target.before);
      };
    };
  }
  return name => {
    const b = buttons.find(btn => id(btn) === name);
    if (!b) return;
    activate(b);
    panel(b).scrollTop = 0;
    if (name === 'session') size();
    changed();
  };
}
