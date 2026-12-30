import { raiseWindow, windowLeft } from './floating.js';

// Each row starts with the tab to show on a fresh bench. One strip on
// narrow screens keeps the same reading order and leaves the canvas wide.
const defaults = {
  right:['scene','layers','inspect'],
  right2:['monitors','analysis'],
  bottom:['optimizer','notes','errors','session']
};

function dockLayout(tabs,saved,slots,narrow) {
  const left = new Set(tabs), layout = [];
  for (const row of saved) {
    if (row.tab !== 'session' && (slots.includes(row.side) || row.side === 'float') && left.delete(row.tab)) {
      layout.push(row);
    }
  }
  for (const [side,group] of Object.entries(defaults)) {
    for (const tab of group) if (left.delete(tab)) layout.push({tab,side:narrow ? 'bottom' : side});
  }
  for (const tab of left) layout.push({tab,side:'bottom'});
  return layout;
}

// Each tab owns one DOM subtree, even when moved between dock groups and windows.
export function docks({$, h, changed}) {
  const app = $('app'), storage = 'optomech.panels.1:' + location.pathname;
  const buttons = [...$('tabs').querySelectorAll('[data-tab]')];
  const id = b => b.dataset.tab, panel = b => $('tab-' + id(b));
  const rails = ['left','right','bottom'];
  // Keep the original two slot IDs as the outer positions in saved layouts.
  const slots = {left:'upper left',left3:'middle left',left2:'lower left',
    right:'upper right',right3:'middle right',right2:'lower right',
    bottom:'bottom left',bottom3:'bottom center',bottom2:'bottom right'};
  const names = Object.keys(slots);
  const edge = side => side.replace(/[23]$/,'');
  const narrow = matchMedia('(max-width: 800px)');
  const hosts = {}, widths = {};
  let lastTab;
  const clamp = (v,min,max) => Math.max(min,Math.min(max,v));
  const menu = h('div',{class:'dockMenu',popover:'auto',role:'group','aria-labelledby':'dockMenuTitle'});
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
  function visit(b) {
    if (b.style.display === 'none') return;
    lastTab = b;
    activate(b);
    changed();
  }
  const region = side => [hosts[side],hosts[side+'3'],hosts[side+'2']];
  function size() {
    for (const side of rails) {
      const bottom = side === 'bottom', panels = region(side), rail = panels[0].parentElement;
      let visible = false;
      for (const host of panels) {
        host.hidden = ![...host.querySelectorAll('[data-tab]')].some(b => b.style.display !== 'none');
        if (host !== panels[0]) host.previousElementSibling.hidden = host.hidden || !visible;
        if (!host.hidden) visible = true;
        const ratio = widths[side+'Ratio'];
        const prior = ratio == null || host === panels[1] ? 1 : 2*(host === panels[0] ? ratio : 1-ratio);
        host.style.flex = String(widths[host.dataset.side+'Weight'] || prior);
      }
      rail.hidden = !visible;
      const extent = bottom ? clamp(widths.bottom || app.clientHeight*.29,56,app.clientHeight*.54)
        : clamp(widths[side] || Math.max(288,app.clientWidth*.22),Math.min(145,app.clientWidth*.2),app.clientWidth*.45);
      app.style.setProperty('--'+side,(visible ? extent : 0)+'px');
    }
    for (const win of app.querySelectorAll('.floatDock')) fit(win,win.offsetLeft,win.offsetTop);
  }
  function make(side, host = h('aside'), bar = h('div')) {
    host.className = 'dock '+(side === 'float' ? 'floatDock' : '');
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
        const {width,height} = host.parentElement.getBoundingClientRect(), rail = edge(side);
        handle.onpointermove = p => {
          widths[rail] = rail === 'bottom' ? height + e.clientY-p.clientY
            : width + (rail === 'left' ? 1 : -1)*(p.clientX-e.clientX);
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
    const current = b.closest('.dock').dataset.side;
    const action = (text,fn,attrs={}) => h('button',{type:'button',text,...attrs,onclick:() => {
      menu.hidePopover();
      fn();
      b.focus({preventScroll:true});
    }});
    const caption = h('span',{class:'dockCaption','aria-hidden':'true',text:'Dock panel'});
    const picker = h('div',{class:'dockPicker',role:'group','aria-label':'Dock position'},caption);
    for (const side of names) {
      const label = 'Dock '+slots[side];
      const button = action('',() => { if (side !== current) move(b,side); },{
        style:'grid-area:'+side,'aria-label':label,'aria-current':String(side === current)
      });
      button.onpointerenter = button.onfocus = () => { caption.textContent = label; };
      button.onpointerleave = button.onblur = () => { caption.textContent = 'Dock panel'; };
      picker.append(button);
    }
    menu.replaceChildren(h('strong',{id:'dockMenuTitle',text:b.firstChild.textContent}),picker,
      h('div',{class:'dockActions'},
        action('Float panel',() => move(b,'float',{left:windowLeft(355)}),{disabled:current === 'float' || null}),
        action('Reset layout',() => {
          // Saving a flattened mobile layout would pin all tabs to the
          // bottom when the window becomes wide again.
          try { localStorage.removeItem(storage); } catch {}
          lastTab = null;
          layout();
          changed();
        })));
    const r = anchor.getBoundingClientRect();
    menu.showPopover();
    menu.style.left = clamp(r.right-menu.offsetWidth,4,innerWidth-menu.offsetWidth-4)+'px';
    menu.style.top = clamp(r.bottom,4,innerHeight-menu.offsetHeight-4)+'px';
    (picker.querySelector('[aria-current=true]') || picker.querySelector('button')).focus({preventScroll:true});
  }
  function layout(state={}) {
    Object.keys(widths).forEach(k => delete widths[k]);
    Object.assign(widths,{bottomRatio:.59,rightRatio:.465},state.widths);
    for (const row of dockLayout(buttons.map(id),state.layout || [],names,narrow.matches)) {
      place(buttons.find(b => id(b) === row.tab),row.side,row);
    }
    for (const host of Object.values(hosts)) {
      const first = [...host.querySelectorAll('[data-tab]')].find(b => b.style.display !== 'none');
      if (first) activate(first);
    }
    activate(buttons.find(b => id(b) === 'scene'));
    size();
  }
  for (const side of names) hosts[side] = side === 'right' ? make(side,$('rightDock'),$('tabs')) : make(side);
  for (const side of rails) {
    const rail = h('div',{class:'dockRail '+side+'Dock'});
    for (const host of region(side)) {
      if (!rail.childElementCount) { rail.append(host); continue; }
      const divider = h('div',{class:'dockDivide',title:'Resize adjacent panels'});
      rail.append(divider,host);
      divider.onpointerdown = e => {
        const visible = region(side).filter(panel => !panel.hidden);
        const before = visible[visible.indexOf(host)-1];
        if (!before) return;
        const horizontal = side === 'bottom';
        const length = panel => horizontal ? panel.offsetWidth : panel.offsetHeight;
        const a = length(before), total = a + length(host);
        const min = Math.min(horizontal ? 120 : 75,total/3);
        for (const panel of region(side)) widths[panel.dataset.side+'Weight'] = panel.hidden ?
          total/2 : length(panel);
        divider.setPointerCapture(e.pointerId);
        divider.onpointermove = p => {
          const next = clamp(a+(horizontal ? p.clientX-e.clientX : p.clientY-e.clientY),min,total-min);
          widths[before.dataset.side+'Weight'] = next;
          widths[host.dataset.side+'Weight'] = total-next;
          size();
        };
      };
      divider.onlostpointercapture = () => { divider.onpointermove = null; save(); };
    }
    app.append(rail);
  }
  function restore() {
    try { layout(JSON.parse(localStorage.getItem(storage)) || {}); } catch { layout(); }
  }
  restore();
  narrow.addEventListener('change',() => {
    restore();
    if (lastTab && lastTab.style.display !== 'none') activate(lastTab);
    changed();
  });
  // Optimizer and Session become available only after the scene loads.
  // Never leave a dock displaying an inaccessible editor.
  const visibility = new MutationObserver(() => {
    for (const host of app.querySelectorAll('.dock')) {
      const active = host.querySelector('[data-tab].on');
      if (active && active.style.display !== 'none') continue;
      const first = [...host.querySelectorAll('[data-tab]')].find(b => b.style.display !== 'none');
      if (first) activate(first);
      else if (active) {
        active.classList.remove('on');
        active.setAttribute('aria-pressed','false');
        panel(active).classList.remove('on');
      }
    }
    size();
  });
  window.addEventListener('resize',size);
  for (const b of buttons) {
    visibility.observe(b,{attributes:true,attributeFilter:['style']});
    b.setAttribute('aria-controls',panel(b).id);
    b.title = 'Drag to float or dock Right-click for layout options';
    b.oncontextmenu = e => { e.preventDefault(); showMenu(b,b); };
    b.onclick = () => visit(b);
    b.onkeydown = e => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey ||
          !['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
      e.preventDefault();
      const tabs = [...b.parentElement.querySelectorAll('[data-tab]')].filter(t => t.style.display !== 'none');
      const index = tabs.indexOf(b), count = tabs.length;
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? count-1 :
        (index + (e.key === 'ArrowRight' ? 1 : -1) + count) % count;
      tabs[next].focus({preventScroll:true});
      visit(tabs[next]);
    };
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
        const under = document.elementFromPoint(x,y), r = app.getBoundingClientRect();
        const hit = under?.closest('.dock:not(.floatDock)');
        const sideEdge = x < r.left+32 ? 'left' : x > r.right-32 ? 'right' : null;
        const dock = hit && !(sideEdge && edge(hit.dataset.side) === 'bottom') ? hit : null;
        const area = dock ? edge(dock.dataset.side) : sideEdge || (y > r.bottom-50 ? 'bottom'
          : x < r.left+55 ? 'left' : x > r.right-55 ? 'right' : 'float');
        const rail = dock?.parentElement.getBoundingClientRect() || r;
        const horizontal = area === 'bottom';
        const fraction = horizontal ? (x-rail.left)/rail.width : (y-rail.top)/rail.height;
        const slot = area === 'float' ? area : area+(fraction < 1/3 ? '' : fraction < 2/3 ? '3' : '2');
        const join = dock && (under.closest('.dockTabs') || !hosts[slot].hidden && hosts[slot] !== dock);
        const side = join ? dock.dataset.side : slot;
        const pos = {left:clamp(x-e.clientX+rect.left,4,innerWidth-width-4),top:clamp(y-e.clientY+rect.top,4,innerHeight-height-4),width,height};
        const before = join ? under.closest('[data-tab]') : null;
        target = {side,pos,before};
        let box = pos;
        if (join) box = dock.getBoundingClientRect();
        else if (area !== 'float') {
          const visible = region(area).filter(panel => !panel.hidden || panel === hosts[side]);
          const part = visible.indexOf(hosts[side]);

          const w = horizontal ? rail.width : dock ? rail.width : Math.min(370,r.width*.32);
          const h = horizontal && !dock ? r.height*.36 : rail.height;
          box = {left:area === 'right' ? rail.right-w : rail.left,top:horizontal ? rail.bottom-h : rail.top,width:w,height:h};
          if (horizontal) { box.width /= visible.length; box.left += part*box.width; }
          else { box.height /= visible.length; box.top += part*box.height; }
        }
        for (const k of ['left','top','width','height']) ghost.style[k] = box[k]+'px';
        ghost.textContent = (side === 'float' ? 'Float' : 'Dock '+slots[side])+' '+b.firstChild.textContent;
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
    if (!b || b.style.display === 'none') return;
    panel(b).scrollTop = 0;
    if (name === 'session') size();
    visit(b);
  };
}
