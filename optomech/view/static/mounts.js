import { raiseWindow } from './floating.js';

const roles = [
  {key:'optic_mount',kind:'mount',label:'Optic mount',optional:true},
  {key:'adapter',kind:'adapter',label:'Thread adapter',optional:true},
  {key:'post',kind:'post',label:'Post'},
  {key:'post_holder',kind:'post_holder',label:'Post holder'},
  {key:'base',kind:'base',label:'Base',optional:true}
];
const omitted = '__omit__';
const boardSettings = Symbol('board settings');
const format = n => Number(n.toFixed(2)).toString();
const signed = n => (n > 0 ? '+' : '') + format(n);

// Keep the panel independent of the viewport so it can stay open during movement.
export function mounting({h,setIssues,getJSON,stepQ,data,entries,preview,apply,parts}) {
  const button = (label, onclick, extra = {}) =>
    h('button',{type:'button',class:'btn',text:label,onclick,...extra});
  const option = (value,text) => h('option',{value,text});
  const name = h('h2',{text:'Mounting',id:'mountPanelTitle'});
  const scope = h('p',{class:'mount-scope'});
  const closeButton = button('×',close,{'aria-label':'Close mounting',title:'Close'});
  const bar = h('div',{class:'mount-bar',title:'Drag to move this panel'},
    h('span',{class:'mount-grip','aria-hidden':'true',text:'⠿'}),h('div',{},name,scope),closeButton);
  const boards = h('div',{class:'mount-board'});
  const info = h('p',{class:'mount-status',role:'status'});
  const list = h('div',{class:'mount-results'});
  const saveButton = button('Apply',applyPlan,{class:'btn primary'});
  const changes = h('small',{class:'mount-changes'});
  const foot = h('div',{class:'mount-footer'},changes,saveButton);
  const panel = h('section',{id:'mountPanel',role:'dialog','aria-labelledby':name.id,hidden:''},
    bar,h('div',{class:'mount-content'},boards,info,list),foot);
  document.body.append(panel);

  let names, records = [], catalog, locks, choices, alternatives, expanded, vendor, board;
  const removals = new Set();
  let plan, pending, accepted, inflight, saving, timer, key, session = 0, moved = false;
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
  panel.addEventListener('keydown',event => {
    if (event.key !== 'Escape' || saving) return;
    event.preventDefault();
    event.stopPropagation();
    close();
  });
  function fit() {
    if (panel.hidden) return;
    if (moved) { place(panel.offsetLeft,panel.offsetTop); return; }
    const top = Math.max(6,document.getElementById('stage').getBoundingClientRect().top+8);
    panel.style.setProperty('--mount-room',Math.max(130,innerHeight-top-8)+'px');
    place(innerWidth-panel.offsetWidth-8,top);
  }
  new ResizeObserver(fit).observe(panel);
  window.addEventListener('resize',fit);

  function elm(name) { return data().elements.find(el => el.name === name); }
  function feedback(message,bad = false) {
    setIssues('Mount editor',bad ? [{text:message,error:true}] :
      message ? [] : (plan?.items || []).filter(item=>item.error).map(item=>({text:item.error,error:true})));
    info.textContent = message;
    info.hidden = !message;
    info.classList.toggle('error',bad);
  }
  function syncButtons() {
    const valid = !saving && accepted?.key === key && !!plan?.items.some(item => item.mount || item.remove);
    saveButton.disabled = !valid;
    closeButton.disabled = !!saving;
    for (const control of panel.querySelectorAll('[data-mount-edit]')) control.disabled = !!saving;
  }
  function arm(delay) {
    clearTimeout(timer);
    if (!inflight && pending) timer = setTimeout(load,delay);
  }
  function refresh(delay = 130) {
    if (panel.hidden || saving) return;
    let request, nextKey;
    try {
      const edits = entries();
      const overrides = new Map(locks);
      for (const [name,mount] of choices) {
        overrides.set(name,Object.fromEntries(roles.map(({key}) => [key,mount[key] ?? null])));
      }
      request = {names,entries:edits,locks:Object.fromEntries(overrides)};
      if (removals.size) request.removals = [...removals];
      if (!data().table && vendor) request.vendor = vendor;
      if (!data().table && board) {
        if (!board.corner.every(Number.isFinite)) throw new Error('Enter both breadboard corner coordinates.');
        request.table = board;
      }
      nextKey = JSON.stringify([stepQ(),request]);
    } catch (error) {
      key = null;
      pending = undefined;
      clearTimeout(timer);
      const wasVisible = !!accepted;
      accepted = undefined;
      feedback(error.message,true);
      syncButtons();
      if (wasVisible) preview(null);
      return;
    }
    if (key === nextKey) return;
    key = nextKey;
    pending = {request,key,query:stepQ().slice(1),version:data().version,session};
    const count = request.entries.length;
    changes.textContent = count ? `Apply also saves ${count} pending component edit${count === 1 ? '' : 's'}.` : '';
    feedback('Checking hardware…');
    syncButtons();
    arm(delay);
  }
  async function load() {
    if (inflight || !pending || panel.hidden) return;
    const job = pending;
    pending = undefined;
    inflight = job;
    try {
      const next = await getJSON('./api/mounts?'+job.query,{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(job.request)
      });
      if (session !== job.session || key !== job.key) return;
      if (next.error) throw new Error(next.error);
      if (job.request.removals?.some(name => !next.items.some(item => item.name === name && item.remove))) {
        throw new Error('The viewer did not preview the removals. Restart the server and try again.');
      }
      plan = next;
      accepted = job;
      feedback('');
      render();
      preview(next);
    } catch (error) {
      if (session !== job.session || key !== job.key) return;
      plan = undefined;
      accepted = undefined;
      feedback(error.message,true);
      syncButtons();
      preview(null);
    } finally {
      inflight = undefined;
      arm(0);
    }
  }
  function close() {
    if (panel.hidden) return;
    session++;
    panel.hidden = true;
    setIssues('Mount editor',[]);
    plan = pending = accepted = undefined;
    key = null;
    saving = false;
    clearTimeout(timer);
    preview(null);
  }
  async function open(next) {
    const current = data();
    if (!current?.editor) return;
    const opening = ++session;
    names = next === null ? null : [...new Set(next)];
    locks = new Map();
    choices = new Map();
    removals.clear();
    alternatives = new Map();
    expanded = new Set();
    vendor = board = plan = pending = accepted = undefined;
    key = null;
    saving = false;
    clearTimeout(timer);
    for (const target of names || []) {
      const entry = elm(target)?.entry;
      if (entry?.mount_locks?.length) {
        locks.set(target,Object.fromEntries(entry.mount_locks.map(role => [role,entry.mount?.[role] ?? null])));
      }
    }
    scope.textContent = names === null ? 'Unmounted components' :
      names.length === 1 ? names[0] : `${names.length} selected components`;
    panel.hidden = false;
    fit();
    raiseWindow(panel);
    closeButton.focus({preventScroll:true});
    render();
    preview(null);
    refresh(0);
    try {
      records = await (catalog ??= Promise.resolve().then(parts));
      if (session === opening) render();
    } catch (error) {
      catalog = undefined;
      if (session === opening) feedback('Could not load the hardware catalog. '+error.message,true);
    }
  }
  function chooseStack(target,mount) {
    if (mount) choices.set(target,mount);
    else choices.delete(target);
    refresh(0);
  }
  function updateLock(target,role,value) {
    const next = {...locks.get(target)};
    if (!value) delete next[role];
    else next[role] = value === omitted ? null : value;
    locks.set(target,next);
    choices.delete(target);
    alternatives.delete(target);
    refresh(0);
  }
  function dropdown(label, items, value, onchange, id) {
    const select = h('select',{'data-mount-edit':'','data-focus':id},...items);
    select.value = value;
    select.onchange = () => onchange(select.value);
    return h('label',{},label,select);
  }
  function disclosure(id,label,body) {
    const settings = h('details',{},h('summary',{text:label}));
    const renderBody = () => {
      if (settings.open && settings.childElementCount === 1) settings.append(body());
      else if (!settings.open) settings.children[1]?.remove();
    };
    settings.open = expanded.has(id);
    renderBody();
    settings.ontoggle = () => {
      if (!settings.isConnected) return;
      if (settings.open) expanded.add(id);
      else expanded.delete(id);
      renderBody();
    };
    return settings;
  }
  function boardControls() {
    const current = data().table;
    const proposed = board || plan?.table;
    const part = current?.part || proposed?.part;
    const setting = current ? 'Breadboard' : 'Breadboard to add';
    const heading = h('div',{class:'mount-board-summary'},h('span',{text:setting}),h('strong',{text:part || 'Automatic'}));
    if (current || !records.length) return heading;
    const vendors = [...new Set(records.map(record => record.vendor).filter(Boolean))].sort();
    const activeVendor = vendor || records.find(record => record.part_number === part)?.vendor;
    const available = records.filter(record => record.kind === 'breadboard' && (!activeVendor || record.vendor === activeVendor));
    const controls = h('div',{class:'mount-form'},
      dropdown('Hardware vendor',[option('','Automatic'),...vendors.map(v => option(v,v))],vendor || '',v => {
        vendor = v || undefined;
        board = undefined;
        choices.clear();
        alternatives.clear();
        render();
        refresh(0);
      },'vendor'),
      dropdown('Breadboard',[option('','Automatic'),...available.map(r => option(r.part_number,r.part_number))],board?.part || '',v => {
        board = v ? {part:v,corner:proposed?.corner || [0,0]} : undefined;
        choices.clear();
        alternatives.clear();
        render();
        refresh(0);
      },'board'));
    if (board) {
      const corner = h('div',{class:'mount-coordinates'});
      for (const [index,axis] of ['X','Y'].entries()) {
        const input = h('input',{type:'number',step:'any',value:board.corner[index],
          'data-mount-edit':'','data-focus':'corner'+axis});
        input.onchange = () => {
          const values = board.corner.slice();
          values[index] = input.valueAsNumber;
          board = {...board,corner:values};
          refresh(0);
        };
        corner.append(h('label',{},'Corner '+axis+' (mm)',input));
      }
      controls.append(corner);
    }
    return [heading,disclosure(boardSettings,'Breadboard and vendor settings',() => controls)];
  }
  function lockControls(item) {
    const current = locks.get(item.name) || {};
    const element = elm(item.name);
    const part = Object.values(item.mount || {})[0];
    const vendorHint = records.find(record => record.part_number === part)?.vendor || element?.record?.vendor || vendor ||
      records.find(record => record.part_number === data().table?.part)?.vendor;
    const targets = h('div',{class:'mount-form'});
    for (const {key,kind,label,optional} of roles) {
      let available = records.filter(p => p.kind === kind && (!vendorHint || p.vendor === vendorHint));
      const locked = Object.hasOwn(current,key), value = locked ? current[key] ?? omitted : '';
      // Keep the saved part visible if a later catalog reload no longer returns it.
      if (locked && current[key] && !available.some(p => p.part_number === value)) {
        available = [...available,{part_number:value,description:'Saved lock'}];
      }
      const auto = 'Automatic' + (item.mount?.[key] ? ' '+item.mount[key] : '');
      const options = [option('',auto)];
      if (optional) options.push(option(omitted,'Omit and lock'));
      options.push(...available.map(p => option(p.part_number,p.part_number+' '+p.description)));
      targets.append(dropdown(label,options,value,v => updateLock(item.name,key,v),item.name+key));
    }
    const actions = h('div',{class:'row'});
    if (item.mount && Object.keys(current).length < roles.length) {
      actions.append(button('Lock this stack',() => {
        locks.set(item.name,Object.fromEntries(roles.map(({key}) => [key,item.mount[key] ?? null])));
        choices.delete(item.name);
        alternatives.delete(item.name);
        refresh(0);
      },{'data-mount-edit':''}));
    }
    if (Object.keys(current).length) actions.append(button('Clear part locks',() => {
      locks.set(item.name,{});
      choices.delete(item.name);
      alternatives.delete(item.name);
      refresh(0);
    },{'data-mount-edit':''}));
    if (actions.childElementCount) targets.append(actions);
    return targets;
  }
  function stack(item) {
    if (!item.mount) return [];
    const parts = h('dl',{class:'mount-stack'});
    for (const {key,label} of roles) {
      const part = item.mount[key], locked = Object.hasOwn(locks.get(item.name) || {},key);
      if (part || locked) parts.append(h('dt',{text:label}),
        h('dd',{},part || 'Omitted',locked ? h('small',{text:' Locked'}) : null));
    }
    const edit = accepted?.request.entries.find(edit => edit.group === 'elements' && edit.name === item.name);
    const z = item.beam_height_mm ?? edit?.changes.position?.[2] ?? elm(item.name)?.position[2];
    const band = item.height_range_mm, readout = h('div',{class:'mount-range'});
    if (band?.length === 2 && band.every(Number.isFinite)) {
      readout.append(h('span',{text:`Reach ${band.map(format).join('–')} mm`}));
      if (Number.isFinite(z) && z >= band[0] && z <= band[1]) {
        readout.append(h('span',{text:`Travel ${signed(band[0]-z)} / ${signed(band[1]-z)} mm`}));
      }
    }
    return [parts,readout];
  }
  function alternativesControl(item) {
    const selected = choices.get(item.name);
    if (!selected) alternatives.set(item.name,item.alternatives || []);
    const options = alternatives.get(item.name) || [];
    if (!selected && !options.length) return null;
    return dropdown('Stack',[
      option('','Recommended'),
      ...options.map((candidate,index) => option(String(index),Object.values(candidate.mount).join(' ')))
    ],selected ? String(options.findIndex(c => c.mount === selected)) : '',
    value => chooseStack(item.name,value === '' ? null : options[+value]?.mount),item.name+'alternative');
  }
  function warnings(messages) {
    return messages?.length ? h('ul',{class:'mount-warnings'},
      ...messages.map(message => h('li',{text:message}))) : null;
  }
  function card(item) {
    const element = elm(item.name);
    const title = h('h3',{},item.name,element?.part ? h('small',{text:' '+element.part}) : null);
    const header = h('div',{class:'mount-card-title'},title);
    if (element?.entry?.mount) {
      const removing = removals.has(item.name);
      header.append(button(removing ? 'Keep' : 'Remove',() => {
        if (removing) removals.delete(item.name);
        else removals.add(item.name);
        refresh(0);
        render();
      },{class:removing ? 'btn' : 'btn danger',
        'aria-label':(removing ? 'Keep mount on ' : 'Remove mount from ')+item.name,
        'data-mount-edit':'','data-focus':item.name+'removal'}));
      if (removing) return h('article',{class:'mount-card'},header,
        h('p',{text:'Mount will be removed when you apply changes.'}));
    }
    return h('article',{class:'mount-card'},header,
      item.error ? h('p',{class:'mount-error',text:item.error}) : null,
      ...stack(item),warnings(item.warnings),alternativesControl(item),
      disclosure(item.name,'Customize and lock parts',() => lockControls(item)));
  }
  function render() {
    const focus = panel.contains(document.activeElement) && document.activeElement.dataset.focus;
    boards.replaceChildren(...[boardControls()].flat());
    const rows = plan?.items || (names || []).map(name => ({name}));
    list.replaceChildren(warnings(plan?.warnings) || '');
    if (rows.length) list.append(...rows.map(card));
    else if (plan) list.append(h('p',{class:'mount-empty',text:'There are no eligible unmounted components.'}));
    else if (pending || inflight) list.append(h('p',{class:'mount-empty',text:'Looking for compatible stacks…'}));
    if (focus) [...panel.querySelectorAll('[data-focus]')].find(el => el.dataset.focus === focus)?.focus({preventScroll:true});
    const count = plan?.items.filter(item => item.mount && !removals.has(item.name)).length || 0;
    const mounts = count === 1 ? '1 mount' : count+' mounts';
    const removed = removals.size === 1 ? '1 removal' : removals.size+' removals';
    saveButton.textContent = 'Apply '+(removals.size ? (count ? mounts+' and ' : '')+removed :
      count > 1 ? mounts : 'mount');
    foot.hidden = !!plan && !rows.length;
    syncButtons();
  }
  async function commit(request,version) {
    if (saving) return;
    const started = session;
    saving = true;
    syncButtons();
    feedback('Applying mounting changes…');
    try {
      const saved = await apply(request,version);
      if (started !== session) return;
      if (saved !== true) throw new Error('Could not apply mounting changes. See the workbench status.');
      close();
    } catch (error) {
      if (started === session) feedback(error.message,true);
    } finally {
      if (started === session) {
        saving = false;
        syncButtons();
        refresh();
      }
    }
  }
  function applyPlan() {
    if (!accepted || accepted.key !== key) return;
    const items = plan.items.filter(item => item.mount || item.remove).map(item =>
      ({name:item.name,mount:item.mount,locks:item.remove ? [] : Object.keys(locks.get(item.name) || {})}));
    if (!items.length) return;
    const request = {op:'mounts',items,entries:accepted.request.entries};
    if (!data().table && plan.table) request.table = plan.table;
    commit(request,accepted.version);
  }
  return {open,close,refresh,isOpen:() => !panel.hidden};
}
