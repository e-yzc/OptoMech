// Symbols in the scene panel match the side profiles of the optical components.
const symbols = {
  source:'M2 7h8v6H2z M10 10h8 M15 7l3 3-3 3',
  lens:'M10 2Q2 10 10 18Q18 10 10 2Z',
  mirror:'M3 17 17 3 M7 16l2 2 M11 12l2 2 M15 8l2 2',
  prism:'M2 16 10 3l8 13Z',
  beamsplitter:'M3 3h14v14H3Z M3 17 17 3',
  detector:'M4 4h12v12H4Z M8 8h4v4H8Z',
  monitor:'M5 3h10v14H5Z M2 10h16 M16 8l2 2-2 2',
  grating:'M3 5h14v10H3Z M7 5v10 M10 5v10 M13 5v10',
  cage:'M3 3h14v3H3Z M3 14h14v3H3Z M5 6v8 M15 6v8',
  locked:'M4 8h12v9H4Z M6 8V6a4 4 0 0 1 8 0v2 M10 12v2',
  unlock:'M4 8h12v9H4Z M6 8V6a4 4 0 0 1 8 0 M10 12v2',
  eye:'M1 10Q10 -3 19 10Q10 23 1 10Z M7 10a3 3 0 1 0 6 0a3 3 0 1 0 -6 0',
  hidden:'M2 2l16 16 M4 7l-3 3Q6 17 12 16 M8 4Q14 3 19 10l-3 3',
  inspect:'M2 5h4m4 0h8M2 15h8m4 0h4M6 5a2 2 0 1 0 4 0a2 2 0 1 0-4 0M10 15a2 2 0 1 0 4 0a2 2 0 1 0-4 0',
  locate:'M4 10a6 6 0 1 0 12 0a6 6 0 1 0-12 0M10 1v6m0 6v6M1 10h6m6 0h6',
  collapse:'M5 3l5 5 5-5M5 17l5-5 5 5',
  expand:'M5 8l5-5 5 5M5 12l5 5 5-5',
  generic:'M10 2 18 10 10 18 2 10Z'
};
function symbol(type, color) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns,'svg');
  const path = document.createElementNS(ns,'path');
  svg.setAttribute('viewBox','0 0 20 20');
  svg.setAttribute('aria-hidden','true');
  if (color) svg.style.color = color;
  path.setAttribute('d',symbols[type === 'ideal_lens' ? 'lens' : type] || symbols.generic);
  svg.append(path);
  return svg;
}

export function sceneTree({$,h,choose,inspect,hover,mount,sourceColor,locks,groups,isHidden,toggleVisibility}) {
  const root = $('tree'), search = $('search'), collapsed = new Set(), expanded = new Set();
  const sections = [], notes = new Map();
  let selected = new Set(), active, editor;
  const category = h('select',{id:'sceneCategory','aria-label':'Filter scene by category',onchange:filter});
  const reveal = h('button',{id:'sceneReveal','aria-label':'Reveal selection in scene',onclick:revealSelection},symbol('locate'));
  const fold = h('button',{id:'sceneFold',onclick:() => {
    const close = sections.some(s => !s.group.hidden && !s.body.hidden);
    for (const s of sections) if (!s.group.hidden) setOpen(s,!close);
    updateFold();
  }});
  $('sceneQuery').parentElement.append(category,reveal,fold);
  const empty = h('div',{class:'meta',role:'status'},'No matching components. ',
    h('button',{class:'sceneReset',text:'Clear filters',onclick:() => { reset(); search.focus(); }}));

  function updateFold() {
    const close = sections.some(s => !s.group.hidden && !s.body.hidden);
    fold.disabled = !empty.hidden;
    fold.title = close ? 'Collapse all sections' : 'Expand all sections';
    fold.setAttribute('aria-label',fold.title);
    fold.replaceChildren(symbol(close ? 'collapse' : 'expand'));
  }
  function setOpen(s,open) {
    s.body.hidden = !open;
    s.heading.setAttribute('aria-expanded',String(open));
    if (!search.value.trim() && !category.value) {
      if (open) collapsed.delete(s.title); else collapsed.add(s.title);
    }
  }
  function reset() {
    category.value = search.value = '';
    filter();
  }
  function revealSelection() {
    const target = sections.flatMap(s => s.items).find(i => i.name === active);
    if (!target) return;
    if (target.node.hidden) reset();
    setOpen(sections.find(s => s.items.includes(target)),true);
    updateFold();
    target.label.focus({preventScroll:true});
    target.label.scrollIntoView({block:'nearest'});
  }
  function matchesCategory(item) {
    switch (category.value) {
      case 'Selected': return selected.has(item.name);
      case 'Locked': return locks.isLocked(item.name);
      case 'Hidden': return isHidden(item.name);
      case 'Grouped': return item.grouped;
      default: return !category.value || category.value === item.category;
    }
  }
  function filter() {
    const query = search.value.toLowerCase().trim();
    const tokens = query ? query.split(/\s+/) : [];
    let found = false;
    for (const s of sections) {
      let shown = 0;
      for (const i of s.items) {
        const parentMatch = tokens.every(t => i.text.includes(t));
        i.node.hidden = !matchesCategory(i) || !parentMatch && !tokens.every(t => i.fullText.includes(t));
        if (i.node.hidden) continue;
        shown++;
        if (i.branch) {
          i.branch.hidden = parentMatch && !expanded.has(i.name);
          i.toggle.setAttribute('aria-expanded',String(!i.branch.hidden));
        }
      }
      s.group.hidden = !shown;
      if (shown) found = true;
      s.count.textContent = shown;
      setOpen(s,!!(query || category.value) || !collapsed.has(s.title));
    }
    empty.hidden = found;
    updateFold();
  }
  search.oninput = filter;
  search.onkeydown = event => {
    if (event.isComposing) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      reset();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const first = sections.find(s => !s.group.hidden && !s.body.hidden)?.items.find(i => !i.node.hidden);
      first?.label.click();
    }
  };
  function group(title,items) {
    if (!items.length) return;
    const count = h('small');
    const body = h('div',{class:'tree-rows'},items.map(i => i.node));
    const heading = h('button',{class:'tree-h','data-group':title,onclick:() => {
      setOpen(section,body.hidden);
      updateFold();
    }},h('span',{text:title}),count);
    const group = h('div',{class:'tree-group'},heading,body);
    const section = {title,group,heading,count,body,items};
    sections.push(section);
    root.append(group);
    for (const i of items) {
      i.text = [title,i.category,i.type.replaceAll('_',' '),i.name,i.caption].join(' ').toLowerCase();
      i.fullText = i.text+' '+i.parts.toLowerCase();
    }
  }
  function item(kind, data, category, type, caption, children=[], color) {
    const {name} = data, hit = {kind,name};
    const row = h('div',{class:'tree-row','data-type':type.replaceAll('_',' ')});
    const label = h('button',{class:'tree-i','data-name':name,'data-group':kind === 'source' ? 'sources' : 'elements',
      title:name+' · '+caption,'aria-label':name+' '+caption,
      onclick:event => choose(hit,event),ondblclick:() => inspect(hit),
      onmouseenter:() => hover({name}),onmouseleave:() => hover(null)},
      symbol(type,color),h('span',{class:'tree-name',text:name,style:color ? 'color:'+color : null}),
      h('small',{text:caption}));
    const count = notes.get(name);
    if (count) label.append(h('span',{class:'pill',text:count,title:'Open notes'}));
    const action = (icon,title,onclick) => h('button',{class:'tree-action','aria-label':title+' '+name,onclick},symbol(icon));
    const info = {name,category,type,caption,label,row,parts:children.map(c => c.textContent).join(' '),
      grouped:groups.members(name).length > 1};
    if (children.length) {
      const branch = h('div',{class:'tree-branch'},children);
      const toggle = h('button',{class:'tree-toggle','aria-label':(type === 'cage' ? 'Members of ' : 'Mount stack for ')+name,
        'data-name':name,onclick:() => {
          branch.hidden = !branch.hidden;
          toggle.setAttribute('aria-expanded',String(!branch.hidden));
          if (branch.hidden) expanded.delete(name); else expanded.add(name);
        }});
      row.append(toggle);
      Object.assign(info,{branch,toggle});
    }
    row.append(label);
    if (type !== 'cage') {
      info.eye = action('eye','Hide',() => toggleVisibility(name));
      row.append(info.eye);
      if (editor && data.entry) {
        const locked = locks.isLocked(name);
        const lock = action(locked ? 'locked' : 'unlock',locked ? 'Unlock' : 'Lock',() => locks.toggleNames([name]));
        lock.classList.toggle('persistent',locked);
        row.append(lock);
      }
    }
    row.append(action('inspect','Inspect',() => inspect(hit)));
    info.node = h('div',{},row,info.branch);
    return info;
  }

  function visibility() {
    for (const section of sections) for (const {name,eye,row} of section.items) {
      if (!eye) continue;
      const hidden = isHidden(name);
      if (eye.hiddenState === hidden) continue;
      eye.hiddenState = hidden;
      eye.title = (hidden ? 'Show ' : 'Hide ')+name;
      eye.setAttribute('aria-label',eye.title);
      eye.replaceChildren(symbol(hidden ? 'hidden' : 'eye'));
      eye.classList.toggle('persistent',hidden);
      row.classList.toggle('sceneHidden',hidden);
    }
    if (category.value === 'Hidden') filter();
  }
  function build(data, annotations) {
    root.replaceChildren();
    sections.length = 0;
    editor = !!data.editor;
    notes.clear();
    for (const note of annotations) {
      const name = note.anchor?.element;
      if (name && !note.resolved) notes.set(name,(notes.get(name)||0)+1);
    }
    const items = data.sources.map(s => item('source',s,'Sources','source',s.wavelength_nm+' nm',[],sourceColor(s)));
    for (const el of data.elements) {
      const children = Object.entries(el.stack?.parts || {}).map(([role,part]) =>
        h('button',{class:'tree-part','data-component':el.name,onclick:() => choose({kind:'element',name:el.name,role})},
          h('span',{text:role.replaceAll('_',' ')}),h('small',{text:part?.part_number || el.stack[role]})));
      if (editor && el.stack) children.push(h('button',{class:'tree-edit',text:'Edit mount',onclick:() => mount(el.name)}));
      const category = el.type === 'detector' ? 'Detectors' : el.type === 'monitor' ? 'Monitors' : 'Optics';
      items.push(item('element',el,category,el.type,el.part || el.type.replaceAll('_',' '),children));
    }
    for (const [name,cage] of Object.entries(data.report.mechanics?.cages || {})) {
      items.push(item('element',{name},'Cages','cage','Vertical cage',cage.members.map(member =>
        h('button',{class:'tree-part','data-component':member,text:member,onclick:() => choose({kind:'element',name:member})}))));
    }
    const byName = new Map(items.map(i => [i.name,i]));
    groups.list().forEach((members,index) => group('Group '+(index+1),members.map(n => byName.get(n)).filter(Boolean)));
    const categories = ['Sources','Optics','Detectors','Monitors','Cages'].filter(c => items.some(i => i.category === c));
    for (const c of categories) group(c,items.filter(i => !i.grouped && i.category === c));
    const previous = category.value;
    const types = ['Selected',...categories,'Hidden',...(editor ? ['Locked','Grouped'] : [])];
    category.replaceChildren(h('option',{value:'',text:'All'}),...types.map(text => h('option',{text,value:text})));
    category.value = types.includes(previous) ? previous : '';
    reveal.disabled = !byName.has(active);
    root.append(empty);
    visibility();
    if (category.value !== 'Hidden') filter();
  }
  build.selection = (names,name) => {
    selected = new Set(names);
    active = name || names[0];
    reveal.disabled = !active;
    if (category.value === 'Selected') filter();
  };
  build.visibility = visibility;
  return build;
}
