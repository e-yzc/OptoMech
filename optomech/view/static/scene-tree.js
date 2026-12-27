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

export function sceneTree({$,h,choose,hover,mount,sourceColor,locks,groups}) {
  const root = $('tree'), collapsed = new Set(), expanded = new Set();
  const notes = new Map();
  const empty = h('div',{class:'meta',text:'No matching components.',role:'status'});
  function filter() {
    const query = $('search').value.toLowerCase().trim();
    const matches = node => node.textContent.toLowerCase().includes(query);
    let found = false;
    for (const group of root.querySelectorAll('.tree-group')) {
      const [heading,body] = group.children;
      const all = !query || matches(heading.firstChild);
      let shown = 0;
      for (const node of body.children) {
        const [row,children] = node.children;
        const parentMatch = all || matches(row) || row.dataset.type.includes(query);
        node.hidden = !parentMatch && !(children && matches(children));
        if (node.hidden) continue;
        shown++;
        if (children) {
          const control = row.firstChild;
          control.setAttribute('aria-expanded',String(expanded.has(control.dataset.name) || !parentMatch));
          children.hidden = control.getAttribute('aria-expanded') === 'false';
        }
      }
      group.hidden = !shown;
      if (shown) found = true;
      heading.lastChild.textContent = shown;
      body.hidden = !query && collapsed.has(heading.dataset.group);
      heading.setAttribute('aria-expanded',String(!body.hidden));
    }
    empty.hidden = found;
  }
  $('search').oninput = filter;
  function group(title, nodes) {
    if (!nodes.length) return;
    const rows = h('div',{class:'tree-rows'},nodes);
    const heading = h('button',{class:'tree-h','data-group':title,onclick:() => {
      rows.hidden = !rows.hidden;
      heading.setAttribute('aria-expanded',String(!rows.hidden));
      if (!$('search').value.trim()) {
        if (rows.hidden) collapsed.add(title); else collapsed.delete(title);
      }
    }},h('span',{text:title}),h('small',{text:nodes.length}));
    root.append(h('div',{class:'tree-group'},heading,rows));
  }
  function item(kind, name, type, caption, children=[], color) {
    const row = h('div',{class:'tree-row','data-type':type.replaceAll('_',' ')});
    const label = h('button',{class:'tree-i', 'data-name':name, 'data-group':kind === 'source' ? 'sources' : 'elements',
      onclick:event => choose({kind,name},event), onmouseenter:() => hover({name}), onmouseleave:() => hover(null)},
      symbol(type,color),h('span',{class:'tree-name',text:name}),h('small',{text:caption}));
    if (color) label.querySelector('.tree-name').style.color = color;
    const members = groups.members(name);
    if (members.length > 1) {
      const number = groups.list().indexOf(members)+1;
      label.append(h('span',{class:'groupBadge',text:'G'+number,
        title:'Group '+number+' '+members.join(', ')}));
    }
    if (type !== 'cage' && locks.isLocked(name)) {
      label.append(symbol('locked'));
      label.title = 'Locked. Press L to unlock the selection.';
      label.setAttribute('aria-label',name+' '+caption+' locked');
    }
    const count = notes.get(name);
    if (count) label.append(h('span',{class:'pill',text:count}));
    if (!children.length) {
      row.append(label);
      return h('div',{},row);
    }
    const branch = h('div',{class:'tree-branch'},children);
    const toggle = h('button',{class:'tree-toggle','aria-label':(type === 'cage' ? 'Members of ' : 'Mount stack for ')+name,
      'data-name':name,onclick:() => {
        branch.hidden = !branch.hidden;
        toggle.setAttribute('aria-expanded',String(!branch.hidden));
        if (branch.hidden) expanded.delete(name); else expanded.add(name);
      }});
    row.append(toggle,label);
    return h('div',{},row,branch);
  }
  return (data, annotations) => {
    root.replaceChildren();
    notes.clear();
    for (const note of annotations) {
      const name = note.anchor?.element;
      if (name && !note.resolved) notes.set(name,(notes.get(name)||0)+1);
    }
    group('Sources',data.sources.map(s => item('source',s.name,'source',s.wavelength_nm+' nm',[],sourceColor(s))));
    const optics = [], detectors = [], monitors = [];
    for (const el of data.elements) {
      const children = Object.entries(el.stack?.parts || {}).map(([role,part]) =>
        h('button',{class:'tree-part','data-component':el.name,onclick:() => choose({kind:'element',name:el.name,role})},
          h('span',{text:role.replaceAll('_',' ')}),h('small',{text:part?.part_number || el.stack[role]})));
      if (data.editor && el.stack) children.push(h('button',{class:'tree-edit',text:'Edit hardware',onclick:() => mount(el.name)}));
      const rows = el.type === 'detector' ? detectors : el.type === 'monitor' ? monitors : optics;
      rows.push(item('element',el.name,el.type,el.part || el.type.replaceAll('_',' '),children));
    }
    group('Optics',optics);
    group('Detectors',detectors);
    group('Monitors',monitors);
    group('Cages',Object.entries(data.report.mechanics?.cages || {}).map(([name,cage]) =>
      item('element',name,'cage','Vertical cage',cage.members.map(member =>
        h('button',{class:'tree-part','data-component':member,text:member,onclick:() => choose({kind:'element',name:member})})))));
    root.append(empty);
    filter();
  };
}
