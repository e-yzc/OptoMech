// Rebuild the active stack and board sections without losing disclosure state.
export function mountForm(h,expanded) {
  function dropdown(label, items, value, onchange, id) {
    const select = h('select',{'data-mount-edit':'','data-focus':id},...items);
    select.value = value;
    select.onchange = () => onchange(select.value);
    return h('label',{},label,select);
  }
  function disclosure(id,label,body) {
    const settings = h('details',{},h('summary',{},label));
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
  return {dropdown,disclosure};
}
