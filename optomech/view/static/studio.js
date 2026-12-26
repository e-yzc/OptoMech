// Editor colors are a local preference. Optical colors and diagnostic severity
// are independent of this palette.
const storageKey = 'optomech.colors.1';
const fields = {canvas:'Canvas', tint:'Panel tint', highlight:'UI highlight', source:'Source labels'};
const presets = {
  Default:{canvas:'#0d1014',tint:'#46576e',highlight:'#4fb3ff',source:'#ff5a3c'},
  Slate:{canvas:'#111316',tint:'#61666d',highlight:'#f4bd74',source:'#94dafb'},
  Moss:{canvas:'#0b1312',tint:'#365f55',highlight:'#78e4bb',source:'#ffd584'},
  Iris:{canvas:'#100e18',tint:'#584978',highlight:'#bdabff',source:'#ffa6bd'},
};
const hex = /^#[0-9a-f]{6}$/i;
const same = (a,b) => Object.keys(fields).every(k => a[k] === b[k]);

function readPalette() {
  try {
    const colors = JSON.parse(localStorage.getItem(storageKey));
    if (colors && Object.keys(fields).every(k => typeof colors[k] === 'string' && hex.test(colors[k]))) return colors;
  } catch { /* Storage can be unavailable in a private window. */ }
  return presets.Default;
}

export function designStudio({$,h,background}) {
  const root = document.documentElement;
  const inputs = new Map(), cards = new Map();
  let saved = readPalette(), draft, tabOnly;
  function paint(colors) {
    background.set(colors.canvas);
    root.classList.toggle('customPalette',!same(colors,presets.Default));
    for (const key of Object.keys(fields)) root.style.setProperty('--studio-'+key,colors[key]);
  }
  function preview(colors) {
    draft = colors;
    for (const [key,input] of inputs) {
      input.value = colors[key];
      input.nextElementSibling.textContent = colors[key].toUpperCase();
    }
    for (const [name,card] of cards) card.setAttribute('aria-pressed',String(same(colors,presets[name])));
    paint(colors);
  }
  const presetsRow = h('div',{class:'studioPresets',role:'group','aria-label':'Color presets'});
  for (const [name,colors] of Object.entries(presets)) {
    const card = h('button',{type:'button',title:'Preview '+name,onclick:() => preview(colors)},
      h('span',{'aria-hidden':'true'},Object.values(colors).map(color => h('i',{style:'background:'+color}))),name);
    presetsRow.append(card);
    cards.set(name,card);
  }
  const rows = Object.entries(fields).map(([key,label]) => {
    const input = h('input',{type:'color','aria-label':label,title:'Choose '+label.toLowerCase()});
    input.oninput = () => preview({...draft,[key]:input.value});
    inputs.set(key,input);
    return h('label',{},label,input,h('span',{'aria-hidden':'true'}));
  });
  const notice = h('p',{role:'status'});
  const apply = h('button',{class:'btn primary',text:'Apply',onclick:() => {
    if (!tabOnly) {
      try {
        if (same(draft,presets.Default)) localStorage.removeItem(storageKey);
        else localStorage.setItem(storageKey,JSON.stringify(draft));
      } catch {
        tabOnly = true;
        notice.textContent = 'Browser storage unavailable. Use these colors in this tab only?';
        apply.textContent = 'Use in tab';
        return;
      }
    }
    saved = draft;
    dialog.close();
  }});
  const dialog = h('dialog',{id:'studioDialog','aria-labelledby':'studioTitle'},
    h('h1',{id:'studioTitle',text:'Color design studio'}),presetsRow,...rows,notice,
    h('div',{class:'studioActions'},
      h('button',{class:'btn',text:'Reset',title:'Preview default colors',onclick:() => preview(presets.Default)}),
      h('button',{class:'btn',text:'Cancel',onclick:() => dialog.close()}),apply));
  document.body.append(dialog);
  dialog.onclose = () => paint(saved); // Escape and Cancel both restore the last applied palette.
  $('designStudio').onclick = () => {
    tabOnly = false;
    apply.textContent = 'Apply';
    notice.textContent = 'Preview live. Apply to all designs in this browser.';
    preview(saved);
    dialog.showModal();
  };
  window.addEventListener('storage',event => {
    if (event.key !== storageKey && event.key !== null) return;
    saved = readPalette();
    if (!dialog.open) paint(saved);
  });
  paint(saved);
}
