// One preference per browser origin. The host owns live previews, including
// for embedded documents created while storage is unavailable.
(() => {
  const root = document.documentElement;
  const key = 'optomech.colors.1';
  const system = matchMedia('(prefers-color-scheme: dark)');
  const automatic = 'Follow system';
  const lights = {
    'Modern': '173f70 164e8b e6e6df f4f3ed ffffff 182635 a7acae dce9f6',
    'Chicago95': '000080 000080 c0c0c0 e4e4e4 ffffff 101018 838383 ccdcf9',
    'Solarized Light': '073642 116b79 e5e3d4 eee8d5 fdf6e3 073642 93a1a1 cde5dd',
    'Everforest': '344c43 45653a d8dfce eaeede fdfcf1 2e4039 95a797 d1e6bc',
    'Gruvbox Light': '3c3836 99450e ebd9ae f2e5bc fbf1c7 3c3836 a89984 ffdf94',
    'Rosé Pine Dawn': '463e5a 72548b eadfe3 f2e9e1 fffaf3 433e59 b5a7b6 e6d9f0',
  };
  const roles = ['title','accent','panel2','panel','canvas','text','line','active'];
  const custom = {
    Carbon:{canvas:'#1b1b22',tint:'#505a67',highlight:'#e2e9ed',source:'#6bd3ff'},
    Slate:{canvas:'#111316',tint:'#61666d',highlight:'#f4bd74',source:'#94dafb'},
    Moss:{canvas:'#0b1312',tint:'#365f55',highlight:'#78e4bb',source:'#ffd584'},
    Iris:{canvas:'#100e18',tint:'#584978',highlight:'#bdabff',source:'#ffa6bd'},
  };
  const fields = {canvas:'Canvas',tint:'Panel tint',highlight:'UI highlight',source:'Logo accent'};
  function read() {
    try {
      const value = JSON.parse(localStorage.getItem(key));
      if (typeof value === 'string' && (Object.hasOwn(lights,value) || value === 'Carbon')) return value;
      // Previous versions stored four custom dark colors directly.
      if (value && Object.keys(fields).every(k => /^#[0-9a-f]{6}$/i.test(value[k]))) return value;
    } catch { /* Storage may be blocked. */ }
    return automatic;
  }
  function resolve(value) {
    return value === automatic ? (system.matches ? 'Carbon' : 'Chicago95') : value;
  }
  function paint(value) {
    const name = resolve(value);
    const light = typeof name === 'string' && Object.hasOwn(lights,name);
    const colors = typeof name === 'object' ? name : null;
    root.dataset.theme = colors ? 'Custom' : name;
    root.classList.toggle('light',light);
    root.classList.toggle('customPalette',!!colors);
    const hex = light ? lights[name].split(' ') : [];
    roles.forEach((role,i) => root.style.setProperty('--'+role, light ? '#'+hex[i] : ''));
    for (const k of Object.keys(fields)) root.style.setProperty('--studio-'+k, colors?.[k] || '');
    if (colors) root.style.setProperty('--canvas',colors.canvas);
    window.dispatchEvent(new Event('optomech-theme'));
  }

  if (window.frameElement && parent.optoTheme) {
    window.optoTheme = {paint, open:parent.optoTheme.open};
    paint(parent.optoTheme.current);
    document.addEventListener('DOMContentLoaded',() => {
      document.getElementById('designStudio')?.addEventListener('click',window.optoTheme.open);
    });
    return;
  }

  let saved = read(), current = saved, dialog;
  function publish(value) {
    current = value;
    paint(current);
    for (const frame of document.querySelectorAll('iframe')) {
      frame.contentDocument?.defaultView?.optoTheme?.paint?.(current);
    }
  }
  window.optoTheme = {
    get current() { return current; },
    open() {
      if (!dialog) createPicker();
      dialog.showModal();
      dialog.refresh(saved);
    }
  };
  publish(saved);
  system.addEventListener('change',() => {
    if (current === automatic) {
      if (dialog?.open) dialog.refresh(current);
      else publish(current);
    }
  });
  window.addEventListener('storage',event => {
    if (event.key !== key && event.key !== null) return;
    saved = read();
    if (!dialog?.open) publish(saved);
  });
  document.addEventListener('DOMContentLoaded',() => {
    document.getElementById('designStudio')?.addEventListener('click',window.optoTheme.open);
  });

  function createPicker() {
    dialog = document.createElement('dialog');
    dialog.id = 'studioDialog';
    dialog.setAttribute('aria-labelledby','studioTitle');
    dialog.innerHTML = `
      <h1 id="studioTitle">Theme</h1>
      <div class="studioPresets"></div>
      <details><summary>Custom dark colors</summary><div class="studioPresets"></div></details>
      <p role="status"></p>
      <div class="studioActions"><button>Reset</button><button>Cancel</button><button class="primary">Apply</button></div>`;
    const [main,additional] = dialog.querySelectorAll('.studioPresets');
    const details = dialog.querySelector('details');
    const notice = dialog.querySelector('p');
    const [reset,cancel,apply] = dialog.querySelectorAll('.studioActions button');
    const choices = new Map();
    const inputs = new Map();
    let draft, tabOnly;
    function preview(value) {
      draft = value;
      const colors = typeof value === 'object' ? value : custom.Carbon;
      for (const [k,input] of inputs) {
        input.value = colors[k];
        input.nextElementSibling.textContent = colors[k].toUpperCase();
      }
      for (const [option,button] of choices) {
        const selected = typeof option === 'string' ? option === value :
          typeof value === 'object' && Object.keys(fields).every(k => value[k] === option[k]);
        button.setAttribute('aria-pressed',String(selected));
      }
      notice.textContent = 'Preview across all open designs. Apply to remember this setting.';
      apply.textContent = 'Apply';
      tabOnly = false;
      publish(value);
    }
    function add(group,name,value,swatches) {
      const button = document.createElement('button');
      const strip = document.createElement('span');
      strip.ariaHidden = 'true';
      for (const color of swatches) {
        const chip = document.createElement('i');
        chip.style.background = color;
        strip.append(chip);
      }
      button.setAttribute('aria-label',name);
      button.append(strip,name);
      button.onclick = () => preview(value);
      group.append(button);
      choices.set(value,button);
    }
    add(main,automatic,automatic,['#000080','#c0c0c0','#fff','#181b1f','#245276','#6bd3ff']);
    add(main,'Carbon','Carbon',Object.values(custom.Carbon));
    for (const name of ['Chicago95','Modern','Solarized Light','Everforest','Gruvbox Light','Rosé Pine Dawn']) {
      add(main,name,name,lights[name].split(' ').slice(0,6).map(c => '#'+c));
    }
    choices.get(automatic).title = 'Chicago95 in light mode and Carbon in dark mode';
    for (const [name,colors] of Object.entries(custom)) {
      if (name !== 'Carbon') add(additional,name,colors,Object.values(colors));
    }
    for (const [k,label] of Object.entries(fields)) {
      const row = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'color';
      input.setAttribute('aria-label',label);
      input.oninput = () => preview(Object.fromEntries([...inputs].map(([k,i]) => [k,i.value])));
      inputs.set(k,input);
      row.append(label,input,document.createElement('span'));
      details.append(row);
    }
    reset.onclick = () => preview(automatic);
    cancel.onclick = () => dialog.close();
    apply.onclick = () => {
      if (!tabOnly) {
        try {
          if (draft === automatic) localStorage.removeItem(key);
          else localStorage.setItem(key,JSON.stringify(draft));
        } catch {
          tabOnly = true;
          notice.textContent = 'Browser storage unavailable. Use this theme in this tab only?';
          apply.textContent = 'Use in tab';
          return;
        }
      }
      saved = draft;
      dialog.close();
    };
    dialog.refresh = value => {
      details.open = typeof value === 'object';
      preview(value);
    };
    dialog.onclose = () => { if (current !== saved) publish(saved); };
    document.body.append(dialog);
  }
})();
