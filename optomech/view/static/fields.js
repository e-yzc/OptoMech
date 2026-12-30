import { icon } from './tools.js';

// One horizontal drag is one undoable edit, independent of pointer event rate.
export function numericField(h, input, caption, unit, before, preview) {
  const reset = h('button', {type:'button', class:'resetField',
    'aria-label':'Reset '+input.getAttribute('aria-label'),
    onclick:() => {
      before();
      input.value = input.defaultValue;
      preview();
      input.focus();
    }},icon('undo'));
  const label = h('span', {class:'scrub', text:caption});
  label.onpointerdown = e => {
    if (input.disabled || e.button || !e.isPrimary || !Number.isFinite(input.valueAsNumber)) return;
    e.preventDefault();
    label.setPointerCapture(e.pointerId);
    const start = input.valueAsNumber;
    const adjustment = input.dataset.prop?.startsWith('adjust_');
    const step = input.step === '1' ? 1 : adjustment || ['axis','na'].includes(input.dataset.prop) ? .001 : .1;
    let moved = false;
    label.onpointermove = event => {
      const delta = event.clientX - e.clientX;
      if (!moved && Math.abs(delta) < 3) return;
      const scale = event.altKey ? .1 : event.shiftKey ? 10 : 1;
      const amount = step === 1 ? Math.round(delta * scale / 2) : Math.round(delta / 2) * step * scale;
      const next = adjustment ? Math.max(+input.min,Math.min(+input.max,start+amount)) : start+amount;
      if (next === input.valueAsNumber) return;
      if (!moved) before();
      moved = true;
      input.value = String(+next.toPrecision(12));
      preview();
    };
    label.onlostpointercapture = () => {
      label.onpointermove = null;
      if (!moved) input.focus();
    };
  };
  return h('div',{class:'numberField'},label,input,h('span',{class:'fieldUnit',text:unit}),reset);
}
