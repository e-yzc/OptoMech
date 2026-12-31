// The server returns the native report. Keep the viewer free of scoring logic.
export function tolerancePanel({$,getJSON,draftEntries,ready,saveEdit}) {
  const form=$('tolForm'), method=$('tolMethod'), spec=$('tolSpec'), frame=$('tolFrame');
  let base, saved='', ticket=0, snapshot, response;
  const status=text=>{ $('tolStatus').textContent=text; };
  const signature=()=>JSON.stringify(draftEntries());
  function clear(message='') {
    ++ticket;
    response=null;
    snapshot=undefined;
    frame.hidden=true;
    frame.removeAttribute('srcdoc');
    $('tolExports').hidden=true;
    $('tolRun').disabled=false;
    status(message);
  }
  function inputs() {
    $('tolSamples').disabled=method.value!=='monte_carlo';
    $('tolIndex').disabled=method.value!=='replay';
    $('tolSeed').disabled=method.value==='sensitivity';
    $('tolSave').disabled=spec.value===saved || !spec.value.trim();
  }
  form.oninput=()=>{ clear(); inputs(); };
  method.onchange=inputs;
  $('tolReset').onclick=()=>{ spec.value=saved; clear(); inputs(); };
  $('tolSave').onclick=async()=>{
    if (!ready(base) || draftEntries().length) return status('Save or discard placement changes first.');
    if (await saveEdit({op:'tolerancing',spec:spec.value},base,true)) status('Study saved. Undo restores the previous specification.');
  };
  form.onsubmit=async event=>{
    event.preventDefault();
    if (!ready(base)) return status('Finish the current edit before running a study.');
    if (!spec.value.trim()) {
      $('tolSetup').open=true;
      return status('Enter the errors and requirements for this scene.');
    }
    clear('Tracing assemblies…');
    const id=ticket;
    snapshot=signature();
    $('tolRun').disabled=true;
    const request={method:method.value,entries:draftEntries(),samples:Number($('tolSamples').value),
      seed:Number($('tolSeed').value),index:Number($('tolIndex').value),compensate:$('tolComp').checked};
    if (spec.value!==saved) request.spec=spec.value;
    try {
      const result=await getJSON('./api/tolerance?version='+encodeURIComponent(base),{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});
      if (ticket!==id) return;
      if (!ready(base) || snapshot!==signature()) return clear('Placement changed. Run the study again.');
      response=result;
      $('tolSetup').open=false;
      frame.srcdoc=result.html;
      frame.hidden=false;
      $('tolExports').hidden=false;
      status(request.entries.length || request.spec ? 'Draft result · unsaved changes included' : 'Saved scene · prescribed ray count');
    } catch (error) {
      if (ticket===id) clear(error.message);
    } finally {
      if (ticket===id) $('tolRun').disabled=false;
    }
  };
  for (const format of ['html','csv','json']) $('tol'+format).onclick=()=>{
    if (!response || !ready(base) || snapshot!==signature()) return clear('Run again for the current placement.');
    const content=format==='json' ? JSON.stringify(response.result,null,2) : response[format];
    const blob=new Blob([content],{type:format==='json'?'application/json':'text/'+format+';charset=utf-8'});
    const link=document.createElement('a');
    link.href=URL.createObjectURL(blob);
    link.download='tolerance-'+method.value+'.'+format;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),30000);
  };
  function load(data) {
    $('tolTab').style.display=data?.editor ? '' : 'none';
    if (data?.version===base) return;
    const edited=base && spec.value!==saved;
    base=data?.version;
    const next=data?.tolerancing || '';
    const retain=edited && saved===next;
    saved=next;
    if (!retain) spec.value=saved;
    $('tolSetup').open=!saved || !!retain;
    clear(retain ? 'Placement changed. Review your draft study.' : '');
    inputs();
  }
  load.draftChanged=()=>{
    if (snapshot!==undefined && snapshot!==signature()) clear('Placement changed. Run again.');
  };
  return load;
}
