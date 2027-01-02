const engine = Optics();
self.onmessage = async ({data:{id,path,yaml}}) => {
  try {
    const core = await engine, input = new TextEncoder().encode(yaml);
    if (input.length>4194304) throw Error('Expected at most 4 MiB of YAML');
    const p = core._malloc(input.length+1);
    try {
      core.HEAPU8.set(input,p);
      const q = core._evaluate_scene(p,input.length,path==='preview');
      const n = core._packet_size();
      if (!n) throw Error(new TextDecoder().decode(core.HEAPU8.subarray(q,core.HEAPU8.indexOf(0,q))));
      const buffer = core.HEAPU8.slice(q,q+n).buffer;
      self.postMessage({id,buffer},[buffer]);
    } finally { core._free(p); }
  } catch (e) { self.postMessage({id,error:e.message}); }
};
