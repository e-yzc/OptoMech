window.initialScene = bundle.source;
const code = new Blob([Uint8Array.from(atob(bundle.worker), c=>c.charCodeAt(0))]);
const workerURL = new Response(code.stream().pipeThrough(new DecompressionStream('gzip')))
  .blob().then(b => URL.createObjectURL(new Blob([b],{type:'text/javascript'})));
let engine, sequence=0;
window.nativeOptics = async (path,yaml,signal) => {
  const url = await workerURL;
  signal.throwIfAborted();
  engine ??= new Worker(url);
  const id = ++sequence;
  return new Promise((resolve,reject) => {
    function cancel() {
      engine.terminate();
      engine=null;
      reject(signal.reason || Error('Trace interrupted'));
    }
    engine.onmessage = ({data}) => {
      if (data.id!==id) return;
      signal.removeEventListener('abort',cancel);
      if (data.error) reject(Error(data.error));
      else resolve(data.buffer);
    };
    engine.onerror = () => { signal.removeEventListener('abort',cancel); cancel(); };
    signal.addEventListener('abort',cancel,{once:true});
    engine.postMessage({id,path,yaml});
  });
};
