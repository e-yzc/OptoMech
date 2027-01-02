// A single worker owns both the in-memory workspace and the tracing engine.
let handle;
function decode(encoded) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(encoded);
  const raw = atob(encoded), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

function unpack(payload) {
  const stream = new Response(decode(payload)).body.pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream);
}

async function initialize({runtime, project, files}) {
  const bundle = new Map();
  await Promise.all(Object.entries(runtime).map(async ([name, payload]) => {
    bundle.set(name, await unpack(payload).arrayBuffer());
  }));

  // Pyodide resolves its standard library and wheels relative to an absolute URL.
  // Only this worker sees the synthetic origin. Reject anything outside the bundle.
  const indexURL = 'https://optomech.invalid/';
  self.fetch = async input => {
    const url = new URL(input.url || input, indexURL);
    const bytes = bundle.get(url.pathname.slice(1));
    if (url.origin + '/' !== indexURL || !bytes) throw Error('Missing runtime file ' + url.pathname);
    const type = url.pathname.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream';
    return new Response(bytes, {headers: {'Content-Type': type}});
  };
  async function module(name) {
    const bytes = new Uint8Array(bundle.get(name));
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i,i+8192));
    return import("data:text/javascript;base64," + btoa(binary));
  }
  const {loadPyodide} = await module('pyodide.mjs');
  const {default: createPyodideModule} = await module('pyodide.asm.mjs');
  const py = await loadPyodide({indexURL, createPyodideModule});
  await py.loadPackage('numpy');
  bundle.clear();
  py.unpackArchive(decode(project), 'zip', {extractDir: '/app'});
  py.runPython("import sys; sys.path.insert(0, '/app')\nfrom backend import restore_files, handle");
  const restore = py.globals.get('restore_files');
  try { restore(JSON.stringify(files || {})); }
  finally { restore.destroy(); }
  handle = py.globals.get('handle');
}

let ready;
self.onmessage = async ({data}) => {
  if (data.runtime) {
    ready = initialize(data);
    try {
      const [, editor] = await Promise.all([ready, unpack(data.compressed).text()]);
      postMessage({ready: true, editor});
    } catch (error) {
      postMessage({error: String(error)});
    }
    return;
  }
  const {id, url, method = 'GET', body = ''} = data;
  try {
    await ready;
    postMessage({id, ...JSON.parse(handle(url, method, body || ''))});
  } catch (error) {
    postMessage({id, status: 500, body: JSON.stringify({error: String(error)})});
  }
};
