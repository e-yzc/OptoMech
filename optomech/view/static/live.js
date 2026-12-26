// Tracing can branch and repeat for interference. We know elapsed time, not
// how many paths remain. Keep one indicator for overlapping measurements.
export function traceProgress($) {
  const bar = $('busy'), jobs = new Set();
  let delay, clock;
  function render() {
    const job = jobs.values().next().value;
    if (!job) {
      clearTimeout(delay);
      clearInterval(clock);
      bar.hidden = true;
      return;
    }
    const host = $(job.opening ? 'stage' : 'traceBar');
    if (bar.parentElement !== host) host.prepend(bar);
    $('traceTask').textContent = job.label;
    $('traceTime').textContent = Math.floor((performance.now()-job.start)/1000)+' s';
    bar.hidden = false;
  }
  return (label,opening = false) => {
    const job = {label,opening,start:performance.now()};
    jobs.add(job);
    if (jobs.size === 1) delay = setTimeout(() => {
      render();
      clock = setInterval(render,1000);
    },300);
    return () => {
      jobs.delete(job);
      if (!jobs.size || !bar.hidden) render();
    };
  };
}

// Require two consecutive observations so an editor's temporary writes don't
// reload half of an update. Retry a deferred refresh on the next poll.
export function interfaceWatcher(reload) {
  let initial, candidate, checking = false, nextCheck = 0, assets;
  function observe(token) {
    if (!token) return;
    initial ??= token;
    if (token !== initial && token === candidate) reload();
    candidate = token;
  }
  return async header => {
    if (header !== null) return observe(header);
    // A workspace started before revision headers still has the user's undo
    // stack. Detect edits to its loaded assets without replacing that process.
    if (checking || performance.now() < nextCheck) return;
    checking = true;
    nextCheck = performance.now()+3000;
    try {
      const base = new URL('./',location.href).href;
      assets ??= [...new Set([base,...performance.getEntriesByType('resource').map(e => e.name)
        .filter(url => url.startsWith(base) && /^[\w.-]+\.(js|css)$/.test(url.slice(base.length)))])];
      const files = await Promise.all(assets.map(async url => {
        const r = await fetch(url,{cache:'no-store'});
        if (!r.ok) throw Error();
        return r.text();
      }));
      observe(files.join('\0'));
    } catch { /* Retry after the server or file is available again. */ }
    finally { checking = false; }
  };
}

// Measurements require a full trace. Leave dragging to liveRays, then share
// one measurement request across the visible panels on release.
export function liveMeasurements({getJSON, stepQ, entries, moving, panels, waiting = () => false}) {
  let current, running = false, timer;
  async function run() {
    timer = null;
    if (running || !current) return;
    // A transform can start between scheduling the timer and its first move.
    if (moving() || waiting()) { current = null; return; }
    const frame = current;
    running = true;
    const {version,queries,drafts} = frame;
    try {
      let results = {};
      if (frame.error) throw frame.error;
      if (drafts.length && Object.keys(queries).length) {
        results = await getJSON('./api/preview?'+version.slice(1),{
          method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({entries:drafts,...queries})
        });
      } else {
        await Promise.all(Object.entries(queries).map(async ([kind,params]) => {
          try { results[kind] = await getJSON('./api/'+kind+'?'+new URLSearchParams(params)+version); }
          catch (e) { results[kind] = {error:e.message}; }
        }));
      }
      deliver(results);
    } catch (e) {
      deliver({},e.message);
    } finally {
      running = false;
      if (current && current !== frame) timer = setTimeout(run,0);
    }
    function deliver(results,error) {
      if (frame !== current || version !== stepQ()) return;
      if (moving()) { current = null; return; }
      for (const kind of Object.keys(queries)) {
        panels[kind].receive(results[kind] || {error}, drafts.length > 0, false);
      }
    }
  }
  return function refresh(force = false) {
    const queries = {};
    for (const [kind,panel] of Object.entries(panels)) {
      const params = panel.query();
      if (params) queries[kind] = params;
    }
    if (moving() || waiting() || !Object.keys(queries).length) {
      current = null;
      for (const kind of Object.keys(queries)) panels[kind].pending();
      return;
    }
    const version = stepQ();
    let drafts = [], error;
    try { drafts = entries(); } catch (e) { error = e; }
    const signature = JSON.stringify([version,queries,drafts,error?.message]);
    if (!force && signature === current?.signature) return;
    current = {queries,version,drafts,error,signature};
    for (const kind of Object.keys(queries)) panels[kind].pending();
    if (!running && !timer) timer = setTimeout(run,60);
  };
}

const rayFormat = 'application/vnd.optomech.rays-v1';
export async function readReply(response) {
  if (response.headers.get('Content-Type') !== rayFormat) return response.json();
  const buffer = await response.arrayBuffer(), header = new DataView(buffer);
  const direct = header.getUint32(0,true), ghosts = header.getUint32(4,true);
  const offset = 8 + 56 * (direct + ghosts);
  const data = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,offset)));
  const rows = (start,count) => Array.from({length:count},(_,i) =>
    Array.from(new Float64Array(buffer,8+56*(start+i),7)));
  data.segments = rows(0,direct);
  data.ghost_segments = rows(direct,ghosts);
  return data;
}

// Keep one request in flight per lane. A full trace already running for an old
// position must neither delay the next drag nor paint over its newer geometry.
export function liveRays({entries, stepQ, getJSON, receive, pending, layers = () => ({})}) {
  let current, quickTimer, mediumTimer, fullTimer;
  const fast = {}, full = {};
  function reset() {
    current = null;
    fast.next = full.next = null;
    clearTimeout(quickTimer);
    quickTimer = null;
    clearTimeout(mediumTimer);
    clearTimeout(fullTimer);
  }
  async function request(lane, frame, quality) {
    if (frame !== current || frame.settled) return;
    if (lane.busy) {
      lane.next = {frame,quality};
      return;
    }
    lane.busy = true;
    try {
      const drawing = await getJSON('./api/preview?'+frame.version.slice(1), {
        method:'POST',headers:{'Content-Type':'application/json',Accept:rayFormat},
        body:JSON.stringify({entries:frame.edits,ray_quality:quality,...frame.layers})
      });
      if (!current || stepQ() !== frame.version || current.version !== frame.version) return;
      // Show intermediate motion even when input is faster than the server.
      if (current !== frame && !(quality === 'quick' && current.motion && current.motion === frame.motion)) return;
      if (current.settled) return;
      current.settled = quality === 'full';
      receive(drawing,quality);
    } catch (err) {
      if (current === frame && !frame.settled && frame.version === stepQ()) {
        if (quality === 'full') frame.failed = true;
        receive(null,'error',err.message);
      }
    } finally {
      lane.busy = false;
      const next = lane.next;
      lane.next = null;
      if (next && next.frame === current && !current.settled) request(lane,next.frame,next.quality);
    }
  }
  function update(moving) {
    let edits;
    try { edits = entries(); }
    catch (err) {
      reset();
      current = {invalid:true};
      receive(null,'error',err.message);
      return;
    }
    if (!edits.length) {
      if (current) { reset(); receive(null,'saved'); }
      return;
    }
    const version = stepQ(), visible = layers(), pose = JSON.stringify(edits);
    const key = JSON.stringify([pose,visible]);
    // A settled drawing includes both diagrams. Switching views or hiding
    // reflections needs only a redraw. Upgrade a direct trace once on demand.
    if (!moving && current?.settled && current.pose === pose && current.version === version) {
      if (!visible.ghosts || current.layers.ghosts) return;
      current = {edits,key,pose,version,layers:visible};
      pending();
      request(full,current,'full');
      return;
    }
    // Starting a drag at the same snapped position still cancels refinement.
    if (current?.key === key && current.version === version && (!moving || current.motion)) {
      if (!moving && current.motion) {
        const released = current;
        released.motion = null;
        clearTimeout(quickTimer);
        quickTimer = null;
        fullTimer = setTimeout(() => request(full,released,'full'),0);
      }
      return;
    }
    const motion = moving ? current?.motion || {} : null;
    const frame = current = {edits,key,pose,version,motion,layers:visible};
    pending();
    // Throttle the first frame without postponing it on every pointer event.
    if (!quickTimer) quickTimer = setTimeout(() => {
      quickTimer = null;
      request(fast,current,'quick');
    },16);
    clearTimeout(mediumTimer);
    clearTimeout(fullTimer);
    if (moving) return;
    mediumTimer = setTimeout(() => request(fast,frame,'medium'),150);
    fullTimer = setTimeout(() => request(full,frame,'full'),400);
  }
  const waiting = () => !!current && !current.invalid && !current.settled && !current.failed;
  return {update,reset,waiting};
}
