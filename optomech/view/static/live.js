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

// One trace at a time. While it runs, retain only the newest requested position.
// Publish intermediate frames during a drag, but never cross a release, file or filter change.
export function liveMeasurements({getJSON, stepQ, entries, moving, panels}) {
  let pending, running = false, timer, previous;
  async function run() {
    timer = null;
    if (running || !pending) return;
    const frame = pending;
    pending = null;
    running = true;
    const {version,queries,drafts,dragging} = frame;
    try {
      let results = {};
      if (frame.error) throw frame.error;
      if (drafts.length && Object.keys(queries).length) {
        results = await getJSON('./api/preview?'+version.slice(1),{
          method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({entries:drafts,moving:dragging,...queries})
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
      if (pending) timer = setTimeout(run,0);
    }
    function deliver(results,error) {
      if (version !== stepQ() || (pending && !(dragging && pending.dragging && pending.key === frame.key))) return;
      for (const kind of Object.keys(queries)) {
        panels[kind].receive(results[kind] || {error}, drafts.length > 0, !!pending);
      }
    }
  }
  return function refresh(force = false) {
    const queries = {};
    for (const [kind,panel] of Object.entries(panels)) {
      const params = panel.query();
      if (params) queries[kind] = params;
    }
    const key = JSON.stringify(queries), version = stepQ(), dragging = moving();
    let drafts = [], error;
    try { drafts = entries(); } catch (e) { error = e; }
    const signature = JSON.stringify([version,key,dragging,drafts,error?.message]);
    if (!force && signature === previous) return;
    previous = signature;
    pending = {queries,key,version,dragging,drafts,error};
    for (const kind of Object.keys(queries)) panels[kind].pending();
    if (!running && !timer) timer = setTimeout(run,dragging ? 35 : 60);
  };
}

// Keep one request in flight per lane. A full trace already running for an old
// position must neither delay the next drag nor paint over its newer geometry.
export function liveRays({entries, stepQ, getJSON, receive, pending}) {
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
    if (frame !== current) return;
    if (lane.busy) {
      lane.next = {frame,quality};
      return;
    }
    lane.busy = true;
    try {
      const drawing = await getJSON('./api/preview?'+frame.version.slice(1), {
        method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({entries:frame.edits,ray_quality:quality})
      });
      if (!current || stepQ() !== frame.version || current.version !== frame.version) return;
      // Show intermediate motion even when input is faster than the server.
      if (current !== frame && !(quality === 'quick' && current.motion && current.motion === frame.motion)) return;
      if (current.settled) return;
      current.settled = quality === 'full';
      receive(drawing,quality);
    } catch (err) {
      if (current === frame && !frame.settled && frame.version === stepQ()) receive(null,'error',err.message);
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
    const version = stepQ(), key = JSON.stringify(edits);
    if (current?.key === key && current.version === version) {
      if (!moving) current.motion = null;
      return;
    }
    const motion = moving ? current?.motion || {} : null;
    const frame = current = {edits,key,version,motion};
    pending();
    // Throttle the first frame without postponing it on every pointer event.
    if (!quickTimer) quickTimer = setTimeout(() => {
      quickTimer = null;
      request(fast,current,'quick');
    },16);
    clearTimeout(mediumTimer);
    clearTimeout(fullTimer);
    mediumTimer = setTimeout(() => request(fast,frame,'medium'),150);
    fullTimer = setTimeout(() => request(full,frame,'full'),400);
  }
  return {update,reset};
}
