// Exaggerate sag for legibility, preserving the sign and relative curvature
// of the outer faces. A plane has exactly zero sag even when flipped.
export function lensProfile(surfaces) {
  const curvature = face => Number.isFinite(face?.radius_mm) && face.radius_mm !== 0 ? 1/face.radius_mm : 0;
  const front = curvature(surfaces[0]), back = -curvature(surfaces.at(-1));
  const scale = Math.max(Math.abs(front),Math.abs(back)) || 1;
  const sag = c => !c ? 0 : (c > 0 ? .115 : -.026)*Math.abs(c)/scale;
  return {front:sag(front),back:sag(back),cylinder:surfaces.some(s => s.cylinder),
    seams:surfaces.slice(1,-1).map(s => Math.sign(curvature(s)))};
}

// Keep the 3D sample out of the projection. Each margin has its own path fate.
export function schematicPaths(data, chief, edges, sources, pathVisible) {
  const blocks = [], stoppedEdges = new Set();
  const rows = data.schematic_rays.filter((row,i) => {
    if (sources.get(data.sources[row[7]]?.name) === false || !pathVisible(data.schematic_fates[i])) return false;
    if (!(row[8] === 1 ? edges : row[8] === 0 && chief)) return false;
    const block = data.schematic_blocks?.[i];
    if (block && row[8] === 1) stoppedEdges.add(row);
    if (block) blocks.push({...block,edge:row[8] === 1,point:row.slice(3,6)});
    return true;
  });
  return {rows,blocks,stoppedEdges};
}

// Split converging margins at their physical crossing before compressing
// the diagram. Otherwise a lens focus and the drawn waist can drift apart.
export function splitWaists(rows,stoppedEdges) {
  const out = [];
  for (let i=0;i<rows.length;i++) {
    const a=rows[i], b=rows[i+1];
    if (a[8]===1 && b?.[8]===1 && a[7]===b[7] && !stoppedEdges.has(a) && !stoppedEdges.has(b)) {
      const dx=a[3]-a[0], dy=a[4]-a[1], ex=b[3]-b[0], ey=b[4]-b[1];
      const det=dx*ey-dy*ex;
      const t=((b[0]-a[0])*ey-(b[1]-a[1])*ex)/det;
      const u=((b[0]-a[0])*dy-(b[1]-a[1])*dx)/det;
      if (t>0 && t<1 && u>0 && u<1) {
        const waist=a.slice(0,3).map((v,k)=>v+t*(a[k+3]-v));
        for (const edge of [a,b]) out.push([...edge.slice(0,3),...waist,...edge.slice(6)]);
        for (const edge of [a,b]) out.push([...waist,...edge.slice(3)]);
        i++;
        continue;
      }
    }
    out.push(a);
  }
  return out;
}

// The payload groups each chief segment with its two projected margins.
// Schematic distances are compressed. Compute the visible waist *after*
// projection so the tint meets the drawn edges on both sides of a focus.
export function diagramTriangles(rows, place, colorOf, stoppedEdges = new Set()) {
  const beams = {positions:[],colors:[]}, arrows = {positions:[],colors:[]};
  const triangle = (layer,a,b,c,color) => {
    layer.positions.push(...a,...b,...c);
    layer.colors.push(...color,...color,...color);
  };
  for (let i=0; i<rows.length; i++) {
    const row = rows[i], color = colorOf(row);
    const a = place(row.slice(0,3)), b = place(row.slice(3,6));
    const dx = b[0]-a[0], dy = b[1]-a[1];
    if (row[8] === 0) {
      const length = Math.hypot(dx,dy);
      if (length < 20) continue;
      const x = dx/length, y = dy/length;
      const at = (along,across) => [a[0]+dx*.28+x*along-y*across, a[1]+dy*.28+y*along+x*across, a[2]];
      triangle(arrows,at(1.5,0),at(-1,.85),at(-1,-.85),color);
      continue;
    }
    const other = rows[i+1];
    if (row[8] !== 1 || other?.[8] !== 1 || row[7] !== other[7]) continue;
    i++;
    // A diagonal fill between a stopped edge and a continuing edge would
    // suggest a taper that the trace never produced.
    if (stoppedEdges.has(row) !== stoppedEdges.has(other)) continue;
    const c = place(other.slice(0,3)), d = place(other.slice(3,6));
    const ex = d[0]-c[0], ey = d[1]-c[1], det = dx*ey-dy*ex;
    const t = ((c[0]-a[0])*ey-(c[1]-a[1])*ex)/det;
    const u = ((c[0]-a[0])*dy-(c[1]-a[1])*dx)/det;
    if (t>0 && t<1 && u>0 && u<1) {
      const waist = a.map((v,k) => v+t*(b[k]-v));
      triangle(beams,a,c,waist,color);
      triangle(beams,b,d,waist,color);
    } else {
      triangle(beams,a,b,c,color);
      triangle(beams,b,d,c,color);
    }
  }
  return {beams,arrows};
}
