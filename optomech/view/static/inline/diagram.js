// The schematic: the scene from above with its empty stretches squeezed, as a ray diagram is drawn. Each table
// axis is mapped on its own. Along a lens axis the scale is constant so the
// lens, its two foci and a moving pointer always travel the same distance.
// Elsewhere a gap of d mm between knots
// becomes 8 d^(1/3) units (1200 mm draws about 4 times 20 mm). Within SCHEMATIC_ZONE mm of a knot, and across any
// gap shorter than two zones, the scale is one fixed SCHEMATIC_SCALE units per mm, so optics and the beams through
// them keep their true proportions, a cone stays symmetric about its chief, and a beam stays straight and its rays
// parallel from one optic to the next; only the middle of a long gap is squeezed. The
// map is for looking at: distances and angles in it are not the bench's.
const SCHEMATIC_ZONE = 10, SCHEMATIC_SCALE = 1.0;  // 2 x 10 mm at 1.0 fits in 8 x 20^(1/3) = 21.7 units
let place = p => p;  // world [x, y, z] -> drawn [x, y, z]: the identity outside the schematic
function schematicPlace(data) {
  const knotsOf = k => {
    const v = [...data.elements.map(e => e.position[k]), ...data.sources.map(e => e.position[k])].sort((a, b) => a - b);
    const out = [];
    for (const x of v) if (!out.length || x - out[out.length - 1] > 2) out.push(x);  // within 2 mm: one knot
    return out;
  };
  const axis = k => {
    const kn = knotsOf(k), at = [0], Z = SCHEMATIC_ZONE, S = SCHEMATIC_SCALE;
    for (let i = 1; i < kn.length; i++) {
      const d = kn[i] - kn[i - 1];
      at.push(at[i - 1] + (d <= 2 * Z ? S * d : Math.max(8 * Math.cbrt(d), 2 * S * Z)));
    }
    if (kn.length>1 && data.elements.some(el=>el.focal_offsets && Math.abs(el.axis[k])>1e-9)) {
      // Retain the fitted span, distributing the compression evenly. Inverting
      // a piecewise map at the lens and reapplying it at F amplified motion.
      const scale = at.at(-1)/(kn.at(-1)-kn[0]);
      return x => (x-kn[0])*scale;
    }
    return x => {
      if (!kn.length) return x;
      const n = kn.length - 1;
      if (x <= kn[0]) return at[0] - S * (kn[0] - x);
      if (x >= kn[n]) return at[n] + S * (x - kn[n]);
      let i = 0; while (kn[i + 1] < x) i++;
      const d = kn[i + 1] - kn[i], dd = at[i + 1] - at[i], t = x - kn[i];
      if (d <= 2 * Z) return at[i] + S * t;  // a short gap: true proportions across it
      if (t <= Z) return at[i] + S * t;
      if (t >= d - Z) return at[i + 1] - S * (d - t);
      return at[i] + S * Z + (dd - 2 * S * Z) * (t - Z) / (d - 2 * Z);
    };
  };
  const fx = axis(0), fy = axis(1);
  const project = p => [fx(p[0]), fy(p[1]), p[2]];
  project.lensLayout = data.elements.some(el=>el.focal_offsets);
  return project;
}
// An element as a ray-diagram symbol: the line across its aperture in the table plane, mapped, and a shape on it,
// drawn with borders SCHEMATIC_STROKE units wide (the mapped frame's units, as schematicPlace makes them).
const SCHEMATIC_STROKE = 0.7;
const SCHEMATIC_INCH = 25.4;  // with Real sizes off, every optic is drawn as a 1 inch one would be in its place
function schematicSymbol(el, isStop) {
  const light = document.documentElement.classList.contains('light');
  const c = new THREE.Vector3(...el.position), n = new THREE.Vector3(...el.axis);
  let w = new THREE.Vector3(0, 0, 1).cross(n);
  if (w.lengthSq() < 1e-9) w = new THREE.Vector3(1, 0, 0); else w.normalize();
  const half = (el.cube_side || el.diameter || (el.size ? el.size[0] : 25.4)) / 2;
  const m = new THREE.Vector3(...place(el.position)), real = $('realSizes').checked;
  // The center follows the diagram scale. Keep symbols locally undistorted.
  const at = place.lensLayout ? v => v.clone().sub(c).add(m) :
    v => new THREE.Vector3(...place([v.x, v.y, v.z]));
  const dirOf = v => at(c.clone().add(v)).sub(m).normalize();  // a world direction as drawn at this element
  const H = at(c.clone().addScaledVector(w, SCHEMATIC_INCH / 2)).distanceTo(m);  // half of a 1 inch optic, drawn
  const a = real ? at(c.clone().addScaledVector(w, -half)) : m.clone().addScaledVector(dirOf(w), -H);
  const b = real ? at(c.clone().addScaledVector(w, half)) : m.clone().addScaledVector(dirOf(w), H);
  const along = b.clone().sub(a), len = Math.max(along.length(), 1e-6), u = along.clone().divideScalar(len);
  const across = new THREE.Vector3(-u.y, u.x, 0);
  const group = new THREE.Group();
  const lift = pts => pts.map(p => new THREE.Vector3(p.x, p.y, m.z));
  const stroke = (pts, color, closed = true) => {  // a polyline as one strip of quads with mitred joins
    const P = pts.filter((p, k) => k === 0 || p.distanceToSquared(pts[k - 1]) > 1e-12);
    if (closed && P.length > 2 && P[0].distanceToSquared(P[P.length - 1]) < 1e-12) P.pop();
    const n = P.length, w = SCHEMATIC_STROKE / 2, tri = [];
    if (n < 2) return;
    const normal = (p, q) => { const d = q.clone().sub(p).normalize(); return new THREE.Vector3(-d.y, d.x, 0); };
    const side = [];  // per vertex: the offset to the strip's left edge, mitred, limited to 3 half widths
    for (let k = 0; k < n; k++) {
      const prev = closed || k > 0 ? P[(k - 1 + n) % n] : null, next = closed || k < n - 1 ? P[(k + 1) % n] : null;
      const n0 = prev ? normal(prev, P[k]) : null, n1 = next ? normal(P[k], next) : null;
      if (!n0 || !n1) { side.push((n0 || n1).multiplyScalar(w)); continue; }
      const m = n0.clone().add(n1), len = m.length();
      if (len < 1e-6) { side.push(n1.multiplyScalar(w)); continue; }
      m.divideScalar(len);
      side.push(m.multiplyScalar(Math.min(w / Math.max(m.dot(n1), 1e-6), 3 * w)));
    }
    for (let k = 0; k < (closed ? n : n - 1); k++) {
      const j = (k + 1) % n, a0 = P[k].clone().add(side[k]), a1 = P[k].clone().sub(side[k]);
      const b0 = P[j].clone().add(side[j]), b1 = P[j].clone().sub(side[j]);
      tri.push(a0, b0, b1, a0, b1, a1);
    }
    const g = new THREE.BufferGeometry().setFromPoints(lift(tri));
    const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
    mesh.position.z = 0.02; mesh.renderOrder = 3; group.add(mesh);
  };
  const fill = (pts, color, opacity) => {
    const shape = new THREE.Shape(pts.map(p => new THREE.Vector2(p.x, p.y)));
    const mesh = new THREE.Mesh(new THREE.ShapeGeometry(shape), new THREE.MeshBasicMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false }));
    mesh.position.z = m.z; group.add(mesh);
  };
  const bar = (k, color, opacity) => {  // a strip along the aperture, k of its length thick
    const t = across.clone().multiplyScalar(len * k / 2);
    const pts = [a.clone().add(t), b.clone().add(t), b.clone().sub(t), a.clone().sub(t)];
    fill(pts, color, opacity); stroke(pts, color);
  };
  if (el.type === 'lens') {
    // Each face from its radius (positive: centre of curvature along the axis): the face met first (on the -axis
    // side) bulges out when its radius is positive, the last one when it is negative; a plane face is flat.
    const faces = el.surfaces.filter(s => s.kind === 'refract')
      .sort((p, q) => n.dot(new THREE.Vector3(...p.origin)) - n.dot(new THREE.Vector3(...q.origin)));
    const {front,back,cylinder,seams} = lensProfile(faces);
    const side = Math.sign(at(c.clone().add(n)).sub(m).dot(across)) || 1;  // +1: the axis points along `across`
    const t0 = seams.length ? 0.065 : 0.04;
    const face = (k, dir) => Array.from({ length: 17 }, (_, i) => {
      const t = i / 16; return a.clone().lerp(b, t).addScaledVector(across, dir * len * (t0 + k * 4*t*(1-t)));
    });
    const left = face(front,-side), right = face(back,side);
    const pts = [...left,...right.slice().reverse()];
    fill(pts, cylinder ? 0x36bcb9 : 0x7fb2e5, 0.55);
    stroke(pts, cylinder ? (light ? 0x167078 : 0x8eeee8) : (light ? 0x386b96 : 0xb5d6f7));
    // Cemented boundaries curve toward the same side as the physical interface.
    seams.forEach((sign,j) => stroke(left.map((p,i) => p.clone().lerp(right[i],
      (j+1)/(seams.length+1) + sign*.16*(2*(i/8-1)**2-1)/seams.length)),(light ? 0x346998 : 0x80aacd),false));
    if (cylinder) for (const i of [3,5,11,13]) {
      stroke([left[i].clone().lerp(right[i],.15),left[i+1].clone().lerp(right[i+1],.85)],(light ? 0x167078 : 0x8eeee8),false);
    }
  } else if (el.type === 'ideal_lens') {  // a double arrow
    const head = len * 0.08;
    stroke([a, b], (light ? 0x885000 : 0xf2c879), false);
    for (const [p, dir] of [[a, u], [b, u.clone().negate()]]) {
      stroke([p.clone().addScaledVector(dir, head).addScaledVector(across, head), p, p.clone().addScaledVector(dir, head).addScaledVector(across, -head)], (light ? 0x885000 : 0xf2c879), false);
    }
  } else if (el.type === 'beamsplitter') {  // the coating as the diagonal of its cube
    if (el.cube_side) {
      // the cube's own corners, each mapped: the map acts on x and y apart, so a square with sides along them
      // stays a rectangle, and its diagonal, the coating, runs corner to corner
      const h = el.cube_side / 2, e1 = w.clone().add(n).normalize(), e2 = w.clone().sub(n).normalize();
      const hc = real ? h : SCHEMATIC_INCH / 2;  // Real sizes off: a 1 inch cube in its place, mapped as one
      const corner = (s1, s2) => at(c.clone().addScaledVector(e1, s1 * hc).addScaledVector(e2, s2 * hc));
      const pts = [corner(1, 1), corner(1, -1), corner(-1, -1), corner(-1, 1)];
      fill(pts, 0x6f9fd0, 0.45); stroke(pts, (light ? 0x3b6082 : 0x9cc0e6));
      stroke([corner(1, 1), corner(-1, -1)], (light ? 0x3b6082 : 0x9cc0e6), false);  // e1 + e2 runs along the coating, parallel to w
    } else stroke([a, b], (light ? 0x386b96 : 0xb5d6f7), false);
  } else if (el.type === 'mirror') bar(0.06, (light ? 0x47596b : 0xd8dde6), 0.95);
  else if (el.type === 'detector') bar(0.1, (light ? 0x147653 : 0x3fb27f), 0.9);
  else if (el.type === 'monitor') bar(0.04, (light ? 0x147653 : 0x3fb27f), 0.45);
  else bar(0.05, 0xaab3c0, 0.75);
  if (isStop) {  // the aperture stop of some beam: amber marks at its real clear aperture, across the symbol
    const r = (el.clear_aperture || el.diameter || 25.4) / 2, tick = Math.max(len * 0.12, 2);
    for (const sgn of [1, -1]) {
      const p = at(c.clone().addScaledVector(w, sgn * r));
      stroke([p.clone().addScaledVector(across, -tick), p.clone().addScaledVector(across, tick)], 0xffb347, false);
    }
  }
  return group;
}

// A fallback camera or plate has the same local-x bore as the tracer and CAD model.
// Extrude the face from -x, stopping at the sensor for a blind bore. Rotation around
// y maps the face's horizontal coordinate to -z and the extrusion axis to +x.
function housing(s, material) {
  const [length, width, height] = s.size;
  const front = -length / 2, back = length / 2, end = s.bore_end ?? back;
  const face = new THREE.Shape([
    [-height / 2, -width / 2], [height / 2, -width / 2],
    [height / 2, width / 2], [-height / 2, width / 2],
  ].map(p => new THREE.Vector2(...p)));
  face.holes.push(new THREE.Path().absarc(-s.bore_z, 0, s.bore_radius, 0, 2 * Math.PI, true));
  const shell = new THREE.ExtrudeGeometry(face, { depth: end - front, bevelEnabled: false, curveSegments: 48 });
  shell.rotateY(Math.PI / 2).translate(front, 0, 0);
  const group = new THREE.Group();
  group.add(new THREE.Mesh(shell, material));
  if (end < back) {
    const rear = new THREE.Mesh(new THREE.BoxGeometry(back - end, width, height), material);
    rear.position.x = (end + back) / 2;
    group.add(rear);
  }
  return group;
}
