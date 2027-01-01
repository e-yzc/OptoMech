// ------------------------------------------------------------------ drawing the scene
function buildElement(el, drawRing) {
  const [xl, , zl] = el.frame.map(r => new THREE.Vector3(...r));
  const group = new THREE.Group();
  // The lathe turns the outline about its Y axis; map that axis onto the element axis.
  group.applyMatrix4(new THREE.Matrix4().makeBasis(xl, zl, new THREE.Vector3().crossVectors(xl, zl))
    .setPosition(new THREE.Vector3(...el.position)));
  if (el.mesh) {  // lens, prism or wedge triangles in local x, y, z: to group (x, z, -y)
    const p = el.mesh.positions, pos = new Float32Array(p.length);
    for (let i = 0; i < p.length; i += 3) { pos[i] = p[i]; pos[i + 1] = p[i + 2]; pos[i + 2] = -p[i + 1]; }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geometry.setIndex(el.mesh.index);
    geometry.computeVertexNormals();
    const coating = el.mesh.coating_count;
    if (coating) {  // the wedge's coated front face, then its sloping rear and cylindrical glass rim
      geometry.addGroup(0, coating, 0);
      geometry.addGroup(coating, el.mesh.index.length - coating, 1);
    }
    group.add(new THREE.Mesh(geometry, coating ? [MATERIALS[el.type], MATERIALS.lens] : MATERIALS[el.type]));
  } else if (el.outline) {  // a shaped opening: group X is local x, group Y the axis, group Z is -local y
    const shape = new THREE.Shape(el.outline.map(([x, y]) => new THREE.Vector2(x, y)));
    if (el.hole_radius) shape.holes.push(new THREE.Path().absarc(0, 0, el.hole_radius, 0, 2 * Math.PI, true));
    const depth = el.depth || 1.5;
    const [z0, z1] = el.span || (depth < 0 ? [depth, 0] : [0, depth]);  // the body from z0 to z1 along the axis
    const geometry = el.cube_side ? new THREE.ShapeGeometry(shape)  // coating across the diagonal
      : new THREE.ExtrudeGeometry(shape, { depth: z1 - z0, bevelEnabled: false });
    const plate = new THREE.Mesh(geometry, MATERIALS[el.type]);
    plate.rotation.x = -Math.PI / 2;  // shape (x, y) to group (x, 0, -y), extruded along group +Y
    plate.position.y = z0;
    group.add(plate);
  } else {
    const outline = el.profile.map(([r, z]) => new THREE.Vector2(r, z));
    group.add(new THREE.Mesh(new THREE.LatheGeometry(outline, 72), MATERIALS[el.type]));
  }
  if (el.ring && drawRing && $('hardwareOn').checked) {
    const { inner_radius: ri, outer_radius: ro, thickness: t, axis_height: ah, style, offset } = el.ring;
    if (style === 'plate') {  // square body with the optic bore; group Y is the element axis, group Z points down
      const plate = new THREE.Shape([[-ro, ah], [ro, ah], [ro, ah - 2 * ro], [-ro, ah - 2 * ro]].map(p => new THREE.Vector2(...p)));
      plate.holes.push(new THREE.Path().absarc(0, 0, ri, 0, 2 * Math.PI, true));
      const body = new THREE.Mesh(new THREE.ExtrudeGeometry(plate, { depth: t, bevelEnabled: false, curveSegments: 48 }), MATERIALS.hardware);
      body.rotation.x = Math.PI / 2;
      body.position.y = offset + t / 2;
      group.add(body);
    } else {
      const ring = [[ri, -t / 2], [ro, -t / 2], [ro, t / 2], [ri, t / 2], [ri, -t / 2]].map(p => new THREE.Vector2(...p));
      group.add(new THREE.Mesh(new THREE.LatheGeometry(ring, 72), MATERIALS.hardware));
    }
    if (style !== 'plate' && ah > ro) {  // short stem between the ring and the top of the post; the lathe Z axis points down
      const stem = new THREE.Mesh(new THREE.BoxGeometry(14, t, ah - ro), MATERIALS.hardware);
      stem.position.set(0, 0, (ah + ro) / 2);
      group.add(stem);
    }
  }
  if (el.cube_side) {
    const cube = new THREE.Mesh(new THREE.BoxGeometry(el.cube_side, el.cube_side, el.cube_side), MATERIALS.cube);
    cube.rotation.z = Math.PI / 4;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(cube.geometry), new THREE.LineBasicMaterial({ color: 0x8fa3bd, transparent: true, opacity: 0.6 }));
    edges.rotation.z = Math.PI / 4;
    group.add(cube, edges);
  }
  return group;
}

let lastData = null;
// Vendor bodies: one geometry per part, fetched once and shared by every instance.
const partGeometry = new Map();  // part number -> BufferGeometry, or null when the server has no body
const requested = new Set();
function loadBodies(data) {  // the scene is drawn at once with simplified shapes; each body swaps in as it arrives
  const wanted = new Set((data.shapes || []).filter(s => s.vendor).map(s => s.part));
  if (data.table && data.table.vendor) wanted.add(data.table.part);
  const missing = [...wanted].filter(part => !requested.has(part));
  missing.forEach(part => requested.add(part));
  return Promise.all(missing.map(async part => {
    let geometry = null;
    try {
      const m = await (await fetch('./api/mesh?part=' + encodeURIComponent(part))).json();
      if (!m.error) {
        geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(m.positions, 3));
        geometry.setIndex(m.indices);
        geometry.computeVertexNormals();
        geometry.userData.shared = true;
      }
    } catch (e) { /* fall back to the simplified shape */ }
    partGeometry.set(part, geometry);
    if (lastData) draw(lastData);
  }));
}

function disposeGroup(group) {
  group.traverse(o => {
    if (o.geometry && !o.geometry.userData.shared) o.geometry.dispose();
    if (o.isCSS2DObject) o.element.remove();
  });
}

function clearRays() {
  const index = pickables.indexOf(rayLines);
  if (index >= 0) pickables.splice(index,1);
  for (const line of rayGroup.children) {
    if (line.isCSS2DObject) { line.element.remove(); continue; }
    line.geometry.dispose();
    line.material.dispose();
  }
  rayGroup.clear();
  rayLines = null;
  rayIndex = [];
}

function resetContent() {
  clearRays();
  componentLabels.clear();
  scene.remove(content);
  disposeGroup(content);
  content = new THREE.Group();
  scene.add(content);
  drawnHardware.clear();
  pickables.length = 0;
  byName.clear();
}

function lineSegments(positions, options, colors) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  if (colors) geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return new THREE.LineSegments(geometry, new THREE.LineBasicMaterial(options));
}

// WebGL lines are one device pixel wide. Give visible chief rays a constant
// screen-space stroke while retaining the original line geometry for picking.
const viewport = new THREE.Vector2();
function strokeChiefs(lines, isChief, width) {
  const {position,color} = lines.geometry.attributes;
  const starts = [], ends = [], colors = [];
  for (let i=0;i<position.count;i+=2) {
    if (!isChief(i/2)) continue;
    starts.push(...position.array.subarray(3*i,3*i+3));
    ends.push(...position.array.subarray(3*i+3,3*i+6));
    colors.push(...color.array.subarray(3*i,3*i+3));
  }
  if (!starts.length) return;
  const geo = new THREE.InstancedBufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute([0,-1,0, 1,-1,0, 1,1,0, 0,1,0],3));
  geo.setIndex([0,1,2,0,2,3]);
  for (const [name,values] of Object.entries({startPoint:starts,endPoint:ends,tint:colors})) {
    geo.setAttribute(name,new THREE.InstancedBufferAttribute(new Float32Array(values),3));
  }
  const material = new THREE.ShaderMaterial({
    uniforms:{screenSize:{value:viewport},stroke:{value:width}},
    transparent:true,depthWrite:false,side:THREE.DoubleSide,
    vertexShader:`
      attribute vec3 startPoint, endPoint, tint;
      uniform vec2 screenSize;
      uniform float stroke;
      varying vec3 rgb;
      void main() {
        vec4 a = projectionMatrix * modelViewMatrix * vec4(startPoint,1.);
        vec4 b = projectionMatrix * modelViewMatrix * vec4(endPoint,1.);
        vec2 d = (b.xy*a.w - a.xy*b.w) * screenSize;
        vec2 normal = vec2(-d.y,d.x) / max(length(d),1.e-7);
        gl_Position = mix(a,b,position.x);
        gl_Position.xy += normal * position.y * stroke * gl_Position.w / screenSize;
        rgb = tint;
      }`,
    fragmentShader:`
      varying vec3 rgb;
      void main() {
        gl_FragColor = vec4(rgb,1.);
        #include <colorspace_fragment>
      }`
  });
  const mesh = new THREE.Mesh(geo,material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;
  rayGroup.add(mesh);
}
function coloredRays(rows, sourceOf, opacity, bounds) {
  const positions = new Float32Array(rows.length * 6), colors = new Float32Array(rows.length * 6);
  rows.forEach((row, i) => {
    const start = place(row.slice(0, 3)), end = place(row.slice(3, 6));
    positions.set([...start, ...end], i * 6);
    if (bounds) {
      bounds.expandByPoint(new THREE.Vector3(...start));
      bounds.expandByPoint(new THREE.Vector3(...end));
    }
    const source = sourceOf(row, i);
    const color = (source && srcColor.get(source.name)) || wavelengthRGB(row[6]);
    colors.set(color, i * 6);
    colors.set(color, i * 6 + 3);
  });
  return lineSegments(positions, { vertexColors: true, transparent: true, opacity, depthWrite: false }, colors);
}

let fitted = false, bounds = new THREE.Box3();
let draftRays = null;
const rayGroup = new THREE.Group();
scene.add(rayGroup);
let rayLines = null, rayIndex = [];   // the drawn ray segments and, per drawn segment, its index in data.segments
const pickables = [];                 // objects a click or hover can hit
const byName = new Map();             // element or source name -> its drawn objects
const srcOn = new Map();              // source name -> drawn
const srcColor = new Map();           // source name -> [r, g, b] picked in the ray list, else its wavelength's colour
const sourceRGB = s => srcColor.get(s.name) || wavelengthRGB([s.wavelength_nm].flat()[0]);
// WebGL ray colors are linear RGB. Convert them to sRGB for the labels and swatches.
const sourceColor = s => css(sourceRGB(s));
const hexRGB = hex => [1, 3, 5].map(k => parseInt(hex.slice(k, k + 2), 16) / 255);
const rgbHex = rgb => '#' + rgb.map(v => Math.round(v * 255).toString(16).padStart(2, '0')).join('');

function pathVisible(fates) {
  return fates.some(fate => document.querySelector(`[data-status="${fate}"]`).checked);
}
function rayVisible(data, i) {
  if (view === 'schematic') return false;  // it draws schematic_rays instead
  const rayId = data.seg_info[i][0];
  if (!rayVisibleSource(data, rayId)) return false;
  if (data.rays[rayId]?.[2] && !$('diffractedOn').checked) return false;
  return pathVisible(data.seg_fates[i]);
}
