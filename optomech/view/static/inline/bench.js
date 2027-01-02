// Swap only the light while editing. The camera, hardware and the drag's
// world-to-schematic mapping must remain stable across preview frames.
function drawRays(data, box) {
  clearRays();
  setIssues('Beam obstructions',Object.entries(data.schematic_blocks || {}).map(([index,block]) => {
    const row = data.schematic_rays[index];
    const name = [block.element,block.role?.replaceAll('_',' ')].filter(Boolean).join(' ') || block.part || 'hardware';
    const title = (row[8] ? 'Edge' : 'Chief')+' ray blocked by '+name;
    return {title,scope:data === lastData ? 'Saved' : trialDrafts ? 'Trial' : 'Draft',text:title+' at Z '+num(row[5])+' mm',target:block};
  }));
  // Rays: the light itself, shown by source and by what became of it.
  data.segments.forEach((s, i) => {
    if (box) {
      box.expandByPoint(new THREE.Vector3(...place(s.slice(0, 3))));
      box.expandByPoint(new THREE.Vector3(...place(s.slice(3, 6))));
    }
    if (rayVisible(data, i)) rayIndex.push(i);
  });
  rayLines = coloredRays(rayIndex.map(i => data.segments[i]), (_, j) => {
    const ray = data.rays[data.seg_info[rayIndex[j]][0]];
    return data.sources[ray?.[0]];
  }, data === draftRays ? .72 : .45);
  rayLines.userData.pick = { kind: 'ray' };
  rayGroup.add(rayLines); pickables.push(rayLines);
  if (view !== 'schematic') strokeChiefs(rayLines,i => {
    const id = data.seg_info[rayIndex[i]][0];
    return data.sources[data.rays[id]?.[0]]?.first_ray === id;
  },data === draftRays ? 2.4 : 1.6);
  if (view === 'schematic') {
    const {rows:paths,blocks,stoppedEdges} = schematicPaths(data,$('chiefOn').checked,$('edgeOn').checked,srcOn,pathVisible);
    const rows = splitWaists(paths,stoppedEdges);
    if (blocks.length) showBlockages(blocks);
    const {beams,arrows} = diagramTriangles(rows,place,row => srcColor.get(data.sources[row[7]].name) || wavelengthRGB(row[6]),stoppedEdges);
    for (const layer of [beams,arrows]) {
      if (!layer.positions.length) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position',new THREE.Float32BufferAttribute(layer.positions,3));
      geo.setAttribute('color',new THREE.Float32BufferAttribute(layer.colors,3));
      const material = new THREE.MeshBasicMaterial({vertexColors:true, transparent:true, side:THREE.DoubleSide,
        depthWrite:false, opacity:layer === beams ? (data === draftRays ? .24 : .14) : 1});
      const mesh = new THREE.Mesh(geo,material);
      mesh.renderOrder = layer === beams ? -1 : 2;
      rayGroup.add(mesh);
    }
    const diagram = coloredRays(rows, row => data.sources[row[7]], 1, box);
    diagram.userData.rows = rows;
    rayGroup.add(diagram);
    strokeChiefs(diagram,i => rows[i][8] === 0,data === draftRays ? 2.6 : 1.8);
  }
  // Ghost rays (Fresnel reflections at lens faces), fainter with each reflection.
  const ghosts = $('ghostRays').checked && view !== 'schematic' ? (data.ghost_segments || []).filter((s, i) => !data.ghost_info || rayVisibleSource(data, data.ghost_info[i][0])) : [];
  for (const order of [...new Set(ghosts.map(s => s[6]))]) {
    const gs = ghosts.filter(s => s[6] === order);
    const gp = new Float32Array(gs.length * 6);
    gs.forEach((s, i) => gp.set(s.slice(0, 6), i * 6));
    const share = data.ghosts_drawn && data.ghosts_drawn.of ? data.ghosts_drawn.segments / data.ghosts_drawn.of : 1;  // the payload sends a sample of the drawn rays' ghosts
    rayGroup.add(lineSegments(gp, { color: 0xc04fd0, transparent: true, opacity: Math.min(0.3, 0.02 / order / Math.max(share, 1e-3)), depthWrite: false }));
  }

}

function showBlockages(blocks) {
  for (const {point} of blocks) {
    const marker = label('×',new THREE.Vector3(...place(point)),'blockMark');
    marker.element.style.pointerEvents = 'none';
    rayGroup.add(marker);
  }
}

let proposal = null, returnToDiagram = false;
// Draw the optics and rays first. Resolve the front surface of the entire proposed
// assembly before blending blue, including where the post enters the holder.
const proposedDepth = new THREE.MeshBasicMaterial({transparent:true, colorWrite:false, depthWrite:true});
const proposedMaterial = new THREE.MeshStandardMaterial({color:0x72cbff, transparent:true,
  opacity:0.62, depthWrite:false, depthFunc:THREE.EqualDepth});
function previewSurfaces(root) {
  const surfaces = [];
  root.traverse(obj => { if (obj.isMesh) surfaces.push(obj); });
  for (const surface of surfaces) {
    const depth = new THREE.Mesh(surface.geometry, proposedDepth);
    depth.raycast = () => {};
    depth.renderOrder = 5;
    surface.renderOrder = 6;
    surface.add(depth);
  }
}
function previewMounts(plan) {
  if (!plan && !proposal && !returnToDiagram) return;
  const hadProposal = !!proposal;
  proposal = plan && (plan.boardChanged || plan.items.some(item => item.mount || item.remove)) ? plan : null;
  if (!lastData || (!hadProposal && !proposal && !returnToDiagram)) return;
  if (proposal && !hadProposal && view === 'schematic') {
    returnToDiagram = true;
    setView('persp');
    return;
  }
  if (!proposal && returnToDiagram && !drag) {
    returnToDiagram = false;
    if (view === 'persp') { setView('schematic'); return; }
  }
  draw(lastData);
  if (proposal && !hadProposal) fit();
}

// Replace just the hardware between live ray frames. Draft shapes are already
// in world coordinates, including the base's new hole and the post extension.
const drawnHardware = new Set();
let showingDraftHardware = false;
function drawHardware(data, shapes, box, body, layout) {
  showingDraftHardware = !!layout;
  if (drawnHardware.size) {
    for (const mesh of drawnHardware) {
      content.remove(mesh);
      disposeGroup(mesh);
      const at = pickables.indexOf(mesh);
      if (at >= 0) pickables.splice(at,1);
    }
    for (const [name,objects] of byName) byName.set(name,objects.filter(obj => !drawnHardware.has(obj)));
    drawnHardware.clear();
  }
  const proposed = new Set(proposal?.items.filter(item => item.mount).map(item => item.name));
  // Bodies named in a collision are drawn red.
  const clashing = new Set((layout?.collisions || data.report.collisions || []).flatMap(c => [c.a, c.b]).map(p => p.element + '|' + p.role));
  const ringOwners = new Set((layout ? [] : data.elements).filter(e => e.ring).map(e => e.name));
  for (const s of view === 'schematic' || !$('hardwareOn').checked ? [] : shapes) {
    const [lx, ly, lz] = s.size;
    const mat = clashing.has(s.owner + '|' + s.role) ? MATERIALS.clash : proposed.has(s.owner) ? proposedMaterial : s.role === 'post' ? MATERIALS.post : s.role === 'laser' ? MATERIALS.laser : MATERIALS.hardware;
    let mesh;
    const pick = { kind: data.sources.some(x => x.name === s.owner) ? 'source' : 'element', name: s.owner, role: s.role, part: s.part };
    // local x turned by the yaw about z, then raised by the pitch (a tilted front plate)
    const orient = m => {
      if (s.axes?.length === 3) {
        m.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(...s.axes.map(r => new THREE.Vector3(...r))));
      } else {
        m.rotation.set(0, -(s.pitch || 0), s.yaw, 'ZYX');
      }
    };
    if (body(s)) {  // the vendor body sits at the part frame origin, turned about z
      let m = mat;
      if (s.piece) {  // keep the side of part-frame x = split this plate is on
        const ex = new THREE.Vector3(1, 0, 0).applyEuler(new THREE.Euler(0, -(s.pitch || 0), s.yaw, 'ZYX'));
        const normal = s.piece === 'front' ? ex : ex.clone().negate();
        const at = new THREE.Vector3(...s.anchor).addScaledVector(ex, s.split);
        m = mat.clone(); m.clippingPlanes = [new THREE.Plane().setFromNormalAndCoplanarPoint(normal, at)];
      }
      mesh = new THREE.Mesh(body(s), m);
      mesh.position.set(...s.anchor); orient(mesh);
      if (s.role === 'objective_adapter' || s.role === 'cell_adapter') {  // STEP local +Z points along the beam axis
        mesh.rotateZ(Math.PI / 2);
        mesh.rotateX(Math.PI / 2);
      }
    } else {
      if (s.role === 'mount' && ringOwners.has(s.owner)) continue;  // a simplified bore mount is the ring drawn with its element
      if (s.round) { mesh = new THREE.Mesh(new THREE.CylinderGeometry(lx / 2, lx / 2, lz, 40), mat); mesh.rotation.x = Math.PI / 2; }
      else { mesh = s.bore_radius > 0 ? housing(s, mat) : new THREE.Mesh(new THREE.BoxGeometry(lx, ly, lz), mat); orient(mesh); }
      mesh.position.set(...s.center);
    }
    tag(mesh, pick);
    if (mat === proposedMaterial) previewSurfaces(mesh);
    mesh.userData.installed = !!layout;
    box?.expandByObject(mesh);
    drawnHardware.add(mesh);
    content.add(mesh); pickables.push(mesh);
    if (!byName.has(s.owner)) byName.set(s.owner,[]);
    byName.get(s.owner).push(mesh);
  }
  applyIsolation();
}

function showCollisions(collisions,scope = 'Saved') {
  const rows = view === 'schematic' && collisions || [];
  setIssues('Collisions',(collisions || []).map(c => ({text:c.message,error:true,scope,
    title:c.a.element+' × '+c.b.element,target:{bodies:[c.a,c.b]}})));
  const names = new Set(rows.flatMap(c => [c.a.element,c.b.element]));
  for (const [name,objects] of byName) for (const obj of objects) {
    if (obj.isCSS2DObject) obj.element.classList.toggle('collision',names.has(name));
  }
  componentLabels.invalidate();
}

function draw(data) {
  const layout = proposal || draftRays?.hardware;
  if (layout) data = {...data, shapes:layout.shapes, table:layout.board};
  syncLayerView(data);
  place = view === 'schematic' ? schematicPlace(data) : (p => p);
  resetContent();
  const box = new THREE.Box3();
  const add = (name, obj) => { if (!byName.has(name)) byName.set(name, []); byName.get(name).push(obj); };

  if ($('rayPreview').dataset.quality !== 'error') drawRays(draftRays || data,box);
  const vendorOn = data.cad_available !== false && $('vendorBodies').checked;
  const body = s => (vendorOn && s.vendor && partGeometry.get(s.part)) || null;
  const waiting = [...requested].filter(part => !partGeometry.has(part)).length;
  const shapes = data.shapes || [];
  const vendorMounts = new Set(shapes.filter(s => s.role === 'mount' && body(s)).map(s => s.owner));
  const parts = shapes.filter(s => s.part);  // generic bodies such as a laser box have no vendor file to wait for
  const drawn = parts.filter(body).length + (data.table && body(data.table) ? 1 : 0), total = parts.length + (data.table ? 1 : 0);
  $('bodyNote').textContent = !total ? 'no hardware in this scene' :
    !vendorOn ? 'showing simplified shapes' : waiting ? `loading ${waiting} vendor ${waiting === 1 ? 'body' : 'bodies'}…` : drawn === total ? `${drawn} of ${total} from vendor files` : `${drawn} of ${total} from vendor files; run optomech fetch`;

  const showLabels = $('labelsOn').checked;
  const stopElements = new Set(Object.entries((draftRays || data).schematic_stops || {}).filter(([src]) => srcOn.get(src) !== false).map(([, el]) => el));
  for (const el of data.elements) {
    const g = tag(view === 'schematic' ? schematicSymbol(el, stopElements.has(el.name)) : buildElement(el, !layout && !vendorMounts.has(el.name)), { kind: 'element', name: el.name });
    content.add(g); pickables.push(g); add(el.name, g);
    const p = new THREE.Vector3(...place(el.position)); box.expandByPoint(p);
    if (showLabels) {
      const caption = label(el.part && view !== 'schematic' ? `${el.name} ${el.part}` : el.name, p);
      if (view === 'schematic' && el.type === 'lens' && el.surfaces.some(s => s.cylinder) && !/^cyl$/i.test(el.name)) {
        caption.element.classList.add('cyl');
      }
      componentLabels.attach(caption, el.name, data.file, view);
      content.add(caption);
      add(el.name, caption);
    }
  }
  sourceMarkers.length = 0;
  for (const s of data.sources) {
    const p = new THREE.Vector3(...place(s.position)); box.expandByPoint(p);
    const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 12), new THREE.MeshBasicMaterial({ color: new THREE.Color(...sourceRGB(s)) }));
    ball.position.copy(p); ball.scale.setScalar(SOURCE_MARKER_MM); tag(ball, { kind: 'source', name: s.name });
    content.add(ball); pickables.push(ball); add(s.name, ball); sourceMarkers.push(ball);
    if ($('sourcesOn').checked) {
      const caption = label(`${s.name} ${s.wavelength_nm} nm`, p, 'src');
      caption.element.style.setProperty('--source-color',sourceColor(s));
      caption.element.style.color = 'var(--source-color)';
      if (view === 'schematic' && s.type === 'collimated') caption.userData.beamRadius = s.diameter / 2;
      componentLabels.attach(caption, s.name, data.file, view);
      content.add(caption);
      add(s.name, caption);
    }
  }

  showCollisions(layout?.collisions ?? draftRays?.collisions ?? data.report.collisions,
    layout?.collisions || draftRays?.collisions ? (trialDrafts ? 'Trial' : 'Draft') : 'Saved');
  drawHardware(data, shapes, box, body, layout);
  const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3());
  let tableZ = box.min.z - 50;
  if (view === 'bottom' && data.table) tableZ = data.table.top_z; // Leave the optics pickable from below.
  else if (view === 'schematic') { /* no table */ }
  else if (data.table && body(data.table)) {
    const plate = new THREE.Mesh(body(data.table), MATERIALS.table);
    plate.position.set(data.table.corner[0], data.table.corner[1], data.table.top_z);
    plate.userData.pick = { kind: 'table' };
    content.add(plate); pickables.push(plate); tableZ = data.table.top_z;
  } else if (data.table) {
    const t = data.table, [sx, sy] = t.size;
    const slab = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, t.thickness), MATERIALS.table);
    slab.position.set(t.corner[0] + sx / 2, t.corner[1] + sy / 2, t.top_z - t.thickness / 2);
    slab.userData.pick = { kind: 'table' };
    const holes = new Float32Array(t.holes[0] * t.holes[1] * 3);
    for (let i = 0, n = 0; i < t.holes[0]; i++) for (let j = 0; j < t.holes[1]; j++, n += 3)
      holes.set([t.first_hole[0] + i * t.pitch, t.first_hole[1] + j * t.pitch, t.top_z + 0.05], n);
    const hg = new THREE.BufferGeometry(); hg.setAttribute('position', new THREE.BufferAttribute(holes, 3));
    content.add(slab, new THREE.Points(hg, new THREE.PointsMaterial({ color: 0x14171c, size: 6, sizeAttenuation: true })));
    pickables.push(slab); tableZ = t.top_z;
  }
  // Reference grid on a 25 mm pitch (100 mm lines brighter), its lines on multiples of 25 mm of the scene's frame:
  // over the table top and no further, else a square around the scene 50 mm below its lowest point.
  if (grid) { scene.remove(grid); grid.geometry.dispose(); }
  const span = (Math.ceil(Math.max(size.x, size.y, 100) / 100) + 2) * 100;
  const gx = Math.round(centre.x / 100) * 100, gy = Math.round(centre.y / 100) * 100;
  let [x0, x1, y0, y1] = [gx - span / 2, gx + span / 2, gy - span / 2, gy + span / 2];
  if (data.table) [x0, x1, y0, y1] = [data.table.corner[0], data.table.corner[0] + data.table.size[0],
                                      data.table.corner[1], data.table.corner[1] + data.table.size[1]];
  const lines = { fine: [], coarse: [] }, EPS = 1e-6;
  for (let k = Math.ceil((x0 - EPS) / 25); k * 25 <= x1 + EPS; k++) (k % 4 ? lines.fine : lines.coarse).push(k * 25, y0, 0, k * 25, y1, 0);
  for (let k = Math.ceil((y0 - EPS) / 25); k * 25 <= y1 + EPS; k++) (k % 4 ? lines.fine : lines.coarse).push(x0, k * 25, 0, x1, k * 25, 0);
  grid = new THREE.Group();
  const gridLines = (pts, color) => {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color }));
  };
  const fine = gridLines(lines.fine, 0x2b3646), coarse = gridLines(lines.coarse, 0x4a5a70);
  grid.add(fine, coarse);
  grid.position.set(0, 0, tableZ + (data.table ? 0.2 : 0));
  grid.userData.z = tableZ;
  grid.geometry = { dispose() { fine.geometry.dispose(); coarse.geometry.dispose(); } };
  grid.visible = view !== 'schematic' && $('gridOn').checked;
  scene.add(grid);
  bounds = box.clone();
  if (data.table && view !== 'schematic') {
    const {corner:[x,y], size:[w,h], top_z:z} = data.table;
    bounds.expandByPoint(new THREE.Vector3(x,y,z));
    bounds.expandByPoint(new THREE.Vector3(x+w,y+h,z));
  }

  if (!fitted) { fit(); fitted = true; }
  previewPositions();
}
function rayVisibleSource(data, rayId) {
  const r = data.rays[rayId];
  if (!r) return true;
  const src = data.sources[r[0]];
  return !(src && srcOn.get(src.name) === false);
}
