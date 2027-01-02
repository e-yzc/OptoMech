import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Render a single selected catalog solid. A slow response must never replace a newer selection.
export function modelPreview({ $, getJSON }) {
  let scene, renderer, camera, controls, mesh, current, generation = 0;
  const panel = $('preview'), canvas = $('model'), note = $('modelStatus');
  function render() { renderer.render(scene, camera); }
  function init() {
    renderer = new THREE.WebGLRenderer({canvas, antialias:true});
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.setClearColor(0x0d141e);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(33, 1, .01, 10000);
    camera.up.set(0, 0, 1);
    controls = new OrbitControls(camera, canvas);
    controls.enablePan = false;
    controls.addEventListener('change', render);
    scene.add(new THREE.HemisphereLight(0xd6ebff, 0x4e607b, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2.5);
    light.position.set(4, -3, 5);
    scene.add(light);
    new ResizeObserver(() => {
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
      camera.aspect = canvas.clientWidth / canvas.clientHeight;
      camera.updateProjectionMatrix();
      render();
    }).observe(canvas);
  }
  async function update() {
    const id = ++generation;
    if (mesh) {
      scene.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.dispose();
      mesh = null;
      render();
    }
    note.textContent = '';
    if (!panel.open || !current || !$('partDialog').open) return;
    note.textContent = 'Building ' + current + '…';
    try {
      await new Promise(resolve => setTimeout(resolve, 130));
      if (id !== generation) return;
      const data = await getJSON('./api/model?part=' + encodeURIComponent(current));
      if (id !== generation) return;
      if (!renderer) init();
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.positions, 3));
      geometry.setIndex(data.indices);
      geometry.center();
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color:0x82bce6, side:THREE.DoubleSide, roughness:.45}));
      scene.add(mesh);
      camera.position.set(1, -1.4, 1.1).setLength(geometry.boundingSphere.radius * 4.2);
      controls.update();
      render();
      note.textContent = current + ' Engine model Drag to orbit';
    } catch (error) { if (id === generation) note.textContent = error.message; }
  }
  panel.ontoggle = update;
  $('partDialog').addEventListener('close', () => { current = null; update(); });
  return part => { current = part; update(); };
}
